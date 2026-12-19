"""Reference (training) and serving decision paths, head logits and the sampling policy."""

import hashlib
import torch
from bar_policy import action_decoder as D, history as Hs, history_model as HM
from bar_policy.state_encoder import collate

NEG_LIMIT = -1e8
HEADS = ("type", "recipients", "target", "facing", "radius", "options", "location")
N_UNITS, N_SLOTS, N_OPTIONS = 128, 32, 5


class StreamBackend:
    """Serving path: the B04 key/value cache stream, unchanged."""

    def __init__(self, policy, fspec, aspec, map_name):
        self.policy, self.aspec = policy, aspec
        self.stream = HM.HistoryStream(policy, fspec, aspec, map_name)

    def reset(self):
        self.stream.reset()

    def set_map(self, map_name):
        self.stream.map_name = map_name

    def observe(self, row):
        return self.stream.observe(row)

    def commit(self, targets):
        self.stream.commit(targets)

    def current_enc(self):
        return self.stream.cur[0]

    def state(self):
        enc, out, own, valid = self.stream.cur
        return {
            "h": self.stream.last,
            "unit_repr": out["unit_repr"],
            "own": own,
            "vt": valid,
            "enc": enc,
            "state_token": out["state_token"],
        }


class ReferenceBackend:
    """Training path: HistoryPolicy.run's masked full pass over the whole episode at every
    decision, with snapshots padded to the episode's largest unit count like a training batch.
    """

    def __init__(self, policy, fspec, aspec, map_name):
        self.policy, self.fspec, self.aspec = policy, fspec, aspec
        self.map_name = map_name
        self.device = next(policy.parameters()).device
        self.reset()

    def reset(self):
        self.obs, self.items, self.kind, self.ref, self.step, self.pred_pos = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        self.cached = None

    def set_map(self, map_name):
        self.map_name = map_name

    def observe(self, row):
        encoded = self.fspec.encode(row, map_name=self.map_name)
        self.obs.append(encoded)
        self.kind.append(Hs.OBS)
        self.ref.append(len(self.obs) - 1)
        self.step.append(len(self.obs) - 1)
        self.cached = None
        return encoded

    def commit(self, targets):
        if not self.obs:
            raise RuntimeError("call observe() first")
        self.pred_pos.append(len(self.kind) - 1)
        self.items.append((self.obs[-1], targets, None))
        self.kind.append(Hs.CMD)
        self.ref.append(len(self.items) - 1)
        self.step.append(len(self.obs) - 1)
        self.cached = None

    def current_enc(self):
        return self.obs[-1]

    @torch.no_grad()
    def state(self):
        if self.cached is not None:
            return self.cached
        p = self.policy
        episode = Hs.Episode(
            0, self.obs, self.items, self.kind, self.ref, self.step, self.pred_pos
        )
        tok, obs, items = Hs.collate_episodes([episode])
        tok = {k: v.to(self.device) for k, v in tok.items()}
        batch = {k: v.to(self.device) for k, v in collate(obs).items()}
        hidden = p.encoder(batch)
        own, valid = D.candidate_masks(batch)
        if items:
            y = D.collate_targets(
                [t for _, t, _ in items], batch["unit_mask"].shape[1], p.max_recipients
            )
            y = {k: v.to(self.device) for k, v in y.items()}
            commands = p.history.cmd(y, hidden["unit_repr"][tok["cmd_obs"]])
        else:
            commands = hidden["state_token"].new_zeros(
                0, hidden["state_token"].shape[-1]
            )
        x = p.embed(tok, hidden["state_token"], commands)
        mask = Hs.history_mask(tok["step"], tok["valid"], p.history.window)
        h = p.history(x, tok["pos"], mask)
        g = len(self.obs) - 1
        self.cached = {
            "h": h[:, len(self.kind) - 1],
            "unit_repr": hidden["unit_repr"][g : g + 1],
            "own": own[g : g + 1],
            "vt": valid[g : g + 1],
            "enc": self.obs[-1],
            "state_token": hidden["state_token"][g : g + 1],
        }
        return self.cached


BACKENDS = {"stream": StreamBackend, "reference": ReferenceBackend}


@torch.no_grad()
def head_logits(backend, conditioning):
    """Every head's logits for the current decision, given the preceding choices in `conditioning`."""
    state = backend.state()
    y = D.collate_targets(
        [conditioning], state["unit_repr"].shape[1], backend.policy.max_recipients
    )
    y = {k: v.to(state["h"].device) for k, v in y.items()}
    return backend.policy.decoder.teacher_forced(
        {"state_token": state["h"], "unit_repr": state["unit_repr"]},
        state["own"],
        state["vt"],
        y,
    )


@torch.no_grad()
def greedy(backend):
    state = backend.state()
    return backend.policy.decoder.decode(
        {"state_token": state["h"], "unit_repr": state["unit_repr"]},
        state["own"],
        state["vt"],
        sample=False,
    )[0]


def trim(logits, conditioning, aspec, units):
    """CPU copy of the compared logits: unit heads cut to the real units, location to the used slots."""
    formation = aspec.types[conditioning["type"]].endswith("+formation")
    slots = max(1, len(conditioning["location"])) if formation else 1
    out = {}
    for field in HEADS:
        x = logits[field][0].detach().float().cpu()
        if field in ("recipients", "target"):
            x = x[:units]
        elif field == "location":
            x = x[:slots]
        out[field] = x.clone()
    return out


def uniforms(seed, case, decision):
    """Common random numbers. One CPU generator per decision, seeded from (seed, case, decision),
    draws a fixed layout, so equal distributions give equal samples on any device or backend.
    """
    key = int(hashlib.sha256(f"{seed}/{case}/{decision}".encode()).hexdigest()[:15], 16)
    generator = torch.Generator().manual_seed(key)
    u = torch.rand(
        4 + N_UNITS + N_OPTIONS + N_SLOTS, generator=generator, dtype=torch.float64
    )
    return {
        "type": u[0],
        "target": u[1],
        "facing": u[2],
        "radius": u[3],
        "recipients": u[4 : 4 + N_UNITS],
        "options": u[4 + N_UNITS : 4 + N_UNITS + N_OPTIONS],
        "location": u[4 + N_UNITS + N_OPTIONS :],
    }


def categorical(logits, u, temperature=1.0):
    """Inverse-CDF draw in float64 on CPU."""
    p = torch.softmax(logits.detach().double().cpu() / temperature, -1)
    return int(torch.searchsorted(p.cumsum(-1), u.reshape(1)).clamp(max=len(p) - 1))


def sample_order(backend, u, temperature=1.0):
    """Sample type, then recipients, then the remaining heads, each from the path's own logits
    given its own earlier choices (as decode(sample=True) does). Returns (fields, later logits).
    """
    state = backend.state()
    units = state["unit_repr"].shape[1]
    empty = {
        "type": 0,
        "recipients": [],
        "target": -1,
        "location": [],
        "facing": -1,
        "radius": -1,
        "options": [0] * N_OPTIONS,
    }
    kind = categorical(head_logits(backend, empty)["type"][0], u["type"], temperature)
    logits = head_logits(backend, dict(empty, type=kind))["recipients"][0]
    logits = logits.detach().double().cpu()
    own = state["own"][0].cpu()
    probability = torch.sigmoid(logits / temperature)
    picked = [
        i
        for i in range(units)
        if own[i] and u["recipients"][i % N_UNITS] < probability[i]
    ]
    if not picked:
        picked = [int(logits.argmax())]

    formation = backend.aspec.types[kind].endswith("+formation")
    slots = min(len(picked), backend.policy.max_recipients) if formation else 1
    conditioning = dict(empty, type=kind, recipients=picked, location=[0] * slots)
    later = head_logits(backend, conditioning)
    fields = {
        "type": kind,
        "recipients": picked,
        **{
            f: categorical(later[f][0], u[f], temperature)
            for f in ("target", "facing", "radius")
        },
        "options": [
            int(
                u["options"][i]
                < torch.sigmoid(later["options"][0][i].double().cpu() / temperature)
            )
            for i in range(N_OPTIONS)
        ],
        "location": [
            categorical(
                later["location"][0][s], u["location"][s % N_SLOTS], temperature
            )
            for s in range(slots)
        ],
    }
    return fields, later
