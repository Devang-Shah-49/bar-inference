"""B02 typed action heads. The parallel arm feeds zeros where the conditional arm feeds earlier choices."""

from __future__ import annotations

import torch
import torch.nn.functional as Fn
from torch import nn

from bar_policy import actions as A
from bar_policy import features as F

NEG = -1e9
ARG_FIELDS = ("target", "facing", "radius")


def mlp(d_in, d_out, d_hidden):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def pick(logits, sample):
    """argmax, or a draw from the softmax over the last dim."""
    if not sample:
        return logits.argmax(-1)
    return torch.distributions.Categorical(logits=logits).sample()


def collate_targets(targets: list[dict], k: int, max_recipients: int) -> dict[str, torch.Tensor]:
    """Pad per-sample targets. recipient_seq is the recorded order, location_seq lines up with it."""
    b = len(targets)
    out = {f: torch.tensor([t[f] for t in targets]) for f in ("type",) + ARG_FIELDS}
    out["options"] = torch.tensor([t["options"] for t in targets], dtype=torch.float32)
    out["recipient_set"] = torch.zeros(b, k, dtype=torch.bool)
    out["recipient_seq"] = torch.full((b, max_recipients), -1)
    out["location_seq"] = torch.full((b, max_recipients), -1)
    for i, t in enumerate(targets):
        r, loc = t["recipients"][:max_recipients], t["location"][:max_recipients]
        out["recipient_set"][i, t["recipients"]] = True
        out["recipient_seq"][i, : len(r)] = torch.tensor(r)
        out["location_seq"][i, : len(loc)] = torch.tensor(loc, dtype=torch.long)
    return out


class ActionDecoder(nn.Module):
    def __init__(self, spec: A.ActionSpec, d: int, conditional: bool, recipients: str = "set", d_hidden: int = 128,
                 max_recipients: int = 128):
        super().__init__()
        assert recipients in ("set", "pointer")
        self.conditional, self.recipients, self.max_recipients = conditional, recipients, max_recipients
        self.register_buffer("mask", torch.from_numpy(spec.mask))  # [n_types, n_fields]
        self.register_buffer("formation", torch.tensor([k.endswith("+formation") for k in spec.types]))
        n_types = len(spec.types)
        self.type_head = mlp(d, n_types, d_hidden)
        self.type_embed = nn.Embedding(n_types, d)
        self.recip_proj = nn.Linear(d, d)
        self.recip_score = mlp(2 * d, 1, d_hidden)  # set: [unit, context] -> logit
        self.ptr_query = nn.Linear(d, d)  # pointer: context + sum of picked units -> query
        self.ptr_key = nn.Linear(d, d)
        self.stop_key = nn.Parameter(torch.zeros(d))
        self.tgt_query = nn.Linear(d, d)
        self.tgt_key = nn.Linear(d, d)
        self.loc_unit = nn.Linear(d, d)  # formation: which recipient this location is for
        self.loc_head = mlp(d, len(spec.grid), d_hidden)
        self.facing_head = mlp(d, 4, d_hidden)
        self.radius_head = mlp(d, len(A.RADIUS_CENTERS), d_hidden)
        self.option_head = mlp(d, len(A.OPTION_BITS), d_hidden)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def _gate(self, x):
        return x if self.conditional else torch.zeros_like(x)

    def after_type(self, state, type_idx):
        return state + self._gate(self.type_embed(type_idx))

    def after_recipients(self, c1, units, picked):
        """picked [B,K] bool -> mean picked unit vector added to the context."""
        w = picked.float()
        pooled = (units * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1)
        return c1 + self._gate(self.recip_proj(pooled))

    def recipient_set_logits(self, c1, units, own):
        x = torch.cat([units, c1.unsqueeze(1).expand_as(units)], -1)
        return self.recip_score(x).squeeze(-1).masked_fill(~own, NEG)

    def pointer_step(self, c1, units, own, picked):
        """Logits over K units + STOP (last slot). Picked units are masked out. STOP needs one pick first."""
        q = self.ptr_query(c1 + (units * picked.unsqueeze(-1)).sum(1))
        keys = torch.cat([self.ptr_key(units), self.stop_key.expand(len(q), 1, -1)], 1)
        logits = (keys @ q.unsqueeze(-1)).squeeze(-1) / keys.shape[-1] ** 0.5
        allowed = torch.cat([own & ~picked, picked.any(1, keepdim=True)], 1)
        return logits.masked_fill(~allowed, NEG)

    def arg_logits(self, c2, units, valid_target):
        tq = self.tgt_query(c2)
        tgt = (self.tgt_key(units) @ tq.unsqueeze(-1)).squeeze(-1) / tq.shape[-1] ** 0.5
        return {"target": tgt.masked_fill(~valid_target, NEG), "facing": self.facing_head(c2),
                "radius": self.radius_head(c2), "options": self.option_head(c2)}

    def location_logits(self, c2, units, seq, formation):
        """[B,R,C]. Formation rows use each listed recipient's vector, others one shared slot."""
        u = torch.gather(units, 1, seq.clamp(min=0).unsqueeze(-1).expand(-1, -1, units.shape[-1]))
        per_unit = self.loc_unit(u) * formation[:, None, None]
        return self.loc_head(c2.unsqueeze(1) + per_unit)

    def teacher_forced(self, enc_out, own, valid_target, y):
        """Every head's logits given the recorded earlier choices. Pointer recipients are [B, steps, K+1]."""
        state, units = enc_out["state_token"], enc_out["unit_repr"]
        c1 = self.after_type(state, y["type"])
        out = {"type": self.type_head(state)}
        if self.recipients == "set":
            out["recipients"] = self.recipient_set_logits(c1, units, own)
        else:
            out["recipients"] = self._pointer_logits(c1, units, own, y["recipient_seq"])
        c2 = self.after_recipients(c1, units, y["recipient_set"])
        out.update(self.arg_logits(c2, units, valid_target))
        out["location"] = self.location_logits(c2, units, y["recipient_seq"], self.formation[y["type"]])
        return out

    def loss(self, enc_out, own, valid_target, y):
        """Teacher-forced NLL per field, averaged over orders where the field applies. All weights are 1.

        Recipients are normalized so army size and order length do not scale them: the set loss is the
        mean over own units, the pointer loss the mean over its picks plus STOP.
        """
        lg = self.teacher_forced(enc_out, own, valid_target, y)
        app = self.mask[y["type"]]  # [B, n_fields]
        losses = {"type": Fn.cross_entropy(lg["type"], y["type"])}
        if self.recipients == "set":
            bce = Fn.binary_cross_entropy_with_logits(lg["recipients"], y["recipient_set"].float(), reduction="none")
            losses["recipients"] = ((bce * own).sum(1) / own.sum(1).clamp(min=1)).mean()
        else:
            steps = (y["recipient_seq"] >= 0).sum(1) + 1
            losses["recipients"] = (self._pointer_nll(lg["recipients"], y["recipient_seq"]) / steps).mean()
        for f in ARG_FIELDS:
            m = app[:, A.FIELDS.index(f)]
            if m.any():
                losses[f] = Fn.cross_entropy(lg[f][m], y[f][m])
        m = app[:, A.FIELDS.index("location")]
        if m.any():
            ce = Fn.cross_entropy(lg["location"][m].transpose(1, 2), y["location_seq"][m], ignore_index=-1,
                                  reduction="none")
            losses["location"] = (ce.sum(1) / (y["location_seq"][m] >= 0).sum(1)).mean()  # mean over recipients
        losses["options"] = Fn.binary_cross_entropy_with_logits(lg["options"], y["options"],
                                                                reduction="none").sum(1).mean()
        return losses

    def _pointer_logits(self, c1, units, own, seq):
        """Step logits under the recorded sequence. Stops once every sequence has emitted STOP."""
        k = own.shape[1]
        picked, steps = torch.zeros_like(own), []
        for s in range(seq.shape[1] + 1):
            steps.append(self.pointer_step(c1, units, own, picked))
            if s == seq.shape[1] or not (seq[:, s] >= 0).any():
                break
            nxt = seq[:, s]
            picked = picked | (Fn.one_hot(nxt.clamp(min=0), k).bool() & (nxt >= 0).unsqueeze(1))
        return torch.stack(steps, 1)

    def _pointer_nll(self, logits, seq):
        """Summed NLL of the recorded picks then STOP. Steps after STOP are ignored."""
        n, k = logits.shape[1], logits.shape[2] - 1
        nxt = torch.cat([seq, torch.full_like(seq[:, :1], -1)], 1)[:, :n]
        label = torch.where(nxt >= 0, nxt, torch.full_like(nxt, k))  # -1 -> STOP
        live = torch.cat([torch.ones_like(seq[:, :1], dtype=torch.bool), seq[:, : n - 1] >= 0], 1)
        return (Fn.cross_entropy(logits.transpose(1, 2), label, reduction="none") * live).sum(1)

    @torch.no_grad()
    def decode(self, enc_out, own, valid_target, forced_type=None, sample=False):
        """Decode on the model's own choices, greedy or sampled (Faynt in play). forced_type replaces the type."""
        state, units = enc_out["state_token"], enc_out["unit_repr"]
        b, k = own.shape
        t = pick(self.type_head(state), sample) if forced_type is None else forced_type
        c1 = self.after_type(state, t)
        if self.recipients == "set":
            logits = self.recipient_set_logits(c1, units, own)
            top = Fn.one_hot(logits.argmax(-1), k).bool()
            picked = (torch.bernoulli(logits.sigmoid()).bool() if sample else logits > 0) & own
            picked = torch.where(picked.any(1, keepdim=True), picked, top & own)  # at least one
            order = [picked[i].nonzero().flatten().tolist() for i in range(b)]
        else:
            picked = torch.zeros_like(own)
            order, done = [[] for _ in range(b)], torch.zeros(b, dtype=torch.bool, device=own.device)
            for _ in range(min(self.max_recipients, k)):
                choice = pick(self.pointer_step(c1, units, own, picked), sample)
                stop = (choice == k) | done
                for i in (~stop).nonzero().flatten().tolist():
                    order[i].append(int(choice[i]))
                picked = picked | (Fn.one_hot(choice.clamp(max=k - 1), k).bool() & ~stop.unsqueeze(1))
                done = stop
                if done.all():
                    break
        c2 = self.after_recipients(c1, units, picked)
        logits = self.arg_logits(c2, units, valid_target)
        r = max(len(o) for o in order)
        seq = torch.tensor([o + [-1] * (r - len(o)) for o in order], device=own.device)
        arg = {f: pick(logits[f], sample) for f in ARG_FIELDS}
        options = torch.bernoulli(logits["options"].sigmoid()) if sample else logits["options"] > 0
        options = options.int()
        form = self.formation[t]
        loc = pick(self.location_logits(c2, units, seq, form), sample)
        out = []
        for i in range(b):
            cells = loc[i, : len(order[i])].tolist() if form[i] else [int(loc[i, 0])]
            out.append({"type": int(t[i]), "recipients": order[i], "location": cells,
                        **{f: int(arg[f][i]) for f in ARG_FIELDS}, "options": options[i].tolist()})
        return out


def candidate_masks(batch):
    """own units can receive orders. Any real token can be a target (the executor checks it is alive)."""
    return batch["unit_mask"] & (batch["relation"] == F.RELATION_OWN), batch["unit_mask"]
