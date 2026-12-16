"""B04 causal history model: B01 encoder -> small causal Transformer -> B02 decoder.

Backbone follows Faynt's choices: pre-RMSNorm blocks, RoPE on token positions, grouped-query
attention and a SwiGLU MLP. The decoder reads the Transformer output at the prediction token in
place of B01's state token, and still points into that order's own snapshot for units.
"""

from __future__ import annotations

import torch
import torch.nn.functional as Fn
from torch import nn

from bar_policy import action_decoder as D
from bar_policy import actions as A
from bar_policy import features as F
from bar_policy import history as Hs
from bar_policy.state_encoder import StateEncoder, collate


class RMSNorm(nn.Module):
    """x / rms(x) times a learned scale."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope(x, pos, base=10000.0):
    """Rotate x [B,h,T,hd] by its token positions pos [B,T] (rotate-half form)."""
    hd = x.shape[-1]
    inv = 1.0 / base ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd)
    ang = pos[:, None, :, None].float() * inv  # [B,1,T,hd/2]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attention(nn.Module):
    """Grouped-query attention: n_heads query heads share n_kv key/value heads."""

    def __init__(self, d, n_heads, n_kv):
        super().__init__()
        assert d % n_heads == 0 and n_heads % n_kv == 0
        self.h, self.kv, self.hd = n_heads, n_kv, d // n_heads
        self.wq = nn.Linear(d, n_heads * self.hd, bias=False)
        self.wk = nn.Linear(d, n_kv * self.hd, bias=False)
        self.wv = nn.Linear(d, n_kv * self.hd, bias=False)
        self.wo = nn.Linear(n_heads * self.hd, d, bias=False)

    def qkv(self, x, pos):
        """Projected and rotated q [B,h,T,hd], k and v [B,kv,T,hd]."""
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(b, t, self.kv, self.hd).transpose(1, 2)
        v = self.wv(x).view(b, t, self.kv, self.hd).transpose(1, 2)
        return rope(q, pos), rope(k, pos), v

    def attend(self, q, k, v, mask):
        """mask [B,Tq,Tk] bool. Key/value heads are repeated to match the query heads."""
        rep = self.h // self.kv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = (q @ k.transpose(-1, -2)) / self.hd ** 0.5
        s = s.masked_fill(~mask[:, None], float("-inf"))
        out = s.softmax(-1) @ v
        b, _, t, _ = out.shape
        return self.wo(out.transpose(1, 2).reshape(b, t, -1))

    def forward(self, x, pos, mask):
        q, k, v = self.qkv(x, pos)
        return self.attend(q, k, v, mask)


class SwiGLU(nn.Module):
    """MLP with a SiLU gate: w2(silu(w1 x) * w3 x)."""

    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(Fn.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    """Pre-norm block: attention then MLP, each with a residual."""

    def __init__(self, d, n_heads, n_kv, hidden):
        super().__init__()
        self.n1, self.attn, self.n2, self.mlp = RMSNorm(d), Attention(d, n_heads, n_kv), RMSNorm(d), SwiGLU(d, hidden)

    def forward(self, x, pos, mask):
        x = x + self.attn(self.n1(x), pos, mask)
        return x + self.mlp(self.n2(x))


class CommandEmbed(nn.Module):
    """One vector per recorded order: type + options + recipients + whichever arguments apply.

    Recipients and targets are read from the unit vectors of the order's own snapshot.
    """

    def __init__(self, spec: A.ActionSpec, d):
        super().__init__()
        self.register_buffer("mask", torch.from_numpy(spec.mask))
        self.type_emb = nn.Embedding(len(spec.types), d)
        self.options = nn.Linear(len(A.OPTION_BITS), d, bias=False)
        self.recipients = nn.Linear(d, d, bias=False)
        self.target = nn.Linear(d, d, bias=False)
        self.location = nn.Embedding(len(spec.grid), d)
        self.facing = nn.Embedding(4, d)
        self.radius = nn.Embedding(len(A.RADIUS_CENTERS), d)

    def forward(self, y, units):
        """y from collate_targets, units [N,K,d] = unit_repr of each order's snapshot."""
        app = self.mask[y["type"]].float()  # [N, n_fields]
        col = lambda f: app[:, A.FIELDS.index(f), None]  # noqa: E731
        w = y["recipient_set"].float()
        recips = (units * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)
        tgt = units[torch.arange(len(units)), y["target"].clamp(min=0)]
        loc_ok = (y["location_seq"] >= 0).float()
        loc = (self.location(y["location_seq"].clamp(min=0)) * loc_ok[..., None]).sum(1) / loc_ok.sum(1, keepdim=True).clamp(min=1)
        return (self.type_emb(y["type"]) + self.options(y["options"]) + self.recipients(recips)
                + col("target") * self.target(tgt) + col("location") * loc
                + col("facing") * self.facing(y["facing"].clamp(min=0))
                + col("radius") * self.radius(y["radius"].clamp(min=0)))


class HistoryModel(nn.Module):
    """Causal Transformer over OBS and CMD tokens, limited to the last `window` timesteps."""

    def __init__(self, spec: A.ActionSpec, d, layers, n_heads, n_kv, hidden, window):
        super().__init__()
        self.window = window
        self.kind = nn.Embedding(2, d)
        self.cmd = CommandEmbed(spec, d)
        self.blocks = nn.ModuleList(Block(d, n_heads, n_kv, hidden) for _ in range(layers))
        self.norm = RMSNorm(d)

    def forward(self, x, pos, mask):
        """x [B,T,d], pos [B,T], mask [B,T,T] -> outputs [B,T,d]."""
        for blk in self.blocks:
            x = blk(x, pos, mask)
        return self.norm(x)


class HistoryPolicy(nn.Module):
    """Encoder + history model + decoder, with the B03 checkpoint format's spec handling."""

    def __init__(self, fspec: F.FeatureSpec, aspec: A.ActionSpec, d_model=64, layers=2, n_heads=4, n_kv=2,
                 hidden=172, window=8, max_recipients=32):
        super().__init__()
        self.max_recipients = max_recipients
        self.encoder = StateEncoder.from_spec(fspec, d_model=d_model)
        self.history = HistoryModel(aspec, d_model, layers, n_heads, n_kv, hidden, window)
        self.decoder = D.ActionDecoder(aspec, d_model, True, "set", max_recipients=max_recipients)

    def num_parameters(self):
        return {"encoder": self.encoder.num_parameters(),
                "history": sum(p.numel() for p in self.history.parameters()),
                "decoder": self.decoder.num_parameters()}

    def run(self, episodes, device):
        """Teacher-forced pass over whole episodes.

        Returns (dec_in, own, valid_target, y, items): decoder inputs for every order, read at
        its prediction token, plus its targets.
        """
        tok, obs, items = Hs.collate_episodes(episodes)
        tok = {k: v.to(device) for k, v in tok.items()}
        ob = {k: v.to(device) for k, v in collate(obs).items()}
        enc = self.encoder(ob)
        own_all, vt_all = D.candidate_masks(ob)
        k = ob["unit_mask"].shape[1]
        y = {key: v.to(device) for key, v in D.collate_targets([t for _, t, _ in items], k, self.max_recipients).items()}
        units = enc["unit_repr"][tok["cmd_obs"]]
        x = self.embed(tok, enc["state_token"], self.history.cmd(y, units))
        mask = Hs.history_mask(tok["step"], tok["valid"], self.history.window)
        h = self.history(x, tok["pos"], mask)
        b, p = tok["pred_index"][:, 0], tok["pred_index"][:, 1]
        dec_in = {"state_token": h[b, p], "unit_repr": units}
        return dec_in, own_all[tok["cmd_obs"]], vt_all[tok["cmd_obs"]], y, items

    def embed(self, tok, obs_vec, cmd_vec):
        """Scatter OBS (state token) and CMD vectors into [B,T,d], plus the token-kind embedding."""
        b, t = tok["kind"].shape
        x = obs_vec.new_zeros(b, t, obs_vec.shape[-1])
        o, c = tok["obs_index"] >= 0, tok["cmd_index"] >= 0
        x[o] = obs_vec[tok["obs_index"][o]]
        x[c] = cmd_vec[tok["cmd_index"][c]]
        return (x + self.history.kind(tok["kind"])) * tok["valid"][..., None]

    def loss(self, episodes, device):
        dec_in, own, vt, y, _ = self.run(episodes, device)
        return self.decoder.loss(dec_in, own, vt, y)


class HistoryStream:
    """Step-by-step inference with a key/value cache (the path Team C serves).

    observe() adds a snapshot, commit() adds the order that was actually issued, predict() reads
    the next order from the last token. Cached keys/values older than `window` timesteps are
    dropped when a new snapshot arrives. reset() starts a new episode.
    """

    def __init__(self, policy: HistoryPolicy, fspec, aspec, map_name=None):
        self.p, self.fspec, self.aspec, self.map_name = policy, fspec, aspec, map_name
        self.device = next(policy.parameters()).device
        self.reset()

    def reset(self):
        self.cache = [None] * len(self.p.history.blocks)  # per layer: (k, v, steps)
        self.pos, self.step, self.last, self.cur = 0, -1, None, None

    @torch.no_grad()
    def observe(self, row):
        """New snapshot = new timestep. Returns the encoded observation."""
        enc = self.fspec.encode(row, map_name=self.map_name)
        b = {k: v.to(self.device) for k, v in collate([enc]).items()}
        out = self.p.encoder(b)
        own, vt = D.candidate_masks(b)
        self.cur = (enc, out, own, vt)
        self.step += 1
        self._push(out["state_token"] + self.p.history.kind.weight[Hs.OBS])
        return enc

    @torch.no_grad()
    def commit(self, targets):
        """Add an issued order. targets must be ActionSpec.encode of it on the current snapshot."""
        self._need_obs()
        enc, out, _, _ = self.cur
        y = {k: v.to(self.device) for k, v in
             D.collate_targets([targets], out["unit_repr"].shape[1], self.p.max_recipients).items()}
        vec = self.p.history.cmd(y, out["unit_repr"])
        self._push(vec + self.p.history.kind.weight[Hs.CMD])

    @torch.no_grad()
    def predict(self, sample=False):
        """Decoded fields and order for the next order on the current snapshot."""
        self._need_obs()
        enc, out, own, vt = self.cur
        fields = self.p.decoder.decode({"state_token": self.last, "unit_repr": out["unit_repr"]}, own, vt,
                                       sample=sample)[0]
        return fields, self.aspec.decode(enc, fields)

    def _need_obs(self):
        if self.cur is None:
            raise RuntimeError("call observe() first")

    def _push(self, x):
        """Run one token through every layer against the cache. Keeps the final output in self.last."""
        x = x.view(1, 1, -1)
        pos = torch.tensor([[self.pos]], device=self.device)
        steps_new = torch.tensor([self.step], device=self.device)
        for li, blk in enumerate(self.p.history.blocks):
            q, k, v = blk.attn.qkv(blk.n1(x), pos)
            if self.cache[li] is not None:
                ck, cv, cs = self.cache[li]
                keep = cs > self.step - self.p.history.window
                k = torch.cat([ck[:, :, keep], k], 2)
                v = torch.cat([cv[:, :, keep], v], 2)
                steps = torch.cat([cs[keep], steps_new])
            else:
                steps = steps_new
            self.cache[li] = (k, v, steps)
            mask = torch.ones(1, 1, k.shape[2], dtype=torch.bool, device=self.device)
            x = x + blk.attn.attend(q, k, v, mask)
            x = x + blk.mlp(blk.n2(x))
        self.last = self.p.history.norm(x)[:, 0]
        self.pos += 1

    def cache_size(self):
        """Tokens currently cached (same for every layer)."""
        return 0 if self.cache[0] is None else self.cache[0][0].shape[2]


@torch.no_grad()
def window_recompute(history: HistoryModel, x, pos, step):
    """Exact-window reference for one episode: each token's output from a fresh pass over only
    its last `window` timesteps. x [T,d], pos and step [T]. Returns [T,d]."""
    out = []
    for p in range(len(x)):
        s = int((step <= step[p] - history.window).sum())  # first token inside the window
        n = p + 1 - s
        causal = torch.tril(torch.ones(n, n, dtype=torch.bool))[None]
        out.append(history(x[None, s:p + 1], pos[None, s:p + 1], causal)[0, -1])
    return torch.stack(out)


CHECKPOINT_FORMAT = "b04-history-checkpoint-v1"


def save_checkpoint(path, policy, kwargs, fspec, aspec, data_version, config, extra=None):
    """Weights, constructor args, both specs as JSON, data version and config."""
    torch.save({"format": CHECKPOINT_FORMAT, "state": policy.state_dict(), "kwargs": kwargs,
                "feature_spec": fspec.to_json(), "action_spec": aspec.to_json(),
                "data_version": data_version, "config": config, "extra": extra or {}}, path)


def load_checkpoint(path, device="cpu"):
    """Returns (policy in eval mode, feature_spec, action_spec, meta)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    assert ck.get("format") == CHECKPOINT_FORMAT, f"not a B04 checkpoint: {ck.get('format')}"
    fspec, aspec = F.FeatureSpec.from_json(ck["feature_spec"]), A.ActionSpec.from_json(ck["action_spec"])
    policy = HistoryPolicy(fspec, aspec, **ck["kwargs"])
    policy.load_state_dict(ck["state"])
    meta = {k: ck[k] for k in ("kwargs", "data_version", "config", "extra")}
    return policy.to(device).eval(), fspec, aspec, meta
