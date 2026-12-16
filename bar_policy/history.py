"""B04 history sequences: episodes of OBS and CMD tokens, and the attention mask over them.

One episode = one player in one match (here also one minute block, so history never crosses
the train/val/test split). Tokens are in time order:

    OBS(F1-1) CMD(order 1) CMD(order 2, same frame) OBS(F3-1) CMD(order 3) ...

OBS is the snapshot an order was issued from, CMD is a recorded order. A timestep is one OBS
plus the CMDs after it. The prediction for an order is read at the token just before its CMD,
so it sees its own snapshot and any earlier orders from the same frame, never itself.
"""

from __future__ import annotations

import dataclasses

import torch

OBS, CMD = 0, 1


@dataclasses.dataclass
class Episode:
    """Tokens of one episode. obs[g] is snapshot g, items[i] is (enc, targets, order) of order i."""

    key: tuple
    obs: list  # EncodedObservation per timestep
    items: list  # (enc, targets, order) per order, in time order
    kind: list  # OBS / CMD per token
    ref: list  # timestep index for OBS tokens, order index for CMD tokens
    step: list  # timestep of each token
    pred_pos: list  # token index whose output predicts order i

    def __len__(self):
        return len(self.kind)


def build_episodes(items, key_fn):
    """Group encoded orders into episodes. key_fn(order) -> episode key.

    Orders that share (state_frame, view_team) share one OBS token, in recorded order.
    """
    by_key = {}
    for it in items:
        by_key.setdefault(key_fn(it[2]), []).append(it)
    episodes = []
    for key, its in by_key.items():
        its.sort(key=lambda it: (it[2]["action"]["frame"], it[2]["action"]["packet_index"]))
        ep = Episode(key, [], [], [], [], [], [])
        last_snap = None
        for it in its:
            enc, _, o = it
            snap = o["state_frame"]
            if snap != last_snap:
                ep.obs.append(enc)
                ep.kind.append(OBS)
                ep.ref.append(len(ep.obs) - 1)
                ep.step.append(len(ep.obs) - 1)
                last_snap = snap
            ep.pred_pos.append(len(ep.kind) - 1)
            ep.items.append((ep.obs[-1], it[1], o))  # targets index this timestep's snapshot
            ep.kind.append(CMD)
            ep.ref.append(len(ep.items) - 1)
            ep.step.append(len(ep.obs) - 1)
        episodes.append(ep)
    episodes.sort(key=lambda e: e.key)
    return episodes


def history_mask(step, valid, window, seg=None):
    """[B,T,T] bool, True = query i may attend to key j.

    j <= i, same segment, key valid, and key timestep within the last `window` timesteps of the
    query's timestep. Every token may attend to itself so padding rows stay finite.
    """
    b, t = step.shape
    i = torch.arange(t, device=step.device)
    causal = i[None, :, None] >= i[None, None, :]
    recent = step[:, None, :] > step[:, :, None] - window
    ok = causal & recent & valid[:, None, :]
    if seg is not None:
        ok = ok & (seg[:, :, None] == seg[:, None, :])
    return ok | torch.eye(t, dtype=torch.bool, device=step.device)[None]


def collate_episodes(episodes):
    """Pad episodes to [B,T]. Returns token tensors plus flat lists for the OBS and CMD lookups.

    obs_index[b,t] / cmd_index[b,t] point into the flat obs / order lists (-1 elsewhere).
    pred_index[n] = (b, t) for flat order n. Positions are token indices inside the episode.
    """
    b, t = len(episodes), max(len(e) for e in episodes)
    out = {
        "kind": torch.full((b, t), OBS, dtype=torch.long),
        "step": torch.zeros((b, t), dtype=torch.long),
        "pos": torch.zeros((b, t), dtype=torch.long),
        "valid": torch.zeros((b, t), dtype=torch.bool),
        "obs_index": torch.full((b, t), -1, dtype=torch.long),
        "cmd_index": torch.full((b, t), -1, dtype=torch.long),
    }
    obs, items, pred, cmd_obs = [], [], [], []
    for bi, ep in enumerate(episodes):
        n = len(ep)
        out["kind"][bi, :n] = torch.tensor(ep.kind)
        out["step"][bi, :n] = torch.tensor(ep.step)
        out["pos"][bi, :n] = torch.arange(n)
        out["valid"][bi, :n] = True
        o0, i0 = len(obs), len(items)
        for ti, (k, r) in enumerate(zip(ep.kind, ep.ref)):
            if k == OBS:
                out["obs_index"][bi, ti] = o0 + r
            else:
                out["cmd_index"][bi, ti] = i0 + r
        obs += ep.obs
        items += ep.items
        pred += [(bi, p) for p in ep.pred_pos]
        cmd_obs += [o0 + ep.step[p] for p in ep.pred_pos]  # snapshot each order was issued from
        if n < t:
            out["step"][bi, n:] = ep.step[-1] + 1  # padding sits after the last timestep
    out["pred_index"] = torch.tensor(pred, dtype=torch.long).reshape(-1, 2)
    out["cmd_obs"] = torch.tensor(cmd_obs, dtype=torch.long)
    return out, obs, items
