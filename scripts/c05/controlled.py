"""Controlled-stream eviction study."""

from __future__ import annotations

from c05 import paths
from c05.common import HEADS_WIRED, phase_of
from c05.metrics import decode_heads, head_metrics, PAIRS
from c05.tokens import make_controlled_tokens


def run_controlled_study(policy, fspec, aspec, H, n_steps, seed=0):
    """Compare stream / recompute / full-pass on a controlled OBS/CMD stream.

    Returns (rows, n_timesteps, n_tokens).
    """
    d = policy.history.kind.weight.shape[1]
    x, pos, step, kinds, ctx = make_controlled_tokens(
        policy, fspec, aspec, n_steps, seed, return_context=True
    )
    outs = {
        "full": paths.full_pass(policy, x, pos, step, H),
        "recomp": paths.exact_window_recompute(policy, x, pos, step, H),
        "stream": paths.run_stream(policy, x, step, H),
    }
    heads = {k: decode_heads(policy, v, ctx) for k, v in outs.items()}
    rows = []
    for p in range(x.shape[1]):
        cur = int(step[0, p])
        for a, b in PAIRS:
            for head in heads[a]:
                m = head_metrics(
                    heads[b][head][p : p + 1], heads[a][head][p : p + 1]
                )
                rows.append(
                    {
                        "token": p,
                        "timestep": cur,
                        "kind": kinds[p],
                        "phase": phase_of(cur, H),
                        "pair": f"{a}_vs_{b}",
                        "head": head,
                        "max_abs": m[0],
                        "mean_abs": m[1],
                        "kl_max": m[2],
                        "tv_max": m[3],
                        "action_disagreement": m[4],
                        "heads_wired": HEADS_WIRED,
                    }
                )
    return rows, int(step[0, -1]) + 1, x.shape[1]
