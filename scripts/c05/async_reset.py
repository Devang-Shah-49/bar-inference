"""Async reset test: reset() at representative token positions."""

from __future__ import annotations

import torch

from c05 import paths
from c05.tokens import make_controlled_tokens
from c05.common import phase_of


def run_async_reset_test(policy, fspec, aspec, H, n_steps=None, seed=1):
    """Verify reset() clears cached history at representative token positions.

    After reset, outputs for a new episode must match a fresh stream given the
    same observations. Positions cover the end of warm-up, first eviction,
    between an OBS and its first CMD, and established steady state.
    """

    n_steps = n_steps or 3 * H
    xa, _, sa, kinds = make_controlled_tokens(
        policy, fspec, aspec, n_steps, seed
    )
    xb, _, sb, _ = make_controlled_tokens(
        policy, fspec, aspec, n_steps, seed + 100
    )
    fresh = paths.run_stream(policy, xb, sb, H)

    step_values = [int(s) for s in sa[0].tolist()]
    after_warmup = max((i for i, s in enumerate(step_values) if s < H), default=None)
    first_evict = next((i for i, s in enumerate(step_values) if s == H), None)
    mid_timestep = next(
        (i - 1 for i in range(1, len(step_values))
         if step_values[i] == step_values[i - 1]
         and kinds[i - 1] == "OBS" and kinds[i] == "CMD"),
        None,
    )
    steady_state = max((i for i, s in enumerate(step_values) if s >= 2 * H), default=None)
    points = {
        "after_warmup": after_warmup,
        "at_first_eviction": first_evict,
        "mid_timestep": mid_timestep,
        "steady_state": steady_state,
    }
    if any(cut is None for cut in points.values()):
        missing = [name for name, cut in points.items() if cut is None]
        raise ValueError(
            f"controlled stream does not contain reset points: {', '.join(missing)}"
        )
    rows = []
    for name, cut in points.items():
        st = paths.ManualStream(policy, H)
        for p in range(cut + 1):
            st.push(xa[0, p], int(sa[0, p]))
        st.reset()
        got = torch.stack([st.push(xb[0, p], int(sb[0, p])) for p in range(xb.shape[1])])
        rows.append(
            {"reset_point": name, "reset_token": cut,
             "max_abs_vs_fresh": float((got - fresh).abs().max())}
        )
    return rows
