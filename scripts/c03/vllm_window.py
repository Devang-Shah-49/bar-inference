"""B04's timestep-window mask inside vLLM 0.34's FlexAttention backend.

B04 lets query token i see key token j iff j <= i and step_i - step_j < H, where step is the
token's timestep (one OBS token plus zero or more CMD tokens per timestep). vLLM's built-in
sliding window counts tokens instead, so it cannot express this.

vLLM 0.34's FlexAttention backend has a per-layer hook: if the attention layer has a
`logical_mask_mod` attribute, `FlexAttentionImpl.forward` uses it in place of the causal
mask. It is called with *logical* indices (token positions within the request) after the
backend has resolved the paged KV cache, and the backend ANDs it with its own validity mask.
The hook sees positions only: no request id and no per-request data.

The timestep of each position is therefore kept in one table on the GPU. Its contents are
replaced between episodes. This is exact as long as every request in a scheduler step is a
prefix of the same episode, which holds for one game per engine (the BAR serving case and
these parity runs). Several concurrent episodes would need the request id in the mask, i.e.
per-request data passed through `CommonAttentionMetadata` the way vLLM passes
`rswa_prefix_lens`. That is a change to vLLM itself.

Because a token's KV now depends on the table, prefix caching must not share blocks across
episodes: requests carry a per-episode `cache_salt`.

The functions below run inside vLLM's worker process through `LLM.apply_model`, which sends
callables with cloudpickle; that needs VLLM_ALLOW_INSECURE_SERIALIZATION=1 (local use only).
Full CUDA graphs must stay off: they fix the mask when the engine starts, before this
hook is installed. C04 separately checks PIECEWISE graphs, leaving attention eager.
"""

from __future__ import annotations

import functools
import sys

ATTR = "_b04_timestep_table"


def timestep_window_mask_mod(steps, window):
    """FlexAttention mask_mod over logical indices: causal and within `window` timesteps."""
    last = steps.shape[0] - 1

    def mask_mod(b, h, q_idx, kv_idx):
        q_step = steps[q_idx.clamp(0, last)]
        kv_step = steps[kv_idx.clamp(0, last)]
        return (q_idx >= kv_idx) & (q_step - kv_step < window)

    return mask_mod


def _install(model, window, max_len):
    """Runs in the worker: give every attention layer the timestep-window mask."""
    import torch

    device = next(model.parameters()).device
    steps = torch.zeros(max_len, dtype=torch.int32, device=device)
    mask_mod = timestep_window_mask_mod(steps, window)
    layers = []
    for name, module in model.named_modules():
        impl = getattr(module, "impl", None)
        if impl is None or not hasattr(module, "layer_name"):
            continue
        if type(impl).__name__ != "FlexAttentionImpl":
            raise RuntimeError(f"{name}: attention backend is {type(impl).__name__}, not FlexAttention")
        module.logical_mask_mod = mask_mod
        layers.append(name)
    if not layers:
        raise RuntimeError("no attention layers found")
    setattr(model, ATTR, steps)
    return {"layers": layers, "window": window, "table_size": max_len, "device": str(device)}


def _set_steps(model, steps, start=0):
    """Runs in the worker: write token timesteps into the table from position `start`.

    start=0 loads a new episode. A larger start appends to the episode already loaded.
    """
    import torch

    table = getattr(model, ATTR)
    end = start + len(steps)
    if end > table.shape[0]:
        raise ValueError(f"episode has {end} tokens, table holds {table.shape[0]}")
    if start == 0:
        table.zero_()
    table[start:end] = torch.tensor(steps, dtype=torch.int32, device=table.device)
    return end


def _by_value():
    import cloudpickle

    cloudpickle.register_pickle_by_value(sys.modules[__name__])


def install(llm, window, max_len):
    """Install the mask in every worker of `llm`. Returns one info dict per worker."""
    _by_value()
    return llm.apply_model(functools.partial(_install, window=int(window), max_len=int(max_len)))


def set_episode(llm, steps, start=0):
    """Make the mask use these per-token timesteps (logical position start + i -> steps[i])."""
    _by_value()
    return llm.apply_model(functools.partial(_set_steps, steps=[int(s) for s in steps], start=int(start)))
