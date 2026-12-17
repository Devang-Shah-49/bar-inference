"""vLLM automatic prefix-cache hash semantics simulation for B04 embeddings."""

from __future__ import annotations

import hashlib

import torch

from c05.tokens import make_controlled_tokens


def run_vllm_prefix_cache_study(policy, fspec, aspec, window, n_steps,
                                block_size=16):
    """Measure vLLM-style full-block prefix reuse for embedded history prompts.

    vLLM's APC hashes a chain of complete KV blocks; each key depends on the
    preceding block and the current block contents. For custom embeddings the
    content digest is part of that key. This reproduces those key semantics on
    the B04 embeddings without requiring a vLLM-compatible model runner.
    """
    x, _, steps, _ = make_controlled_tokens(policy, fspec, aspec, n_steps, seed=0)
    tokens = [x[0, i].detach().to(dtype=torch.float32, device="cpu").contiguous()
              for i in range(x.shape[1])]
    step_values = [int(v) for v in steps[0].tolist()]
    requests = []
    for episode, indices in ((0, range(len(tokens))),
                             (1, range(min(len(tokens), max(1, window * 2))))):
        visible = []
        for i in indices:
            cur_step = step_values[i]
            visible = [j for j in visible if step_values[j] >= cur_step - window + 1]
            context = visible + [i]
            if episode:
                phase = "reset"
            elif cur_step < window:
                phase = "warm_up"
            elif cur_step == window:
                phase = "first_eviction"
            else:
                phase = "repeated_eviction"
            requests.append((episode, i, cur_step, phase, tuple(context)))
            visible.append(i)

    def block_keys(context):
        keys, parent = [], b""
        for start in range(0, len(context) - block_size + 1, block_size):
            payload = b"".join(
                tokens[j].numpy().astype("<f4", copy=False).tobytes()
                for j in context[start:start + block_size]
            )
            parent = hashlib.sha256(
                parent + start.to_bytes(8, "little") + payload
            ).digest()
            keys.append(parent)
        return keys

    prior = []
    rows = []
    for episode, index, cur_step, phase, context in requests:
        keys = block_keys(context)
        hits = 0
        for old_context, old_keys in prior:
            n = 0
            for a, b in zip(keys, old_keys):
                if a != b:
                    break
                n += 1
            hits = max(hits, n)
        hit_tokens = hits * block_size
        context_digest = hashlib.sha256(
            b"".join(
                tokens[j].numpy().astype("<f4", copy=False).tobytes()
                for j in context
            )
        ).hexdigest()
        rows.append(
            {
                "episode": episode,
                "token_index": index,
                "timestep": cur_step,
                "phase": phase,
                "context_tokens": len(context),
                "block_size": block_size,
                "cached_prefix_tokens": hit_tokens,
                "prefix_hit_rate": hit_tokens / len(context) if context else 0.0,
                "context_sha256": context_digest,
            }
        )
        prior.append((context, keys))

    # Changing one encoded preceding token must invalidate its block and every
    # later chained block, while an identical serialized context must match.
    probe = next((r for r in requests if len(r[4]) >= block_size), None)
    equality_verified = False
    mutation_invalidates = False
    if probe is not None:
        context = probe[4]
        base = block_keys(context)
        equality_verified = base == block_keys(tuple(context))
        changed = tokens[context[0]].clone()
        tokens[context[0]] = changed.clone()
        tokens[context[0]][0] += 1.0
        mutation_invalidates = base != block_keys(context)
        tokens[context[0]] = changed
    return rows, {
        "backend": "vllm_apc_hash_semantics_simulation",
        "vllm_version": "0.11.0",
        "vllm_commit": "b8b302cde434df8c9289a2b465406b47ebab1c2d",
        "source": ("https://github.com/vllm-project/vllm/"
                   "tree/b8b302cde434df8c9289a2b465406b47ebab1c2d/vllm/v1/core"),
        "hash": "sha256(parent_block_hash, block_start, serialized_float32_embeddings)",
        "block_size": block_size,
        "input_serialization": "contiguous little-endian float32 embedding bytes",
        "equality_reuse_verified": equality_verified,
        "preceding_context_change_invalidates_hash": mutation_invalidates,
        "mean_prefix_hit_rate_by_phase": {
            phase: sum(r["prefix_hit_rate"] for r in rows if r["phase"] == phase)
            / sum(1 for r in rows if r["phase"] == phase)
            for phase in sorted({r["phase"] for r in rows})
        },
        "runtime_executed": False,
        "note": ("Hash-level estimate only; this custom B04 architecture is "
                 "not run by vLLM."),
    }
