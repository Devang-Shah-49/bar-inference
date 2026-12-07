"""C02 backend that runs the B04 history backbone in vLLM (C03 step 4).

`VllmBackend` keeps C02's ReferenceBackend bookkeeping (observe, commit, reset) and its host-side
work. It encodes the episode's snapshots, embeds OBS and CMD tokens, and runs the B02 decoder.
The history Transformer, the only part that keeps state across decisions, runs in vLLM:

  - The backbone is converted to a stock Llama checkpoint (b04_llama.py). Each decision is one
    prompt-embeds request holding the whole episode so far. The hidden state of its last token
    comes back through the identity lm_head with logprobs_mode="raw_logits".
  - B04's timestep window is applied by the FlexAttention mask hook (vllm_window.py). The
    position-to-timestep table is reloaded when the episode or its length changes.
  - Automatic prefix caching reuses the KV of the episode's earlier tokens. Each episode, which
    `reset()` starts, has its own cache_salt, because a token's KV depends on the episode's table.

One engine per checkpoint and window is shared by every backend in the process. Requests are sent
one at a time (`generate` blocks), so a scheduler step never mixes episodes. That is what the
single mask table needs. Several games are served correctly, but not batched together.

Register with `register(parity_reference.BACKENDS)`. scripts/c02/check_parity.py does this for
`--backend vllm`.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import tempfile
import time
import uuid

import torch

MAX_MODEL_LEN = int(os.environ.get("C03_VLLM_MAX_MODEL_LEN", "1024"))
KV_CACHE_BYTES = int(os.environ.get("C03_VLLM_KV_CACHE_BYTES", str(256 * 2**20)))
# Up to three engines (one per C02 configuration) share the GPU with the host-side model.
GPU_MEMORY_UTILIZATION = float(os.environ.get("C03_VLLM_GPU_MEMORY_UTILIZATION", "0.2"))

_ENGINES = {}
_WORKDIR = None


def _history_key(history):
    digest = hashlib.sha256()
    for name, tensor in sorted(history.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    digest.update(str(history.window).encode())
    return digest.hexdigest()


class Engine:
    """One vLLM engine for one converted backbone and window."""

    def __init__(self, history, key):
        global _WORKDIR
        import b04_llama
        import vllm_window

        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # apply_model sends callables
        from vllm import LLM, SamplingParams

        if _WORKDIR is None:
            _WORKDIR = tempfile.mkdtemp(prefix="c03-vllm-")
        model_dir = os.path.join(_WORKDIR, key[:16])
        b04_llama.write_llama(history, model_dir, max_positions=MAX_MODEL_LEN)
        self.d = history.norm.weight.shape[0]
        self.window = int(history.window)
        start = time.perf_counter()
        self.llm = LLM(
            model=model_dir, dtype="float32", seed=0, enforce_eager=True,
            enable_prompt_embeds=True, skip_tokenizer_init=True, max_model_len=MAX_MODEL_LEN,
            max_logprobs=self.d, logprobs_mode="raw_logits", enable_prefix_caching=True,
            kv_cache_memory_bytes=KV_CACHE_BYTES, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            disable_log_stats=False,
        )
        self.startup_s = time.perf_counter() - start
        self.mask_info = vllm_window.install(self.llm, self.window, MAX_MODEL_LEN)
        self.params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=self.d, detokenize=False)
        self.loaded = None  # (episode salt, tokens) currently in the mask table
        self.requests = self.table_loads = 0

    def last_hidden(self, x, steps, salt):
        """h of the last token of `x` [T, d] (CPU float32) with timesteps `steps`."""
        import vllm_window

        if self.loaded != (salt, len(steps)):
            vllm_window.set_episode(self.llm, steps)
            self.loaded = (salt, len(steps))
            self.table_loads += 1
        out = self.llm.generate([{"prompt_embeds": x, "cache_salt": salt}], self.params, use_tqdm=False)
        self.requests += 1
        entry = out[0].outputs[0].logprobs[0]
        return torch.tensor([entry[i].logprob for i in range(self.d)], dtype=torch.float32)

    def stats(self):
        out = {"startup_s": round(self.startup_s, 2), "window": self.window, "requests": self.requests,
               "table_loads": self.table_loads, "mask": self.mask_info}
        try:
            out.update({m.name: getattr(m, "value", None) for m in self.llm.get_metrics()
                        if m.name in ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries")})
        except Exception as exc:  # noqa: BLE001
            out["metrics_error"] = f"{type(exc).__name__}: {exc}"
        return out


def engine_for(history):
    key = _history_key(history)
    if key not in _ENGINES:
        _ENGINES[key] = Engine(history, key)
    return _ENGINES[key]


def engine_stats():
    return {key[:12]: engine.stats() for key, engine in _ENGINES.items()}


def _shutdown():
    for engine in _ENGINES.values():
        try:
            engine.llm.llm_engine.engine_core.shutdown()
        except Exception:  # noqa: BLE001
            pass


atexit.register(_shutdown)


def make_backend_class(R):
    from bar_policy import action_decoder as D, history as Hs
    from bar_policy.state_encoder import collate

    class VllmBackend(R.ReferenceBackend):
        """ReferenceBackend with the history Transformer served by vLLM."""

        def __init__(self, policy, fspec, aspec, map_name):
            self.engine = engine_for(policy.history)
            super().__init__(policy, fspec, aspec, map_name)

        def reset(self):
            super().reset()
            self.salt = uuid.uuid4().hex

        @torch.no_grad()
        def state(self):
            if self.cached is not None:
                return self.cached
            p = self.policy
            episode = Hs.Episode(0, self.obs, self.items, self.kind, self.ref, self.step, self.pred_pos)
            tok, obs, items = Hs.collate_episodes([episode])
            tok = {k: v.to(self.device) for k, v in tok.items()}
            batch = {k: v.to(self.device) for k, v in collate(obs).items()}
            hidden = p.encoder(batch)
            own, valid = D.candidate_masks(batch)
            if items:
                y = D.collate_targets([t for _, t, _ in items], batch["unit_mask"].shape[1], p.max_recipients)
                y = {k: v.to(self.device) for k, v in y.items()}
                commands = p.history.cmd(y, hidden["unit_repr"][tok["cmd_obs"]])
            else:
                commands = hidden["state_token"].new_zeros(0, hidden["state_token"].shape[-1])
            x = p.embed(tok, hidden["state_token"], commands)
            if not torch.equal(tok["pos"][0].cpu(), torch.arange(tok["pos"].shape[1])):
                raise RuntimeError("B04 positions are not 0..T-1")
            h = self.engine.last_hidden(x[0].detach().to("cpu", torch.float32).contiguous(),
                                        tok["step"][0].tolist(), self.salt)
            g = len(self.obs) - 1
            self.cached = {
                "h": h[None].to(self.device),
                "unit_repr": hidden["unit_repr"][g : g + 1],
                "own": own[g : g + 1],
                "vt": valid[g : g + 1],
                "enc": self.obs[-1],
                "state_token": hidden["state_token"][g : g + 1],
            }
            return self.cached

    return VllmBackend


def register(backends):
    import parity_reference as R

    backends["vllm"] = make_backend_class(R)
    return backends["vllm"]
