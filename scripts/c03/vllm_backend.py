"""C02 backends that run the B04 history backbone in vLLM (C03 steps 4 and 5).

`VllmBackend` keeps C02's ReferenceBackend bookkeeping (observe, commit, reset) and its host-side
work. It encodes the episode's snapshots, embeds OBS and CMD tokens, and runs the B02 decoder.
The history Transformer, the only part that keeps state across decisions, runs in vLLM:

  - The backbone is converted to a stock Llama checkpoint (b04_llama.py). Each decision is one
    prompt-embeds request holding the whole episode so far. The hidden state of its last token
    comes back through the identity lm_head with logprobs_mode="raw_logits".
  - B04's timestep window is applied by the FlexAttention mask hook (vllm_window.py). The
    position-to-timestep table is appended to while the same episode grows, and reloaded when
    another episode uses the engine.
  - Automatic prefix caching reuses the KV of the episode's earlier tokens. Each episode, which
    `reset()` starts, has its own cache_salt, because a token's KV depends on the episode's table.

One engine per checkpoint and window is shared by every backend in the process. Requests are sent
one at a time (`generate` blocks), so a scheduler step never mixes episodes. That is what the
single mask table needs. Several games are served correctly, but not batched together.

Two backends:

  vllm         `VllmBackend` (step 4). Host side as C02's ReferenceBackend: the whole episode is
               re-encoded at every decision, padded to its largest unit count.
  vllm_stream  `VllmStreamBackend` (step 5). Host side as C02's StreamBackend: each token's input
               vector is computed once, when its snapshot or order arrives, and reused. Earlier
               tokens are then byte-identical across decisions, which prefix caching needs.

Register with `register(parity_reference.BACKENDS)`. scripts/c02/check_parity.py does this for
`--backend vllm` and `--backend vllm_stream`.

Environment: C03_VLLM_BLOCK_SIZE sets the KV block size (vLLM 0.34 default 64), which is also the
prefix-cache granularity. C03_VLLM_PREWARM_TOKENS=N replays an N-token synthetic episode at startup
so FlexAttention's kernel compiles happen before serving. C03_VLLM_INPROC=1 runs the engine core inside this process
(VLLM_ENABLE_V1_MULTIPROCESSING=0), so mask-table updates and requests skip inter-process messages.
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
INPROC = os.environ.get("C03_VLLM_INPROC", "0") == "1"
# vLLM 0.34 defaults to 64-token KV blocks; prefix-cache hits land on block boundaries.
BLOCK_SIZE = int(os.environ["C03_VLLM_BLOCK_SIZE"]) if os.environ.get("C03_VLLM_BLOCK_SIZE") else None
# Tokens of a synthetic episode replayed at startup (0 = off). FlexAttention compiles a kernel for each
# new attention shape; without warm-up those compiles (0.4-1.6 s) land on live decisions.
PREWARM_TOKENS = int(os.environ.get("C03_VLLM_PREWARM_TOKENS", "0"))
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
        if INPROC:
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams

        if _WORKDIR is None:
            _WORKDIR = tempfile.mkdtemp(prefix="c03-vllm-")
        model_dir = os.path.join(_WORKDIR, key[:16])
        b04_llama.write_llama(history, model_dir, max_positions=MAX_MODEL_LEN)
        self.d = history.norm.weight.shape[0]
        self.window = int(history.window)
        start = time.perf_counter()
        execution = os.environ.get("C03_VLLM_EXECUTION", "eager")
        compilation = {
            "eager": {"mode": 0, "cudagraph_mode": "NONE"},
            "NONE": {"mode": 3, "cudagraph_mode": "NONE"},
            "PIECEWISE": {"mode": 3, "cudagraph_mode": "PIECEWISE"},
        }[execution]
        self.llm = LLM(
            model=model_dir, dtype="float32", seed=0,
            enforce_eager=execution == "eager", compilation_config=compilation,
            enable_prompt_embeds=True, skip_tokenizer_init=True, max_model_len=MAX_MODEL_LEN,
            max_logprobs=self.d, logprobs_mode="raw_logits", enable_prefix_caching=True,
            kv_cache_memory_bytes=KV_CACHE_BYTES, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            disable_log_stats=False, **({"block_size": BLOCK_SIZE} if BLOCK_SIZE else {}),
        )
        self.startup_s = time.perf_counter() - start
        config = self.llm.llm_engine.vllm_config
        self.compilation_mode = config.compilation_config.mode.name
        self.cudagraph_mode = config.compilation_config.cudagraph_mode.name
        try:
            self.block_size = self.llm.llm_engine.vllm_config.cache_config.block_size
        except AttributeError:
            self.block_size = BLOCK_SIZE
        self.mask_info = vllm_window.install(self.llm, self.window, MAX_MODEL_LEN)
        self.params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=self.d, detokenize=False)
        self.loaded = None  # (episode salt, tokens) currently in the mask table
        self.requests = self.table_loads = self.table_appends = 0
        self.prompt_tokens = self.cached_tokens = 0
        self.last = {}  # timings and token counts of the latest request
        # vLLM needs room for one output token, so the longest prompt is MAX_MODEL_LEN - 1.
        self.prewarm = self._prewarm(min(PREWARM_TOKENS, MAX_MODEL_LEN - 1)) if PREWARM_TOKENS else None
        self.requests = self.table_loads = self.table_appends = 0
        self.prompt_tokens = self.cached_tokens = 0

    def _prewarm(self, tokens):
        """Replay a synthetic growing episode, as a game would, so kernels compile before serving.

        Requests grow by 1, 3 or 9 tokens (one snapshot plus a few orders), and several timesteps
        pass between them, as in a game. Its own cache salt keeps its blocks away from real episodes.
        """
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(tokens, self.d, generator=generator)
        steps = [i // 2 for i in range(tokens)]
        start, times, length, grow = time.perf_counter(), [], 0, (1, 3, 9)
        for i in range(10**9):
            length = min(tokens, length + grow[i % 3] if length else min(tokens, 256))
            begin = time.perf_counter()
            self.last_hidden(x[:length].contiguous(), steps[:length], "c03-prewarm")
            times.append(round((time.perf_counter() - begin) * 1e3, 1))
            if length == tokens:
                break
        self.loaded = None
        return {"tokens": tokens, "requests": len(times), "seconds": round(time.perf_counter() - start, 2),
                "slowest_ms": sorted(times)[-5:], "last_ms": times[-5:]}
    def last_hidden(self, x, steps, salt):
        """h of the last token of `x` [T, d] (CPU float32) with timesteps `steps`."""
        import vllm_window

        start = time.perf_counter_ns()
        # Same episode, grown: only the new positions change in the table.
        first = self.loaded[1] if self.loaded and self.loaded[0] == salt and self.loaded[1] <= len(steps) else 0
        if first < len(steps):
            vllm_window.set_episode(self.llm, steps[first:], first)
            if first:
                self.table_appends += 1
            else:
                self.table_loads += 1
        self.loaded = (salt, len(steps))
        loaded = time.perf_counter_ns()
        out = self.llm.generate([{"prompt_embeds": x, "cache_salt": salt}], self.params, use_tqdm=False)
        done = time.perf_counter_ns()
        cached = out[0].num_cached_tokens or 0
        self.requests += 1
        self.prompt_tokens += len(steps)
        self.cached_tokens += cached
        self.last = {"table_ms": (loaded - start) / 1e6, "generate_ms": (done - loaded) / 1e6,
                     "prompt_tokens": len(steps), "cached_tokens": cached, "table_rows_sent": len(steps) - first}
        entry = out[0].outputs[0].logprobs[0]
        return torch.tensor([entry[i].logprob for i in range(self.d)], dtype=torch.float32)

    def stats(self):
        out = {"startup_s": round(self.startup_s, 2), "window": self.window, "inproc": INPROC,
               "block_size": self.block_size, "prewarm": self.prewarm,
               "compilation_mode": self.compilation_mode, "cudagraph_mode": self.cudagraph_mode,
               "requests": self.requests, "table_loads": self.table_loads, "table_appends": self.table_appends,
               "prompt_tokens": self.prompt_tokens, "cached_tokens": self.cached_tokens, "mask": self.mask_info,
               "note": "prompt/cached tokens are per engine; vllm:prefix_cache_* metrics are process-wide"}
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

    class VllmStreamBackend:
        """StreamBackend's host side (each token embedded once) with the history in vLLM."""

        def __init__(self, policy, fspec, aspec, map_name):
            self.policy, self.fspec, self.aspec, self.map_name = policy, fspec, aspec, map_name
            self.device = next(policy.parameters()).device
            self.engine = engine_for(policy.history)
            self.reset()

        def reset(self):
            self.tokens, self.steps, self.step = [], [], -1
            self.cur = self.cached = None
            self.salt = uuid.uuid4().hex

        def set_map(self, map_name):
            self.map_name = map_name

        def _push(self, vector):
            self.tokens.append(vector[0].detach().to("cpu", torch.float32))
            self.steps.append(self.step)
            self.cached = None

        @torch.no_grad()
        def observe(self, row):
            p = self.policy
            enc = self.fspec.encode(row, map_name=self.map_name)
            b = {k: v.to(self.device) for k, v in collate([enc]).items()}
            out = p.encoder(b)
            own, vt = D.candidate_masks(b)
            self.cur = (enc, out, own, vt)
            self.step += 1
            self._push(out["state_token"] + p.history.kind.weight[Hs.OBS])
            return enc

        @torch.no_grad()
        def commit(self, targets):
            if self.cur is None:
                raise RuntimeError("call observe() first")
            p = self.policy
            _, out, _, _ = self.cur
            y = {k: v.to(self.device) for k, v in
                 D.collate_targets([targets], out["unit_repr"].shape[1], p.max_recipients).items()}
            self._push(p.history.cmd(y, out["unit_repr"]) + p.history.kind.weight[Hs.CMD])

        def current_enc(self):
            return self.cur[0]

        @torch.no_grad()
        def state(self):
            if self.cached is not None:
                return self.cached
            enc, out, own, vt = self.cur
            h = self.engine.last_hidden(torch.stack(self.tokens), self.steps, self.salt)
            self.cached = {"h": h[None].to(self.device), "unit_repr": out["unit_repr"], "own": own,
                           "vt": vt, "enc": enc, "state_token": out["state_token"]}
            return self.cached

    return VllmBackend, VllmStreamBackend


def register(backends):
    import parity_reference as R

    backends["vllm"], backends["vllm_stream"] = make_backend_class(R)
    return backends["vllm"], backends["vllm_stream"]
