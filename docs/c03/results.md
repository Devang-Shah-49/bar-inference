# C03 BAR policy in vLLM: feasibility results

This page covers five steps:

1. Environment probe.
2. The B04 backbone in vLLM with the window off.
3. The backbone with B04's timestep window.
4. The C02 decision checks through a vLLM backend.
5. One-game latency against eager PyTorch.

It also has the T4 parity baseline that steps 4 and 5 are checked against. Limitations are listed at the end.

## Summary

- B04's history backbone has the same structure as a Llama decoder: pre-RMSNorm, rotate-half RoPE with base 10000, grouped-query attention and SwiGLU, followed by a final RMSNorm. vLLM 0.34.0 runs a random Llama with B04's shape (d=64, 2 layers, 4 query and 2 key/value heads, head_dim 16) in **FP32 on a T4**. Inputs are prompt embeddings and the output is the last-token hidden state. The result matches Transformers to **1.67e-6** (tolerance 1e-4).
- For head_dim 16 in FP32 on Turing, vLLM's only candidate attention backend is **FlexAttention**. The same layout with head_dim 64 also allows Triton.
- Prefix caching works with prompt embeddings: there were 192 cached-token hits on a 201-token request, and the outputs did not change.
- PyTorch FlexAttention on the T4 reproduces B04's **timestep-window mask** (key visible if `step_q - step_k < H`) to 4.8e-7. vLLM's FlexAttention backend builds its mask by composing `mask_mod` functions, which is where this mask would be added.
- The **trained B04 backbone runs in vLLM** as a stock Llama model. With the window off it matches B04 to **7.2e-7** on all 909 C02 tokens (3 configurations x 7 segments). The weight conversion is exact: Transformers matches B04 to 0.0.
- Without the window mask, vLLM differs from what C02 serves by up to **0.88** (trained H=1) once a token has history older than H timesteps. That covers 237-293 of the 303 tokens per configuration. The window mask is therefore required; it is not a rounding detail.
- **B04's timestep window works in vLLM** without modifying vLLM. The FlexAttention backend's per-layer `logical_mask_mod` hook, plus a GPU table from position to timestep, matches B04 with its window to **9.5e-7** on all 909 tokens. The limit is one episode per scheduler step (see step 3).
- **The served BAR policy with its history in vLLM passes C02.** Through `check_parity.py --backend vllm` it agrees on 909/909 decisions, with a maximum logit difference of 4.8e-6, the same as the eager T4 path. Greedy and sampled orders are 100% equal, there is no closed-loop divergence, and all service checks pass.
- **Latency (T4, trained H=8, C01 workload at 2 Hz).** The best vLLM path, with the engine in-process and warmed up at startup, averages **19.1 ms** (p99 24.3, max 29.3, no deadline misses). Eager averages 11.1 ms on the T4 and 7.5 ms on the CPU, so vLLM is about 1.7-2.6x slower at batch one. About 12-13 ms of each decision is one vLLM request. That cost barely changes with prompt length (300-490 tokens) or cache hits, so it is fixed per-step engine overhead, not attention compute. Without warm-up, the first FlexAttention compiles (0.4-1.6 s) land on live decisions and miss the deadline.
- The adapter is about 490 lines: conversion 108, mask 103, backends 281. vLLM itself is unmodified.
- C02 parity reproduced on a **T4** using inputs rebuilt on Colab: 1,818/1,818 decisions agree, with a maximum logit difference of 4.8e-6. This is the eager reference the vLLM backends were checked against.

## Pinned environment

| | Probe run | C02 baseline run |
|---|---|---|
| GPU | Tesla T4 (cc 7.5), Colab | Tesla T4, Colab |
| Python | 3.13.16 | 3.13.16 |
| PyTorch | 2.14.0+cu130 (installed by vLLM) | 2.11.0+cu130 (C01 pin) |
| vLLM | **0.34.0** (V1 engine) | not installed |
| Transformers | 5.22.2 | not used |

vLLM needs its own PyTorch, so the vLLM path and the C01/C02 eager path use different PyTorch versions. Latency comparisons must state this.

## Compatibility of the B04 architecture with vLLM 0.34.0

| B04 component | B04 implementation | vLLM 0.34.0 | Status |
|---|---|---|---|
| Backbone blocks | RMSNorm (eps 1e-6), GQA 4/2, SwiGLU 172, final RMSNorm | Built-in `LlamaForCausalLM` | **Verified** with random weights, 1.67e-6 |
| Positions | RoPE rotate-half, base 10000, absolute token index within the episode | Llama neox-style RoPE; positions 0..T-1 per request | **Verified** (episode = one request) |
| Input tokens | OBS = encoder `state_token`, CMD = `CommandEmbed`, plus token-kind embedding | `enable_prompt_embeds=True` | **Verified** for the backbone. Encoder and CommandEmbed stay on the host |
| Hidden state output | `h` at the prediction token feeds the B02 decoder | Identity `lm_head` (vocab = d = 64) + `logprobs_mode="raw_logits"`, `logprobs=64` | **Verified** to recover `h` exactly |
| Head size / precision | head_dim 16, FP32 | Only FlexAttention qualifies on T4. Turing matmuls use IEEE FP32 (no TF32). FP16 differs by 2.7e-3 | **Verified**. FP32 required |
| Attention mask | Causal + window of the last H *timesteps* (variable tokens per timestep) + episode segments | Built-in sliding window counts tokens (`abs(q - kv) < W`), so it does not match. Per-layer `logical_mask_mod` hook on FlexAttention, called with per-request positions | **Verified** (step 3, 9.5e-7). Exact while each scheduler step holds one episode |
| C02 decisions and service checks | Stream backend (eager) | `VllmBackend` (`--backend vllm`) | **Verified** (909/909, 4.8e-6, all service checks) |
| Cache semantics | Stream = masked full pass. Effective history up to layers x H timesteps | Full-prefix request with the window mask + prefix caching gives the same computation, because each token's KV depends only on its own masked past | **Verified** by step 3 with prefix caching on |
| Cache layout | Per layer `[1, 2, n, 16]`, entries evicted by timestep | Paged KV, 64-token blocks by default. Tokens outside the window stay resident but masked | **Measured**: 475-757 MiB GPU per engine (eager: 155 MiB) |
| Prefix reuse | KV cache inside `HistoryStream` | Automatic prefix caching works with prompt embeddings | **Verified** (192 hits / 401 queries) |
| Pointer heads (recipients, target) | Over the K units of the order's own snapshot | Not vocabulary logits; no vLLM equivalent | Host-side B02 decoder, called by C02 code |
| Conditional heads | type, then recipients, then arguments | Logits processors only transform a vocabulary | Host-side, unchanged |
| Weight loading | `b04-history-checkpoint-v1` | Llama safetensors | **Verified** (`b04_llama.py`, exact in Transformers, 7.2e-7 in vLLM) |
| Model registration | n/a | `ModelRegistry.register_model` available | Not needed: the stock Llama path holds |
| Startup | n/a | 17 s eager, 55 s with CUDA graphs (tiny model, T4). Serving backend: 40 s to ready (26 s engine), 25 s in-process (11 s engine) | Measured |

## Environment probe details

`scripts/c03/probe_env.py`, evidence in [`evidence/c03/env_probe`](../../evidence/c03/env_probe).

| Run | Attention backend used | Startup s | Max abs diff vs Transformers | Passed |
|---|---|---:|---:|---|
| B04 shape, FP32 | FLEX_ATTENTION (only candidate) | 17.7 | 1.67e-6 | yes |
| head_dim 64, FP32 | TRITON_ATTN (candidates: Triton, Flex) | 32.8 | 2.15e-6 | yes |
| B04 shape, FP16 | FLEX_ATTENTION | 26.3 | 2.65e-3 | no (expected) |
| B04 shape, FP32, prefix caching | FLEX_ATTENTION | 17.2 | 7.15e-7 | yes |
| B04 shape, FP32, CUDA graphs | FLEX_ATTENTION | 54.9 | 1.67e-6 | yes |

- Prompt lengths 1, 7, 64 and 200, batched and one at a time. The reference is Transformers FP32 on the same GPU. FP32 rounding against an FP64 CPU pass is 1.7e-6.
- The probe run asked for each backend through `VLLM_ATTENTION_BACKEND`. vLLM 0.34 logs this variable as unknown and ignored it, so the five per-backend B04 runs are repeats of the default run. They still show that FlexAttention is the only candidate for this shape. The script now passes the `attention_backend` engine argument instead. The evidence comes from the run before that change.
- Standalone FlexAttention check: 256 tokens over 99 timesteps, H=8, 4/2 heads, head_dim 16, FP32. Compared with masked SDPA: eager 4.8e-7, compiled 1.8e-7.

## Step 2: trained B04 backbone in vLLM, window off

`scripts/c03/backbone_parity.py`, evidence in [`evidence/c03/backbone_causal`](../../evidence/c03/backbone_causal). Run on a Kaggle T4 with the same vLLM 0.34.0 and PyTorch 2.14.0 as the probe, and Transformers 5.20.2.

The C02 fixture events were replayed through C02's reference path to get the backbone inputs. These are the encoder state token or CommandEmbed plus the token-kind embedding, at positions 0..T-1. A game reset starts a new segment. Each config's weights were converted with `b04_llama.py`. vLLM then received one prompt-embeds request per token prefix: 303 requests per configuration. `h` was read from the identity `lm_head`.

| Config | Window H | Tokens / with history older than H | vLLM vs B04, window off | vLLM vs B04 with its window (what C02 serves) | Startup s | Generate s |
|---|---:|---|---:|---|---:|---:|
| random_h8 | 8 | 303 / 237 | 7.2e-7 | 7.2e-7 before eviction, up to 0.46 after | 56.9 (first engine) | 5.9 |
| trained_h1 | 1 | 303 / 293 | 7.2e-7 | 3.6e-7 before, up to 0.88 after | 25.5 | 2.2 |
| trained_h8 | 8 | 303 / 237 | 7.2e-7 | 7.2e-7 before, up to 0.64 after | 16.9 | 2.1 |

- All 21 segments pass against the window-off reference. Transformers loading the converted checkpoint matches B04 to 0.0 on CPU.
- The attention backend was FLEX_ATTENTION, the only candidate.
- Prefix-cache counters were not recorded: the engine had stats disabled. The script now enables them.
- Generate time covers 303 separate prefix requests per configuration. It is not a serving latency.

## Step 3: timestep-window mask

`FlexAttentionImpl.forward` in vLLM 0.34 checks the attention layer for a `logical_mask_mod` attribute. If one is set, that function replaces the causal mask. It is called with token positions within the request, after the backend has resolved the paged KV cache, and the backend combines it with its own validity check. `scripts/c03/vllm_window.py` sets this attribute on both layers through `LLM.apply_model`. The mask is `q >= kv and step[q] - step[kv] < H`, where `step` is a GPU table from position to timestep.

Evidence: [`evidence/c03/backbone_window`](../../evidence/c03/backbone_window), Kaggle T4, same versions as step 2.

| Config | vLLM vs B04 with its window, before / after the first eviction | vLLM vs B04 window off (window effect) | Startup s | Generate s |
|---|---|---:|---:|---:|
| random_h8 | 7.2e-7 / 7.2e-7 | up to 0.46 | 16.8 | 5.5 |
| trained_h1 | 6.0e-7 / 9.5e-7 | up to 0.88 | 17.0 | 5.4 |
| trained_h8 | 7.2e-7 / 9.5e-7 | up to 0.64 | 16.8 | 1.6 |

- All 21 segments pass. The mask was installed on both layers, the backend was FLEX_ATTENTION, and the differences on evicted tokens fell from up to 0.88 (step 2) to rounding.
- Prefix cache: 320 hits out of 7,541 queried tokens. vLLM 0.34's default KV block is **64 tokens**, and hits land only on full blocks. The C02 segments have at most 69 tokens, so few prefixes reach a block boundary. (The probe's 192 hits on a 201-token request were also 3 x 64.)
- Generate times include the first-call compilation of the masked FlexAttention kernel. They are not serving latencies.

Limits of this approach, as written:

- The hook receives positions but not the request. One table therefore serves all requests in a scheduler step, so they must all be prefixes of the same episode. This holds for one game per engine. Serving several games at once from one engine needs the request id or per-request data inside the mask. vLLM already passes `rswa_prefix_lens` this way through `CommonAttentionMetadata`; doing the same for timesteps is a change to vLLM itself.
- A token's KV depends on the table, so prefix-cache blocks must not be shared across episodes. Each episode uses its own `cache_salt`.
- `apply_model` sends a Python callable to the engine process, which requires `VLLM_ALLOW_INSECURE_SERIALIZATION=1`.
- CUDA graphs must be off. In full-graph mode the mask is fixed when the engine starts, before the hook is installed.

## Step 4: C02 decision checks with the history in vLLM

`scripts/c03/vllm_backend.py` plus `check_parity.py --backend vllm --devices cuda:0 --skip-controls`. Evidence is in [`evidence/c03/c02_vllm`](../../evidence/c03/c02_vllm). Run on a Kaggle T4 with vLLM 0.34.0 and PyTorch 2.14.0. The host-side encoder and decoder also ran under PyTorch 2.14, not C02's 2.11.

| Config | Decisions | Max logit diff | Greedy / sampled orders equal | Closed-loop divergence |
|---|---:|---:|---|---|
| random_h8 | 303 | 1.1e-6 | 100% / 100% | none |
| trained_h1 | 303 | 4.8e-6 | 100% / 100% | none |
| trained_h8 | 303 | 4.8e-6 | 100% / 100% | none |

All decisions are in the `rounding` class: none was bit-exact and none mismatched. The eager T4 path had the same maximum (4.8e-6).

Service checks (trained_h8) all pass. Hidden-state differences are 0.0 against the same game served alone:

- Three games interleaved with different history lengths: 120 decisions.
- Slot reuse after reset. The control that reuses a slot without reset differs by 0.19, as expected.
- Reset inside a game.
- Retries.
- A rejected out-of-order frame.
- Delayed responses of 0 to 60 frames.

The interleaved games run through one engine. Each request swaps the mask table, which is exact because requests are sent one at a time.

Engine statistics (`vllm_engines.json`):

- Startup took 26-28 s per engine, with three engines in one process.
- There were 2,887 requests, and each one reloaded the mask table.
- The `vllm:prefix_cache_*` counters are not per-engine totals. Every engine reports 5,312 hits out of 36,549 queried tokens (15%), which are the trained_h8 engine's own counts (step 5 counts per request). The low rate comes from the 64-token KV block: C02 episodes have at most 69 tokens, so a hit needs at least 64 earlier tokens. Re-encoding is not the cause: step 5's backend embeds each token once and gets exactly the same hits.

## Step 5 backend (`vllm_stream`) through C02

`VllmStreamBackend` computes each token's input vector once, when its snapshot or order arrives, as `HistoryStream` does. It only appends new positions to the mask table. Evidence: [`evidence/c03/c02_vllm_stream`](../../evidence/c03/c02_vllm_stream).

- 909/909 decisions pass with a maximum logit difference of 5.2e-6 (eager T4: 4.8e-6; tolerance 1e-4). Greedy and sampled orders are 100% equal, and all service checks pass.
- Mask table: 2,887 requests needed 180 full loads (new episodes, or another game in between) and 2,707 appends.
- Prefix cache: 14,912 of 86,831 prompt tokens were cached (17%). This is the same per engine as `vllm`. The 64-token block size, not the host-side encoding, limits hits on these short episodes.

## Step 5: one-game decision latency

`scripts/c03/latency.py`, evidence in [`evidence/c03/latency`](../../evidence/c03/latency). Kaggle T4, PyTorch 2.14.0, vLLM 0.34.0, trained H=8.

Workload, following C01: both recordings, early/middle/late phases, 254 context observations including 20 paced warm-ups, then 100 steady decisions at 2 Hz. That gives 600 steady decisions per path. Response time runs from scheduled release to serialized orders, including queue wait. Every path uses the same C02 backend interface and greedy decoder. Only the history computation differs.

| Path | Mean ms | p50 | p99 | Max | Misses > 100 ms | History stage ms | vLLM table / generate ms | Cached prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| eager_cuda (B04 stream) | 11.11 | 10.43 | 25.37 | 49.8 | 0 | (inside observe) | | |
| eager_cpu, 1 thread | 7.45 | 7.16 | 14.50 | 26.7 | 0 | (inside observe) | | |
| vllm_full (step 4 backend) | 71.25 | 52.14 | 532.12 | 2801.4 | 7 | 53.1 | 1.84 / 18.44 | 91% |
| vllm_stream | 23.90 | 22.43 | 28.81 | 433.5 | 2 | 16.9 | 1.85 / 14.35 | 91% |
| vllm_stream, in-process engine | 20.11 | 18.78 | 25.86 | 393.4 | 2 | 13.3 | 0.15 / 12.78 | 91% |
| vllm_stream, 16-token blocks | 23.06 | 22.84 | 29.59 | 34.0 | 0 | 16.0 | 1.84 / 13.45 | 98% |

| Path | Ready s (engine s) | GPU used at end MiB | RSS incl. engine MiB | Orders equal to eager_cuda | Max hidden diff |
|---|---|---:|---:|---:|---:|
| eager_cuda | 0 | 155 | 1,736 | 100% | 0 |
| eager_cpu | 0 | 105 | 1,113 | 100% | 1.2e-6 |
| vllm_full | 39.5 (25.5) | 713 | 4,593 | 100% | 9.5e-7 |
| vllm_stream | 39.8 (25.7) | 625 | 4,516 | 100% | 7.2e-7 |
| vllm_stream, in-process | 25.2 (11.3) | 475 | 2,660 | 100% | 7.2e-7 |
| vllm_stream, 16-token blocks | 39.7 (25.7) | 757 | 4,533 | 100% | 9.5e-7 |

C01 measured 8.3-9.7 ms mean for trained H=8 on the T4, so eager_cuda here is 1-2 ms slower. The difference is probably C02's backend bookkeeping and the different PyTorch version (2.14 vs 2.11); it has not been confirmed.

Where the time goes:

- **One vLLM request costs about 13 ms**, whatever its length. Steady requests carry 300-490 tokens, of which about 9 are new, and their median `generate` time stays between 13.1 and 13.7 ms in every phase. 16-token blocks raise cache hits from 91% to 98% without lowering latency. The cost is therefore the engine's fixed per-step work (scheduling, input processing, metadata and block-mask construction, eager kernel launches), not attention compute. CUDA graphs could cut part of it, but full-graph mode is incompatible with the mask hook as installed (step 3).
- **Inter-process messages cost about 4 ms.** Running the engine core in-process cuts mask-table updates from 1.85 to 0.15 ms and `generate` from 14.4 to 12.8 ms. It also halves startup.
- **Host-side input preparation matters more than vLLM.** `vllm_full` re-encodes the whole episode at every decision, which takes about 33 ms and grows with the episode. `vllm_stream` embeds each token once, as `HistoryStream` does.
- **Compile spikes.** FlexAttention compiles a kernel the first time it sees a new attention shape. That happens on the first request and again when the cached prefix first reaches certain block counts. Each compile costs 0.4-1.6 s. Under 2 Hz pacing, a spike delays the next few decisions too (queue wait). This caused all 7 + 2 + 2 deadline misses, all in the first phase each process ran. With 16-token blocks the spikes happened to fall in the warm-up. The engine now has an optional startup warm-up (`C03_VLLM_PREWARM_TOKENS`) that replays a synthetic growing episode to trigger these compiles before serving. See the rerun below.
- Episodes here reach at most 489 tokens (254 context observations plus 100 decisions with their orders). A whole game lasts thousands of tokens. B04's window keeps eager cost constant, while every vLLM request carries the whole episode, and the mask has no block pruning. Longer episodes are not measured.

### Rerun with engine warm-up

Evidence: [`evidence/c03/latency_prewarm`](../../evidence/c03/latency_prewarm). Same workload, vLLM paths only, `--prewarm-tokens 1024`. At startup each engine replays a synthetic 1,024-token episode in 179 growing requests, which takes 3.6-5.6 s. The compile spikes (0.35-1.6 s each) all happened during this replay.

| Path | Mean ms | p50 | p99 | Max | Misses | History ms (table / generate) | Ready s (engine s) | Orders equal to eager_cuda |
|---|---:|---:|---:|---:|---:|---|---|---:|
| vllm_stream | 22.99 | 22.48 | 30.59 | 39.3 | 0 | 15.42 (1.80 / 12.92) | 44.8 (26.2) | 100% |
| vllm_stream, in-process | **19.07** | 18.94 | 24.27 | 29.3 | 0 | 12.23 (0.15 / 11.66) | 29.0 (11.3) | 100% |
| vllm_stream, 16-token blocks | 23.48 | 23.15 | 32.12 | 38.7 | 0 | 16.16 (1.85 / 13.61) | 45.6 (25.9) | 100% |

- No decision exceeded 40 ms. The steady-state tail is now 1.2-1.3x the mean, close to eager's shape.
- Orders were compared with the earlier run's `eager_cuda` orders, all 720 decisions including warm-ups. Hidden states were not compared, because `eager_cuda` was not rerun.
- 16-token blocks give no latency benefit, which matches the fixed per-request cost.

## C02 parity baseline on T4

Inputs were rebuilt on Colab with `scripts/c01/prepare_inputs.py`, and `scripts/c02/check_parity.py` was run on CPU and T4. Evidence is in [`evidence/c03/c02_t4_baseline`](../../evidence/c03/c02_t4_baseline). The fixtures themselves are not committed; their hashes are in `fixtures/manifest.json`.

| Device | Max logit diff (random H=8 / trained H=1 / trained H=8) | Decisions | Orders equal |
|---|---|---:|---:|
| CPU | 6.6e-7 / 2.9e-6 / 2.9e-6 | 909 | 100% |
| T4 | 1.1e-6 / 4.8e-6 / 4.3e-6 | 909 | 100% |

All 5 negative controls were caught and all 21 service checks passed. `cases.csv` is identical to the C02 evidence: same windows, decisions, orders and skipped orders.

**Input versions differ from the C02 author's.** The action codec matches (`b398309f…`). The feature codec (`ba8986d7…` vs `1c94c8fa…`) and all checkpoint hashes differ. This is likely platform-dependent normalization fitted during reconstruction; it has not been confirmed. C03 results must therefore use this `c01-inputs` with these fixtures. C02 refuses mismatched hashes.

| Config | Checkpoint sha256 |
|---|---|
| random_h8 | `6a78d6c8b9a6a9c5cd10e57887eb3f4bdeab73b3d2b7ff9d42a83e92af9fe794` |
| trained_h1 | `3c70d089e3291fbb634e5d1970e93f109fd86985107a0b91b578ad22eba78903` |
| trained_h8 | `911be9ce82adddc1bf725c82a17beb9dd1fe4ab82088a1e29f9b74a93ba92f57` |

## Limitations

- **Long episodes are not measured.** Latency episodes reach at most 489 tokens (254 context observations plus 100 decisions); a whole game runs to thousands of tokens. Eager cost stays constant because B04's stream evicts keys/values outside the window. Every vLLM request carries the whole episode, though. Tokens outside the window stay in the paged cache, and the mask does not prune their blocks. How request time grows with episode length is therefore unknown.
- **One game per scheduler step.** The mask hook receives positions but not the request, so one timestep table serves each step. Several games are served correctly when requests go one at a time, but they cannot be batched together. Batching needs per-request timestep data inside the mask, which is a change to vLLM (step 3).
- **Engine settings the adapter depends on.** CUDA graphs off (`enforce_eager=True`). `VLLM_ALLOW_INSECURE_SERIALIZATION=1`, because `apply_model` sends the mask to the engine process. FP32, because FP16 differs by 2.7e-3. Startup warm-up, without which kernel compiles of 0.4-1.6 s land on live decisions.
- **Scope of the latency comparison.** One configuration (trained H=8) on one GPU (Kaggle T4), batch one, greedy. The warm-up rerun compared orders with the earlier `eager_cuda` run but not hidden states. vLLM installs PyTorch 2.14, so these runs used 2.14 on both the vLLM and eager paths, while C01/C02 pin 2.11.
- **Inputs.** The reconstructed checkpoints and feature codec differ from the C02 author's (see the T4 baseline above). All C03 results use one consistent `c01-inputs` and the fixtures built from it.
