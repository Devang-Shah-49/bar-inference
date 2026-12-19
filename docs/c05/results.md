# C05 Cache Study: Results

**Setup.** B04 commit `1cca97da` · checkpoint `temporal_h8.pt` · H = 8, 2 layers, 4 query / 2 KV heads, head dim 16, float32 · Tesla T4 (cuda:0, capability 7.5), torch 2.11.0+cu130, timings synchronize CUDA · controlled stream of 24 timesteps / 50 tokens (3 complete windows) · vLLM 0.11.0 (`b8b302cd`) · HAL reference `cdf84f90`. Raw outputs are in `evidence/c05/`: `results.csv`, `recorded_games.csv`, `async_reset.csv`, `sweep.csv`, `vllm_prefix_cache.*`, `hal_temporal_cache.json`, `completion.json`.

## 1. Reference computations and information retained

B04 implements one architecture: a causal Transformer with a sliding-window KV cache. The append-only stream and recurrent-state variants named in the issue are not defined in B04 and are **not covered here**.

| Path | What it computes | Timesteps visible to the newest token |
|---|---|---|
| Exact-window recompute | last H timesteps from scratch | exactly H = 8 |
| Masked full pass (training) | same mask at every layer | up to 1 + L(H−1) = 15 |
| Stream (KV cache) | same computation, incremental | up to 15 (identical to full pass) |

Positions are RoPE on the absolute token index (scores depend only on differences, so eviction needs no re-rotation). Unit identities are per-snapshot slots, pooled tokens exist only inside a CMD vector, and B04 has no explicit time-delta feature. A cached layer-2 key was built while now-evicted timesteps were still visible, so the stream carries information from timesteps that have left the raw window. See `retained_info.png`.

## 2. Fresh vs incremental across eviction (controlled stream)

Worst case per phase over all seven heads (max absolute logit error):

| Phase (tokens) | Stream vs full pass | Recompute vs stream |
|---|---|---|
| Warm-up (16) | ≤ 1.2e-6 | ≤ 1.2e-6 |
| First eviction (2) | ≤ 9.5e-7 | ≤ 3.2e-3 (location); type 2.4e-3 |
| Repeated eviction (32) | ≤ 9.5e-7 | ≤ 9.8e-3 (location); KL ≤ 1.0e-5; TV ≤ 2.1e-3 |

**Action disagreement is 0 on every head and phase.** The stream matches the training computation to float noise and diverges from exact-H recompute only after the first eviction, as the receptive-field analysis predicts. The gap is small on this trained checkpoint (B04's 0.15 was random weights).

**Async reset.** After `reset()` at four points (after warm-up, at first eviction, mid-timestep, steady state), a new episode matches a fresh stream with max error 0.0. "Asynchronous" is still undefined by Team B, so this covers only those points.

## 3. Recorded games (C02 procedure)

Six cases (quiet opening, construction, several orders in one frame, combat, disappearing target, game reset), 303 decisions per head. Max abs error ≤ 2.4e-6, KL ≤ 1.0e-12, action disagreement 0, top-1 and mask agreement on every decision. These errors are float-noise level, so they show the stream agrees with the training-computation reference; they do not measure the stream-vs-exact-recompute gap from Section 2.

## 4. Faynt ring buffer and HAL temporal cache

- **Faynt ring buffer.** Caches per-layer projected K/V only. Visible history is every token in the last H timesteps with the same layerwise semantics as `HistoryStream`; circular storage changes allocation, not computation. Max abs difference from the B04 stream is 7.2e-7 over 50 tokens (not bit-exact, within float tolerance). Capacity 32 tokens (16,384 B) vs at most 19 active tokens (9,728 B).
- **HAL-style comparison.** Incremental cache vs exact rolling recompute. Receptive field is 8 timesteps for recompute and up to 15 for the cache (`1 + layers·(H−1)`). Per-head errors are in Section 2.

## 5. vLLM prefix caching

This is a **hash-level simulation** of vLLM 0.11.0 automatic prefix caching (block size 16; hash = sha256 of parent block hash, block start, and float32 embedding bytes). vLLM did not run this architecture. Identical context reproduces the hash and a change to any preceding context invalidates all later blocks (both verified).

| Phase | Tokens | Mean prefix hit rate |
|---|---|---|
| Warm-up | 16 | 0.00 |
| First eviction | 2 | 0.47 |
| Repeated eviction | 32 | 0.31 |
| Reset | 16 | 0.06 |

Splitting repeated-eviction steps by what happened: **steps that start a new timestep (an eviction) had 0 hits in all 15 cases**, while steps that only appended a command averaged 0.59 (n = 17). Reuse collapses exactly when the window shifts. Warm-up and reset are near zero because contexts are shorter than one 16-token block. Two short episodes make these rates coarse.

## 6. Latency and memory (`curves.png`, `sweep.csv`)

Steady state after two or more full windows, history part only, mean ± sd over 3 blocks. The window is overridden at inference (the model was trained at H = 8), so these are serving costs, not quality at other H.

| H | Window tokens | Stream (ms/token) | Recompute (ms/token) | KV cache | Peak extra GPU alloc: stream / recompute |
|---|---|---|---|---|---|
| 4 | 6 | 3.41 ± 0.03 | 2.90 ± 0.02 | 3.0 KiB | 16.0 / 32.5 KiB |
| 8 | 18 | 3.53 ± 0.08 | 2.87 ± 0.09 | 9.5 KiB | 24.0 / 62.5 KiB |
| 16 | 35 | 3.42 ± 0.02 | 2.96 ± 0.06 | 18.5 KiB | 34.0 / 112.0 KiB |
| 32 | 63 | 3.56 ± 0.09 | 3.00 ± 0.05 | 31.5 KiB | 66.5 / 290.0 KiB |

- **On this T4 the exact recompute is 15-20% faster than the cached stream at every window**, and both are nearly flat in H. At this model size each call is dominated by per-operation overhead rather than attention work, so the cache's savings never show. The extra ops in the stream path (cache concatenation, eviction indexing) are a likely cause, but I did not isolate it. An earlier run on a device that was not recorded showed the opposite ordering (stream faster from H = 8), so the ranking depends on hardware and should be rechecked in the live path (C08).
- **Memory.** The stream's transient GPU allocation is smaller at every H (2x at H = 4, 4.4x at H = 32) because recompute rebuilds activations for the whole window. The persistent KV cache grows linearly at 512 B per token. Process RSS is identical (~1.33 GB, dominated by the CUDA context) and uninformative.

## 7. Limitations and open items

1. **The stream's quality as an approximate policy is not evaluated.** It sees up to 15 timesteps where exact-H sees 8. Only numerical agreement is shown; there is no accuracy comparison and no live-game result, which the issue asks for.
2. Controlled streams use random token vectors, not real encoder outputs.
3. The vLLM numbers are a simulation; no vLLM runtime or latency was measured.
4. Latency was measured on one GPU with a small model and a single stream. Batched or multi-game behavior is C06's question.
5. "Asynchronous reset" still needs a definition from Team B.
6. The Dec 1 checkpoint and Dec 4 due dates have passed; confirm the revised target.
