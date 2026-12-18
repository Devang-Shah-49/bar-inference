Setup. B04 commit 1cca97da · checkpoint temporal_h8.pt · H = 8, 2 layers, 4 query / 2 KV heads, head dim 16, float32 · controlled stream of 24 timesteps / 50 tokens (3 complete windows) · vLLM 0.11.0 (b8b302cd) · HAL reference cdf84f90. Raw outputs: results.csv, recorded_games.csv, async_reset.csv, sweep.csv, vllm_prefix_cache.*, hal_temporal_cache.json, completion.json.

1. Reference computations and information retained

B04 implements one architecture: a causal Transformer with a sliding-window KV cache. The append-only stream and recurrent-state variants named in the issue are not defined in B04 and are not covered here.

Path	What it computes	Timesteps visible to the newest token
Exact-window recompute	last H timesteps from scratch	exactly H = 8
Masked full pass (training)	same mask at every layer	up to 1 + L(H−1) = 15
Stream (KV cache)	same computation, incremental	up to 15 (identical to full pass)

Positions are RoPE on the absolute token index (scores depend only on differences, so eviction needs no re-rotation). Unit identities are per-snapshot slots; pooled tokens exist only inside a CMD vector; B04 has no explicit time-delta feature. A cached layer-2 key was built while now-evicted timesteps were still visible, so the stream carries information from timesteps that have left the raw window. See retained_info.png.

2. Fresh vs incremental across eviction (controlled stream)

Worst case per phase, trained checkpoint, all seven heads:

Phase (tokens)	Stream vs full pass	Recompute vs stream
Warm-up (16)	≤ 1.2e-6	≤ 1.2e-6
First eviction (2)	≤ 1.4e-6	≤ 3.2e-3 (location); type 2.4e-3
Repeated eviction (32)	≤ 1.2e-6	≤ 9.8e-3 (location); KL ≤ 1.0e-5; TV ≤ 2.1e-3

Max absolute logit error shown. Action disagreement is 0 on every head and phase. The stream matches the training computation exactly (float noise), and diverges from exact-H recompute only after the first eviction, as the receptive-field analysis predicts. The gap is small on this checkpoint; B04's 0.15 was measured with random weights.

Async reset. After reset() at four points (after warm-up, at first eviction, mid-timestep, steady state), a new episode matches a fresh stream with max error 0.0. The definition of "asynchronous" is still pending from Team B, so this covers only the reset points listed.

3. Recorded games (C02 procedure)

Six cases (quiet opening, construction, several orders in one frame, combat, disappearing target, game reset), 303 decisions per head. Max abs error ≤ 2.4e-6, KL ≤ 7.3e-13, action disagreement 0, top-1 and mask agreement on every decision. Errors are at float-noise level, which suggests this is the stream-vs-full-pass comparison rather than stream-vs-exact-recompute; recorded_games.csv has no pair column. Confirm which pair this is and whether the cases run past H timesteps.

4. Faynt ring buffer and HAL temporal cache
Faynt ring buffer. Caches per-layer projected K/V only; visible history is every token in the last H timesteps with the same layerwise semantics as HistoryStream. Max abs difference from the B04 stream is 4.8e-7 over 50 tokens (not bit-exact, within float tolerance). Capacity 32 tokens (16,384 B) vs at most 19 active tokens (9,728 B).
HAL-style comparison. Incremental cache vs exact rolling recompute. Receptive field is 8 timesteps for recompute and up to 15 for the cache (1 + layers·(H−1)). Per-head errors are those in Section 2.
5. vLLM prefix caching

This is a hash-level simulation of vLLM 0.11.0's automatic prefix caching (block size 16; hash = sha256 of parent block hash, block start, and the float32 embedding bytes). vLLM itself did not run this architecture. Equal context reproduces the hash and a change to any preceding context invalidates all later blocks (both verified).

Phase	Episodes/tokens	Mean prefix hit rate
Warm-up	16	0.00
First eviction	2	0.47
Repeated eviction	32	0.31
Reset	16	0.06

Splitting the repeated-eviction rows by what happened: steps that start a new timestep (an eviction) had 0 hits in all 15 cases, while steps that only appended a command had a mean of 0.59 (n = 17). Warm-up and reset are near zero because contexts are shorter than one 16-token block. Reuse therefore collapses exactly when the window shifts. Short contexts and only 2 episodes make these rates coarse.

6. Latency and memory (curves.png, sweep.csv)

The checked-in timing values are hardware-unverified: the entrypoint in the
prior code loaded the checkpoint explicitly on CPU, while the saved completion
manifest records no device. The prose claim that these values came from a
Kaggle T4 is not substantiated. Rerun C05 before making GPU latency claims.

Steady state after two or more full windows, ms per token, history part only, mean ± sd over 3 blocks. Window overridden at inference (the model was trained at H = 8), so these are serving costs, not quality at other H.

H	Window tokens	Stream	Recompute	KV cache
4	6	1.49 ± 0.05	1.48 ± 0.04	3.0 KiB
8	18	1.48 ± 0.01	1.70 ± 0.07	9.5 KiB
16	35	1.60 ± 0.09	1.86 ± 0.07	18.5 KiB
32	63	1.57 ± 0.07	2.33 ± 0.13	31.5 KiB

Recompute grows with the window and the stream stays roughly flat, so the cache pays off from H = 8 (about 1.15x) to H = 32 (about 1.5x). The flat stream curve points to per-call overhead dominating at these sizes. Cache memory grows linearly (512 B per token across both layers). Process peak RSS is identical for both paths (~376 MB) and is not informative here; ignore it.

7. Limitations and open items
The stream's quality as an approximate policy is not evaluated. The stream sees up to 15 timesteps where exact-H sees 8. Only numerical agreement is shown; there is no accuracy comparison and no live-game result, which the issue asks for.
Controlled streams use random token vectors, not real encoder outputs.
The vLLM numbers are a simulation; no vLLM runtime or latency was measured.
Hardware metadata and synchronized GPU timings are now recorded by the C05
runner. Existing evidence still needs a CUDA rerun before it can support a GPU
recommendation.
"Asynchronous reset" needs a definition from Team B.
The Dec 1 checkpoint and Dec 4 due dates have passed; confirm the revised target.
