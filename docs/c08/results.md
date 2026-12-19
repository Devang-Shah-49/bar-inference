# C08 Serving Comparison: Results

**Status: controlled measurements only. No live games were run.** Every number below stops at the recording executor or the serving boundary, and none includes engine communication or order application. Live-game integration with Team D's runner is still pending (`game_adapter` is `null` in every package manifest).

**Setup.** git `ee82d4b2` · checkpoint `temporal_h8.pt` (sha256 `e25b11f7…00b7`) · H = 8, float32 (TF32 off) · Tesla T4 (`cuda:0`; the host has two T4s) · driver 580.178.04, CUDA 13.0 · Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3, torchao 0.10.0 · recordings `trace_data01` and `trace_pinewood`, phases early / middle / late, 3 fresh-process repeats, 20 warm-up + 100 measured decisions per case. Raw outputs: `recording-h8/` (`candidate_summary.csv`, `phase_summary.csv`, `repeat_summary.csv`, `action_agreement.csv`, `all_timings.csv`, `run_manifest.json`), `packages-h8/`, `c06_capacity_summary.csv`.

## 1. Candidates and packaging

| Candidate | Description | Packaged | In recording run | In C06 capacity |
|---|---|---|---|---|
| `reference_fp32_eager` | reference implementation | yes | yes | `serial_eager` |
| `exact_fp32_cuda_graph_decoder` | same outputs, CUDA-graphed decoder | yes | yes | `serial_graphs` |
| `vllm_stream_inproc` | vLLM streaming, in-process | yes | **no** | `vllm_serial` |

Each package is a hash-manifested ZIP with the same checkpoint, encoder, action vocabulary, H and precision as its reported measurements. Only H = 8 was run and packaged here. No approximate (cached-window or quantized) candidate was packaged.

## 2. Recording-executor benchmark (rerun)

1,800 measured calls per candidate, 0 deadline misses at 100 ms for both. Response time = model work + queue wait.

| Candidate | Mean | p50 | p95 | p99 | Max |
|---|---|---|---|---|---|
| Reference eager | 8.73 ms | 8.18 | 12.59 | 19.96 | 43.04 |
| CUDA-graph decoder | 7.25 ms | 6.73 | 10.89 | 17.43 | 36.77 |

- **The graph decoder is faster at every level**: 17% lower mean, 13% lower p99.
- **The gap is stable.** Per-repeat means are 7.21-7.29 ms (graph) and 8.73-8.74 ms (eager); p99 ranges 16.5-17.7 vs 19.4-20.2. The 1.5 ms gap is far larger than the repeat spread. The graph decoder had the lower mean in all six recording/phase groups.
- **Cost rises later in the game and on `trace_pinewood`** (more units). Worst group p99: 29.7 ms (graph) vs 33.4 ms (eager), pinewood middle phase.
- **Queue wait is negligible** (mean 0.17 ms, max 0.43 ms), because the recording replays at a fixed pace of one decision per 15 frames.
- **Graph decoder memory and padding.** Mean peak GPU allocation 41.7 MiB vs 10.8 MiB for eager (max 65.7), and 102 vs 24 MiB reserved. It pads the decoder to size buckets and executes 1.37x the real unit slots (515,778 vs 376,554), with 0 fallbacks. Startup is one-time: about 0.3 s model load, about 2.0-2.3 s prefill, and 127 ms to capture the first graph bucket. Host peak is about 1.3 GB for both.

## 3. Action equality

Across all 18 cases (2 recordings x 3 phases x 3 repeats), the graph decoder's decoded orders equal the reference for **2,160 of 2,160 frames (agreement 1.0)**, with no missing frames in either direction. The per-case output-parity files report no mismatches.

## 4. Controlled capacity (C06 extract, 100 ms deadline)

Maximum games sustained (powers of two tested; the true limit lies between this and the first failing count), H = 8, FP32, 3 repeats, 0 client-limited runs.

| Backend / arm | Synchronized | Staggered | Burst |
|---|---|---|---|
| Native serial eager (= reference) | 8 | 8 | 4 |
| Native serial graphs (= graph decoder) | 8 | 8 | 8 |
| Native serial batched | 4 | 32 | 4 |
| Native fixed batch 8 | 16 | **1** | 8 |
| Native dynamic batching, 10 ms wait | 16 | **64** | 16 |
| Native dynamic batching, 2 ms wait | 16 | 64 | 8 |
| vLLM in-process, serial | 4 | 16 | **2** |

Every native arm delivered 306,401 decisions with 0 differing from running alone. The vLLM arms delivered 44,787 and ran in a different stack (torch 2.14.0+cu130 vs 2.11.0+cu129), so the vLLM comparison is not like for like.

## 5. Controlled vs live ranking

Not testable yet. In the recording executor the ranking is graph decoder before eager, which agrees with the capacity table (graphs ties eager or beats it, 8 vs 4 games under bursts). A reversal in live play is possible, since C05 showed the cache-vs-recompute ordering depends on hardware and these numbers exclude transport, engine submission and observation age. There is no live data to confirm or rule one out.

## 6. Provisional recommendation (controlled evidence only)

| Item | Value | Basis |
|---|---|---|
| Supported hardware | Tesla T4 | all runs |
| Policy | exact CUDA-graph decoder, H = 8, FP32 | identical orders, faster, lowest p99 |
| Cadence tested | 1 decision per 15 frames | recording replay |
| p99 latency | 17.4 ms | recording executor only |
| Sustainable concurrency | 8 games serial; up to 16 synchronized / 64 staggered with dynamic batching | C06, 100 ms deadline |
| Known failure conditions | fixed batch 8 with staggered games (1 game); vLLM serial under bursts (2 games); serial arms at 4-8 games | C06 |

The concurrency figure for the *packaged* candidates is the serial one (8). The 64-game dynamic-batching result is not among the packaged candidates, so adopting it would need its own packaging and live check.

## 7. Limitations and open items

1. **No live games.** There are no win rates or outcomes, no observation age, stale or rejected orders, queue growth, resets or restarts in game, no matched-seed comparison, and no replays. The issue's central questions about live reliability remain open.
2. **No per-stage breakdown.** The timings record only wall time, response time and queue wait. Observation acquisition, history preparation, transport, decoding and engine submission are not separated.
3. **vLLM is missing from the recording benchmark** and its C06 arm is confounded (Section 4).
4. **H = 1 was not run** for the recording benchmark or packaged here.
5. **Reproducibility gaps.** `git status` lists `bar_policy/` and `evidence/c08/` as untracked, so the commit alone does not capture the model code (the run manifest hashes the codec and script files, which covers most of it). The C06 CSV leaves checkpoint hash and repo commit blank and covers only the 100 ms deadline. A second person has not yet reproduced a headline number; the steps are in `reproduce.md`.
6. The recommendation covers one GPU model, one checkpoint and two recordings; confirm it holds live before treating it as final.
