# C00 Faynt benchmark results

## Summary

Inference-path measurements for the released Faynt checkpoint on recorded Melee inputs. Native cached stepping uses less peak allocated memory but has higher mean latency than full recomputation at batches 1 and 8. Batched gathering reduces batch-8 cached latency by **19.65%** and beats full recomputation by **8.76%** in the longest history band; full recomputation retains the lowest overall mean.

## Run and workload

| Setting | Value |
|---|---|
| Hardware | One Tesla T4 (`cuda:0`); two GPUs visible |
| Backend / precision | PyTorch 2.11.0+cu130 eager; FP32 weights, compute and cache |
| Environment | Python 3.13.16; CUDA 13.0; driver 580.178.04 |
| Model | `frisson-labs/Faynt-10M-Expert`, revision `2314a8c675503f8325653b6dc407b8d4ef6d62c4` |
| Batch / context | B=1, 8; growing prefixes of 1–256 frames |
| Warm-up / repeats | 256 calls per path before each timing repeat; 3 repeats |
| Batch 8 contents | 8 clips measured separately at batch 1; eight distinct histories at batch 8 |
| Timed calls per path | Original: 1,536 per batch size; expanded: 6,144 at B=1 and 768 at B=8 |

| Replay | Clip starts (frames) | Stage |
|---|---|---|
| `itemExport.slp` | 64, 640 | Battlefield |
| `techTester.slp` | 64, 640, 1280 | Final Destination |
| `facingDirection.slp` | 64, 640, 1280 | Pokémon Stadium |

- **Full recompute:** prefix through the backbone; greedy head on the last frame.
- **Native cache:** released `step(sample=False)`.
- **Batched gather:** native cache with vectorized chronological KV gathering.
- **Latency:** synchronized host wall time, device-ready input → packed greedy controller; excludes input preparation/transfers and warm-up.
- **Estimated rate:** `batch_size × 1000 / mean_ms`; offline batch throughput, without queueing.

## Matched full-recompute and cached-step results

| Batch | Path | Mean ms | p50 ms | p95 ms | p99 ms | Estimated decisions/s | Peak allocated (MiB) | Persistent KV cache (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Full recompute | 23.84 | 23.53 | 26.06 | 29.56 | 41.95 | 72.63 | 0.00 |
| 1 | Native cache | 25.91 | 25.68 | 27.69 | 30.84 | 38.60 | 55.99 | 1.25 |
| 1 | Batched gather | 25.56 | 25.17 | 27.47 | 29.83 | 39.12 | 55.99 | 1.25 |
| 8 | Full recompute | 27.98 | 25.67 | 37.86 | 39.72 | 285.90 | 212.83 | 0.00 |
| 8 | Native cache | 36.04 | 35.58 | 38.30 | 41.07 | 221.95 | 78.13 | 10.00 |
| 8 | Batched gather | 28.96 | 28.86 | 30.32 | 34.17 | 276.21 | 78.13 | 10.00 |

- B=8 gather vs native: **19.65% lower mean latency**, **24.45% higher estimated throughput**; unchanged peak allocation.
- B=8 gather vs full: **3.51% slower overall**, **8.76% faster at 129–256 frames**.
- B=1 gather vs native: **1.34% lower mean**, with one repeat slower.

## Mean latency and estimated throughput by history length

means in ms/batch and rates in estimated decisions/s.

| Batch | Frames | Full mean | Native mean | Gather mean | Full rate | Native rate | Gather rate |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 1-32 | 23.53 | 25.92 | 25.52 | 42.50 | 38.58 | 39.18 |
| 1 | 33-128 | 23.89 | 25.90 | 25.46 | 41.85 | 38.61 | 39.28 |
| 1 | 129-256 | 23.88 | 25.91 | 25.65 | 41.88 | 38.60 | 38.99 |
| 8 | 1-32 | 23.92 | 35.96 | 28.87 | 334.52 | 222.48 | 277.10 |
| 8 | 33-128 | 24.19 | 36.21 | 28.88 | 330.70 | 220.93 | 277.03 |
| 8 | 129-256 | 31.84 | 35.94 | 29.05 | 251.25 | 222.59 | 275.38 |

![Latency, estimated throughput and memory](../../evidence/c00/results_expanded.png)

## Profiling

24 matched traces: two workloads × two batch sizes × contexts 32/256 × three paths; four decisions per trace. Profiling runs separately from timing.

![Stream synchronizations per decision](../../evidence/c00/profile_sync_counts.png)

## Native sampled-path baseline

B=1, 256 warm-up frames, 768 measured frames × 3 repeats. Includes CPU preparation, transfers, sampling and host output handling.

| Mean ms | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|
| 21.09 | 20.87 | 22.21 | 25.02 |

### Stage timings

| Stage | Mean ms | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|
| Preprocessing | 0.323 | 0.313 | 0.372 | 0.472 |
| Host-to-device | 0.675 | 0.661 | 0.772 | 0.894 |
| Model, sampling and codec | 19.916 | 19.710 | 20.982 | 23.765 |
| Controller packing | 0.140 | 0.132 | 0.162 | 0.219 |
| Device-to-host | 0.028 | 0.027 | 0.036 | 0.046 |
| Host postprocessing | 0.010 | 0.009 | 0.011 | 0.022 |

Model/sampling/codec accounts for **94.43%** of mean wall time; this phase includes internal host/device overhead.

## Output parity and cache checks

Logit tolerance: `atol=5e-4`, `rtol=1e-4`. All tested button/stick labels and packed controllers agree.

| Check | Passed | Max button-logit difference | Max stick-logit difference |
|---|---:|---:|---:|
| Full vs native, B=1 | 2048/2048 | 7.63e-05 | 0.000126 |
| Full vs native, B=8 | 256/256 | 0.000145 | 5.91e-05 |
| Native vs gather, prefixes | 2304/2304 | 0 | 0 |
| Stock forward vs full, spot checks | 45/45 | 3.05e-05 | 1.34e-05 |
| Native vs gather, streaming | 1570/1570 | 0 | 0 |
| Independent reset / continuing lanes | 4/4 | 7.63e-06 | 7.63e-06 |
| Gather storage, empty/partial/full/wrapped lanes | 5/5 layers | — | — |
| Cache fill, eviction and reset metadata | Passed | — | — |

## Measurement scope and assumptions

- Matched paths use the same recorded observations, executed-action history and greedy output rule. Cache resets at each clip; path order rotates across repeats.
- Matched latency ends at a device-ready controller; the native sampled baseline additionally includes input transfers and host output handling. Compare paths within the same experiment.
- Memory is maximum PyTorch allocated memory across repeats, including resident model/inputs. Plot shading is p50–p95.
- Streaming parity preserves native cache behavior through eviction; it does not establish equivalence to rebuilding a truncated rolling window.
- Offline inference only: no queueing, engine communication, live-game outcomes or gameplay-accuracy measurement.

## Evidence files

All paths below are under [`evidence/c00`](../../evidence/c00).

| Files | Contents |
|---|---|
| `manifest.json`, `native_manifest.json` | Model/input revisions, environment and run configuration |
| `matched_timings.csv`, `timing_summary.csv`, `matched_memory.csv` | Raw timings, pooled/per-repeat/context-band summaries and memory |
| `profile_summary.csv`, `profile_operators.csv` | Per-path counts/durations and operator breakdown |
| `native_timings.csv`, `native_stage_summary.csv`, `native_examples.json` | Native timings, stage breakdown and example actions |
| `prefix_parity.csv`, `lifecycle_parity.csv`, `reset_checks.json`, `gather_storage_check.json`, `cache_checks.json`, `synthetic_smoke.json` | Output, storage, ring/reset and shape checks |
| `results_expanded.png`, `results_original.png`, `profile_sync_counts.png` | Workload comparison curves and synchronization plot |
| `expanded_b8_h256_*.json.gz`, `native_profile.json.gz` | Three representative matched traces and native sampled trace;compressed |
