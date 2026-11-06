# C00 Faynt benchmark results

## Summary

Below are inference-path measurements for the released Faynt checkpoint on recorded Melee replay inputs.

On Kaggle's Tesla T4 run, the portable cached-step path used less peak allocated CUDA memory but had higher mean latency than full-history recomputation at batch sizes 1 and 8. At batch 8, the mean latency gap narrowed as history length increased, but cached stepping remained slower in every reported history band.

## Run and workload

| Item | Value |
|---|---|
| Device | Kaggle Tesla T4, `cuda:0` (one GPU used; two visible) |
| Model | `frisson-labs/Faynt-10M-Expert`
| Model revision | `2314a8c675503f8325653b6dc407b8d4ef6d62c4` |
| Checkpoint step | 195248 |
| Precision | FP32 weights, compute, and KV cache |
| Input | Two recorded Slippi clips starting at frames 64 and 640; growing prefixes from 1 to 256 frames |
| Repeats | 3; 1536 timed calls per path for each batch size |
| Batch 8 contents | 8 copies of the same recorded history in each batch |

The replay file was `itemExport.slp`, with SHA-256 `db92955b1155f17420d46c71494709ee8a5e475d6a1eb3d28671cc0a3f2eedfa`. The manifest records the source revision and the remaining environment details.

## Matched full-recompute and cached-step results

| Batch | Path | Mean (ms/batch) | p50 (ms) | p95 (ms) | p99 (ms) | Estimated decisions/s |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Full recompute | 19.04 | 18.85 | 20.26 | 22.11 | 52.52 |
| 1 | Cached step | 20.79 | 20.59 | 22.16 | 23.94 | 48.10 |
| 8 | Full recompute | 28.04 | 26.05 | 37.03 | 38.50 | 285.35 |
| 8 | Cached step | 37.03 | 36.73 | 38.91 | 42.01 | 216.07 |

Cached mean latency was 9.2% higher at batch 1 and 32.1% higher at batch 8, calculated as `100 × (cached mean / full mean − 1)`. 

Estimated throughput is `batch size × 1,000 / mean batch latency in ms`.

### Mean latency and estimated throughput by history length

| Batch | History (frames) | Full mean (ms/batch) | Cached mean (ms/batch) | Cached latency change | Full decisions/s | Cached decisions/s |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 1–32 | 18.95 | 20.80 | +9.8% | 52.76 | 48.07 |
| 1 | 33–128 | 19.02 | 20.76 | +9.2% | 52.59 | 48.16 |
| 1 | 129–256 | 19.08 | 20.80 | +9.0% | 52.41 | 48.07 |
| 8 | 1–32 | 24.53 | 37.07 | +51.1% | 326.19 | 215.83 |
| 8 | 33–128 | 24.93 | 37.01 | +48.4% | 320.88 | 216.17 |
| 8 | 129–256 | 31.24 | 37.03 | +18.5% | 256.07 | 216.05 |

At batch 8, full recomputation's mean rose from 24.53 ms in the 1–32 frame band to 31.24 ms in the 129–256 frame band. Cached-step mean stayed near 37 ms across bands. This shows the cache reducing context-dependent growth in this benchmark, but not enough to beat full recomputation on latency.

## CUDA memory

Peak allocated memory is the maximum recorded across the three repeats. 

| Batch | Path | Peak allocated (MiB) | Persistent KV cache (MiB) |
|---:|---|---:|---:|
| 1 | Full recompute | 68.23 | 0.00 |
| 1 | Cached step | 51.59 | 1.25 |
| 8 | Full recompute | 207.30 | 0.00 |
| 8 | Cached step | 70.38 | 10.00 |

The cached path had lower peak allocated memory at both batch sizes in this run. The memory figures are specific to my T4 run and workload.

## Native sampled-path baseline

This is a separate batch-1 measurement using Faynt's native sampled action path. It includes CPU preparation, transfers, model inference/sampling and output handling. 

| Native path latency | Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| Sampled action call (ms) | 22.37 | 22.11 | 24.15 | 26.19 |

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|
| Preprocessing | 0.354 | 0.344 | 0.410 | 0.520 |
| Host-to-device stage | 0.716 | 0.690 | 0.813 | 0.946 |
| Model, sampling, and codec | 21.107 | 20.853 | 22.780 | 24.824 |
| Controller packing | 0.148 | 0.142 | 0.176 | 0.245 |
| Device-to-host stage | 0.030 | 0.028 | 0.043 | 0.051 |
| Host postprocessing | 0.010 | 0.010 | 0.012 | 0.027 |


## Output parity and cache checks

| Check | Passed | Evidence |
|---|---:|---|
| Batch-1 full-vs-cached recorded prefixes | 512 / 512 | Buttons/stick checks and packed controller checks passed |
| Batch-1 stock forward spot checks | 10 / 10 | Passed within configured tolerance |
| Batch-8 full-vs-cached recorded prefixes | 512 / 512 | Buttons, stick, and packed controller checks passed |
| Cache fill and capacity | Passed | Valid length reached 256 |
| Cache eviction | Passed | Eviction checked at steps 257 and 513 |
| Mixed reset | Passed | Reset lane and continuing lane both matched their reference outputs |

Maximum observed logit differences were `5.34e-5` for buttons and `2.10e-5` for stick at batch 1. 

Maximum observed logit differences were `4.58e-5` for buttons and `2.67e-5` for stick at batch 8.

The manifest's comparison tolerance was `atol=5e-4`, `rtol=1e-4`. 

## Measurement scope and assumptions

- Within each measured clip, the cached path starts with a reset and then processes frames sequentially. Each row times the current-frame step while the cache holds preceding frames. The full path recomputes the current prefix. Both arms are warmed before the measured clips & model loading is outside the timing.
- The comparison uses device-resident inputs and greedy controller outputs. We have not included replay parsing or host-to-device input transfer.
- Batch-8 throughput counts eight outputs per batch call and not a measurement with eight distinct simultaneous game streams.

## Evidence files

- `manifest.json` — run, model, replay, environment, and timing metadata
- `comparison_timings.csv`, `batch8_timings.csv` — raw full-vs-cached call timings
- `timing_summary.csv`, `batch8_summary.csv` — latency percentiles and estimated throughput
- `memory.csv`, `batch8_memory.csv` — CUDA allocated/reserved memory and cache storage
- `native_timings.csv`, `native_stage_summary.csv` — native action-path timings and stage summaries
- `parity.csv`, `batch8_parity.csv`, `cache_checks.json` — output, ring-buffer, and reset checks
- `native_profile.json` — profiler trace for the native sampled path
- `faynt_batch_context_comparison.png` — context-band comparison plot
