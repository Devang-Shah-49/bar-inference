# C01 trained BAR H=1 benchmark results

## Summary

A trained single-observation BAR policy ran at 2 decisions/s on CPU and 1 T4 GPU. All **3,600 steady decisions** finished within the **100 ms** target. CPU mean latency was lower in every recorded phase. Maximum measured latency was **11.42 ms**.

Separate H=1/8/32/128 experiments measured CPU history preparation. They do **not** measure temporal-model inference or a KV-cache optimization. [Reproduction commands](reproduce.md).

## Run and workload

| Setting | Value |
|---|---|
| Hardware / order | One Tesla T4 (`cuda:0`) first, then Intel Xeon @2.00 GHz, one CPU thread; second visible GPU unused |
| Environment | Python 3.13.16; PyTorch 2.11.0+cu130; CUDA 13.0; driver 580.178.04 |
| Reference | Encoder 32,720 + conditional decoder 203,733 = 236,453 parameters; 36 action types, 864 location classes |
| Weights | Reconstructed from the [published training commands](https://github.com/Na00s/hpml/blob/team-b/b03-baseline/docs/b03/README.md#what-runs), seed 0, selected step 24 |
| Replay / perspective | `d2b6b16a453a0b1db4c263d5aa0bc683`, Great Divide V1, controlled team 0 |
| Precision / backend / output | FP32 eager, greedy decoding, batch 1, model history 1; one order per decision |
| Cadence / target | Fixed 2 Hz; provisional 100 ms response deadline; configured initial observation age 0 ms |
| Warm-up / repeats | 20 paced warm-up + 200 steady decisions per phase/device/repeat; 3 repeats |
| Samples | 600 distinct measured observations, reused across repeats/devices; 600 steady calls per table row |
| Unit cap | At most 128 model tokens; 10 late-game observations exceed the cap |

| Phase | Game-time window | Frames, step 15 | Mean observed units |
|---|---|---|---:|
| Early | 70.0–169.5 s | 2100–5085 | 15.50 |
| Middle | 300.0–399.5 s | 9000–11985 | 69.10 |
| Late | 600.0–699.5 s | 18000–20985 | 97.64 |

The fixture contains 981 states including earlier history/warm-up observations. 

## H=1 response latency

Milliseconds from **scheduled decision release to local recording receiver**, including queue delay, preparation, transfer, encoder/decoder, conversion and serialization. Warm-up is excluded. Percentiles pool all three repeats.

| Device | Phase | Mean | p50 | p95 | p99 | Mean service, queue excluded |
|---|---|---|---|---|---|---:|
| CPU | Early | 3.13 | 3.11 | 3.63 | 3.98 | 2.94 |
| CPU | Middle | 4.13 | 4.07 | 4.63 | 6.12 | 3.94 |
| CPU | Late | 4.58 | 4.52 | 5.22 | 5.57 | 4.39 |
| T4 | Early | 4.41 | 4.36 | 4.99 | 5.34 | 4.24 |
| T4 | Middle | 5.39 | 5.34 | 6.02 | 6.35 | 5.20 |
| T4 | Late | 5.99 | 5.85 | 6.98 | 10.03 | 5.79 |

- Deadline misses: **0/3,600**. Maximum queue delay: **0.412 ms**. Maximum backlog: **0**.
- GPU late-game p99 includes repeat-2 spikes; no samples were removed. Their cause was not measured.
- Recorded completion rate is about **2.01 decisions/s**, reflecting 200 scheduled requests over roughly 199 intervals. This is a paced test, not maximum serving capacity.

![H=1 service stages, response curves and backlog](../../evidence/c01/timing_curves.png)

## Mean service stages

Same H=1 workload and repetitions as above; milliseconds, excluding queue delay. CUDA fences separate stages. CPU's transfer stage is a same-device `.to(cpu)` operation.

| Device / phase | History lookup | Preprocess | Transfer | Encoder | Decoder | Order conversion | Recording |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU / Early | 0.012 | 0.673 | 0.023 | 0.881 | 1.289 | 0.025 | 0.039 |
| CPU / Middle | 0.011 | 1.564 | 0.021 | 0.925 | 1.353 | 0.024 | 0.038 |
| CPU / Late | 0.011 | 2.018 | 0.021 | 0.922 | 1.355 | 0.024 | 0.037 |
| T4 / Early | 0.011 | 0.670 | 0.254 | 1.265 | 1.993 | 0.020 | 0.031 |
| T4 / Middle | 0.011 | 1.566 | 0.258 | 1.291 | 2.021 | 0.020 | 0.032 |
| T4 / Late | 0.013 | 2.077 | 0.267 | 1.325 | 2.058 | 0.020 | 0.033 |

CPU preprocessing rose from **0.673 to 2.018 ms** across these windows; encoder/decoder means changed less. This is an observed stage breakdown, not a measured optimization speedup.

## CUDA memory

Peak PyTorch allocated/reserved memory during steady decisions, maximum across the three H=1 repeats. Includes resident allocations; not total GPU process memory.

| Phase | Peak allocated (MiB) | Peak reserved (MiB) |
|---|---:|---:|
| Early | 10.09 | 24.00 |
| Middle | 10.19 | 24.00 |
| Late | 10.28 | 24.00 |

Host RSS in `memory.csv` samples the whole process every 10 ms. Its cumulative process high-water mark is a separate measure; neither is model-only memory.

## CPU history preparation

Intel Xeon @2.00 GHz, one thread; FP32 CPU feature extraction/collation. One untimed preparation per phase/H, then **8 endpoints × 3 repeats = 24 samples per cell**. Timing includes history lookup, preceding-request selection, feature extraction and padding. No neural model or GPU inference runs here.

| Phase | H=1 mean ms | H=8 mean ms | H=32 mean ms | H=128 mean ms |
|---|---:|---:|---:|---:|
| Early | 0.62 | 3.00 | 11.10 | 37.66 |
| Middle | 1.36 | 9.92 | 38.16 | 144.96 |
| Late | 1.85 | 13.99 | 53.86 | 204.07 |

H=128 spans **63.5 s** from oldest to newest observation at 2 Hz. Full rebuilding exceeded 100 ms on average in middle/late windows. This does not establish the latency of a future temporal policy or incremental feature cache.

![CPU preparation versus history length](../../evidence/c01/history_preparation.png)

## Profiling

Profiles run after timing: **one H=1 decision per phase/device**, following three warm-up calls. Three CPU and three GPU captures. Kernel counts/durations are from `profile_summary.csv`; operator counts are from the operator CSVs.

| T4 phase | Kernels | Summed kernel durations (ms) | `aten::item` | `cudaStreamSynchronize` |
|---|---:|---:|---:|---:|
| Early | 101 | 0.556 | 6 | 22 |
| Middle | 101 | 0.547 | 6 | 22 |
| Late | 101 | 0.556 | 6 | 22 |

Stage fences are measurement instrumentation. Kernel sums and CUDA event spans are different quantities; these profiles do not isolate synchronization's contribution to the CPU/GPU gap.

## Output checks and measurement scope

| Check | Result |
|---|---|
| Native `predict_orders` vs instrumented decision | 18/18 spot checks passed |
| Separate unpaced check | 10 paired endpoints per phase/device, 60 pairs; native/instrumented equality asserted by the notebook |

- All measured predictions select **`BUILD_UNITDEF_506` and one recipient**. This does not exercise the full action vocabulary, multi-recipient workload or gameplay quality.
- No new held-out accuracy evaluation was performed. Timing states may overlap training. Legacy observations are not certified player-safe.
- Observation age equals scheduled response latency here because initial age is configured as zero. Live capture age, transport and engine execution are outside the receiver boundary.
- The unpaced check changes inference context and instrumentation together (`no_grad` vs `inference_mode`, stage fences). It is not an isolated fence-cost estimate or optimization result.
- H=1 is stateless across decisions. No BAR temporal cache, cache-reset/eviction implementation, quantization or concurrent-serving result is claimed.

## Evidence files

[evidence/c01](../../evidence/c01) contains the original notebook's result CSVs and plots:

| Files | Contents |
|---|---|
| `timings.csv`, `summary.csv`, `stage_summary.csv` | Raw timings and latency/stage summaries |
| `workload.csv`, `history_preparation.csv` | Observation sizes and history-preparation timings |
| `memory.csv`, `native_unpaced.csv` | Memory and separate native/instrumented measurements |
| `profile_summary.csv`, `operators_*.csv` | Kernel summaries and profiler operator tables |
| `timing_curves.png`, `warmup_queue.png`, `history_preparation.png` | Notebook plots |
