# C04 BAR execution study results

## Summary

The explicit decoder-graph candidate reduced trained-H=8 steady mean latency by **17.3%** in the preset run, from **7.98 to 6.60 ms**. It matched `max-autotune`'s steady speed while avoiding its first-use compilation spikes on this workload.

- Cached-history slicing improved the ablation baseline by **6.0%**; packed transfers and tensor decoding alone changed little.
- vLLM PIECEWISE passed correctness checks and reduced vLLM mean latency by **5.9%**, but remained **64.3% slower** than its same-environment native reference.
- Explicit graphs met every paced deadline in the ablation study. `max-autotune` missed **11 H=8 / 12 H=1** deadlines in the preset study.

## Recommended candidate

Use **`cuda_graph_decoder`**, FP32, batch 1. It combines:

- **KV slicing:** CPU timestep indices select contiguous cached history without CUDA boolean indexing.
- **Tensor decoding:** greedy conditional heads and selection stay in tensors, followed by one packed output copy.
- **Bucketed CUDA graphs:** power-of-two unit padding with masks, static decoder buffers and capture/replay per bucket.

**Why:** the preset study confirms **17.3% lower steady latency (7.98 → 6.60 ms)**; the separate ablation shows **21.6%**. Trained H=1/H=8 paced graph checks have **zero deadline misses**, and C02 checks pass. Random H=1/8/32/128 graph reductions are **18.3–19.3%**.

The allocation trade-off is **65.70 versus 10.86 MiB**. `max-autotune` matches steady speed but introduces first-use deadline misses; vLLM PIECEWISE remains slower than native PyTorch.

Encoder/history updates and host order handling remain outside capture. Sampled/forced decoding retains the native decoder. Use native eager as the reference and this graph path as the C06 candidate; [commands and reuse](reproduce.md#recommended-candidate) follow the same checked policy interface.

## Run and workload

| Setting | Value |
|---|---|
| Hardware | Tesla T4, GPU 0 only; one PyTorch CPU thread |
| Native runtime | PyTorch 2.11.0+cu129; CUDA 12.9 |
| vLLM runtime | vLLM 0.34.0; PyTorch 2.14.0+cu130; CUDA 13.0 |
| Driver / notebook | 580.178.04; Python 3.13 |
| Precision / decoding | FP32, TF32 disabled, batch 1, one greedy order per decision |
| Weights | Reconstructed trained temporal H=1/H=8; shared random temporal weights for H=1/8/32/128 |
| Inputs | Two recorded matches: Great Divide and Pinewood Derby; early/middle/late windows from C01 |
| Context / repetitions | 254 preceding observations including 20 warm-ups; 100 measured calls × 3 repeats per recording/phase/path |
| Samples | 1,800 measured calls per path; 600 per game phase |
| Timing boundary | Synchronized host wall time, including host work and requested-command feedback through the native codec → local JSON orders; excludes network/engine execution |
| Paced validation | 2 Hz; 100 ms response deadline, including queue delay |
| Comparisons | Separate ablation and preset/vLLM runs; each uses its own measured reference |

## Eager and shape ablation

Trained H=8, ablation run; 1,800 matched steady calls per path, or 1,797 for compiler/graph paths.

| Path | Mean (ms) | Change from native | Peak allocated (MiB) | C02 |
|---|---:|---:|---:|---|
| Native eager | 10.16 | — | 10.86 | Reference |
| KV slicing | 9.55 | −6.0% | 10.86 | Passed |
| Packed transfers | 10.14 | −0.2% | 10.86 | Passed |
| Tensor decoder | 10.12 | −0.4% | 11.23 | Passed |
| KV slicing + tensor decoder | 9.48 | −6.7% | 11.23 | Passed |
| Fixed decoder padding | 9.73 | −4.3% | 11.30 | Passed |
| Bucketed decoder padding | 9.69 | −4.6% | 11.30 | Passed |
| Compile-only | 8.87 | −12.7% | 11.20 | Passed |
| Explicit decoder graphs | 7.97 | −21.6% | 65.70 | Passed |

Memory uses isolated cases: the eager-memory run for the first six paths, the preset run for the remaining three. The eager-memory run completed **108/108 cases** with **10,800 recorded-order comparisons and zero mismatches**; peaks are maxima across 18 cases per path.

Graphs combine slicing, tensor decoding and bucketed capture. Fixed padding added **116.6%** decoder slots; buckets added **37.0%**, including context fill. Encoder/history updates and host output handling remain uncaptured.

## Compiler presets and memory

Trained H=8, preset run. Steady means exclude three first-use calls; post-warmup totals retain them. Memory is the maximum post-warmup allocated peak across isolated cases, excluding driver/context allocations.

| Path | Steady mean (ms) | Post-warmup mean (ms) | Maximum (ms) | Peak allocated (MiB) |
|---|---:|---:|---:|---:|
| Native eager | 7.977 | 7.977 | 41.19 | 10.86 |
| Padded eager | 7.683 | 7.683 | 37.80 | 11.30 |
| Compile-only | 7.166 | 7.943 | 501.77 | 11.20 |
| `default` | 7.291 | 8.101 | 503.66 | 11.20 |
| `reduce-overhead` | 6.756 | 7.546 | 485.35 | 30.91 |
| `max-autotune` | 6.619 | 14.641 | 6,495.44 | 30.91 |
| `max-autotune-no-cudagraphs` | 7.219 | 11.567 | 3,814.19 | 15.12 |
| Explicit decoder graphs | 6.598 | 6.611 | 37.41 | 65.70 |

![Compiler preset comparison](../../evidence/c04/compiler_presets.png)

- `max-autotune` and explicit graphs differ by only **0.021 ms** in steady mean; their startup behavior separates them.
- Great Divide frame **9660**, measured index **44**, first requires a **128-slot** decoder bucket. Compilation occurs there once per repeat; live serving needs shape prewarm.

### Preparation and session cost

Trained H=8, means over 18 isolated cases. Totals include model loading, recorded context fill, warm-up and the first 10 or all 100 measured decisions. Compiler disk caches were reused.

| Path | Preparation + 10 decisions (s) | Preparation + 100 decisions (s) |
|---|---:|---:|
| Native eager | 2.98 | 3.70 |
| Explicit decoder graphs | **2.64** | **3.24** |
| Compile-only | 7.21 | 7.93 |
| `reduce-overhead` | 7.13 | 7.82 |
| `max-autotune` | 12.48 | 13.88 |
| vLLM eager | 26.31 | 27.62 |
| vLLM PIECEWISE | 37.76 | 39.00 |

These are cumulative processing costs, not paced elapsed durations. At the measured steady savings, excess setup projects to roughly **7600 decisions** for `max-autotune` versus native and **13300** for PIECEWISE versus vLLM eager, assuming no unseen shapes. Graphs already improve both measured prefixes.

### History confirmation

Shared random checkpoint, execution-cost sweep; pooled steady means. `max-autotune` was selected on H=8 before this confirmation.

| H | Native mean (ms) | `max-autotune` mean (ms) |
|---:|---:|---:|
| 1 | 8.009 | 6.628 |
| 8 | 8.090 | 6.728 |
| 32 | 8.128 | 6.697 |
| 128 | 8.255 | 6.671 |

Steady reductions: **16.8–19.2%**.

## Paced validation

Each row: 1,800 calls, including first use. Response includes queue delay.

| Study | Checkpoint | Path | Response p99 (ms) | Misses / 1,800 |
|---|---|---|---:|---:|
| Ablation | H=8 | Native eager | 22.65 | 0 |
| Ablation | H=8 | Explicit graphs | 19.51 | 0 |
| Ablation | H=1 | Native eager | 22.72 | 0 |
| Ablation | H=1 | Explicit graphs | 19.30 | 0 |
| Presets | H=8 | Native eager | 21.25 | 0 |
| Presets | H=8 | `max-autotune` | 30.82 | 11 |
| Presets | H=1 | Native eager | 20.91 | 0 |
| Presets | H=1 | `max-autotune` | 29.82 | 12 |

Three compilation stalls per checkpoint caused direct misses and queue delays. These rare stalls fall beyond p99.

## vLLM comparison

Trained H=8, vLLM's PyTorch 2.14 environment; FLEX_ATTENTION selected. All 1,800 measured calls per path are steady.

| Path | Mean (ms) | p99 (ms) | Peak allocated (MiB) | Mean ready time¹ (s) |
|---|---:|---:|---:|---:|
| Native PyTorch reference | 8.36 | 21.00 | 9.86 | 0.38 |
| vLLM eager | 14.60 | 19.28 | 298.09 | 22.51 |
| vLLM compile-only (`NONE`) | 14.36 | 21.53 | 298.15 | 31.08 |
| vLLM PIECEWISE | 13.74 | 19.17 | 306.37 | 34.22 |

¹Loading plus 1,024-token synthetic prewarm, before recorded context fill. Disk compiler caches are reused; these are not uniformly cold-cache measurements.

![vLLM execution modes](../../evidence/c04/vllm_modes.png)

All unpaced calls stayed below 100 ms. KV reservation: **256 MiB**. Full graphs remain excluded by mask-installation ordering.

## Profiling and correctness

Seven decoder buckets (**2–128 slots**) were observed; measured greedy cases recorded **zero decoder fallbacks**. H=8 compiler timing logs contain **24 recompilation messages per PyTorch compiler mode**, with no graph-break messages.

Matched late-game quiet/burst profiles: four captures and 15 decisions per path, separate from headline timing.

| Operator | Native | Explicit graphs | vLLM eager | vLLM PIECEWISE |
|---|---:|---:|---:|---:|
| `aten::item` | 75 | 0 | 135 | 135 |
| `aten::nonzero` | 117 | 0 | 15 | 15 |
| `cudaStreamSynchronize` | 484 | 247 | 395 | 395 |
| `cudaLaunchKernel` | 4,496 | 3,154 | 3,571 | 3,329 |
| `cudaGraphLaunch` | 0 | 15 | 0 | 45 |

| Check | Result |
|---|---|
| Ablation C02 checks | 19,215 decisions; 184,170 direct head comparisons; 99 service checks passed |
| Preset/vLLM C02 checks | 5,165 decisions; 76,097 direct head comparisons; 121 service checks passed |
| Eager-memory recorded orders | 10,800 comparisons; zero mismatches |
| Preset-run recorded orders | 36,720 comparisons; zero mismatches |
| vLLM output agreement | Greedy and common-RNG sampled orders: 100%; maximum logit difference 4.77e−6 |
| Numerical tolerances | atol=rtol=1e−4; KL≤1e−6; exact masks/unit mapping |

## Evidence files

[evidence/c04](../../evidence/c04)

| Files | Contents |
|---|---|
| `timings.csv.gz`, `presets_summary.csv` | Preset/vLLM raw calls and per-phase/pooled summaries |
| `ablation_timings.csv.gz`, `ablation_summary.csv`, `ablation_changes.csv`, `ablation_shapes.csv` | Eager/shape comparisons and trained paced graph checks |
| `eager_memory.csv`, `eager_timings.csv.gz`, `eager_output_checks.csv`, `eager_runtime.txt` | Isolated eager allocation, raw calls, output comparisons and runtime |
| `history_graph_changes.csv` | Matched graph reductions across trained and random histories |
| `session_totals.csv`, `session_summary.csv`, `amortization.csv`, `compiler_logs.csv` | Preparation/prefix totals and compiler diagnostics from the preset run |
| `runtime.txt` | Measured software and GPU information |
| `memory.csv`, `startup.csv`, `vllm_engine.csv` | Fresh-process allocation, shape setup and engine counters |
| `parity_checks.csv`, `parity_summary.csv`, `output_checks.csv` | C02 completion and recorded-order agreement |
| `profile_counts.csv`, `profile_operators.csv.gz` | Matched operator totals and individual profiles |
| `native_trace.json.gz`, `graph_trace.json.gz` | Matched Great Divide late-game burst traces |
| `compiler_presets.png`, `vllm_modes.png` | Selected latency comparisons |
