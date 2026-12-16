# C07 BAR precision and quantization results

## Summary

**Keep FP32 with `cuda_graph_decoder` for trained H=1/H=8:** KV slicing, tensor decoding and bucketed decoder CUDA graphs. It was the fastest checked configuration. At H=8, mean decision latency fell from **7.92 to 6.48 ms** with the optimized graph path (**18.3%**), with p99 **16.86 ms**.

INT8 weight-only reduced serialized state by **58.5%**, but its graph path was **24.1% slower** than FP32 + graphs. None of the tested lower-precision configurations improved latency.

## Purpose

Determine whether lower precision reduces BAR decision latency or memory while preserving conditional actions, and whether the benefit survives the graph execution optimizations.

## Run and workload

| Setting | Value |
|---|---|
| Hardware | Tesla T4, GPU 0 only; one PyTorch CPU thread; Linux x86_64 |
| Runtime | Python 3.13.16; PyTorch 2.11.0+cu129; TorchAO 0.18.0; driver 580.178.04 |
| Checkpoints | Frozen input bundle: reconstructed seed-0 trained history policies, H=1/H=8; 394,341 parameters; unit cap 128 |
| Precisions | FP32; FP16 autocast; INT8 weight-only; dynamic INT8 weights/activations; history-only variants; INT8 weights + FP16 autocast |
| Controls | TF32 and reduced-precision FP16 reductions disabled; separate FP32 safe-mask control |
| Inputs | Great Divide and Pinewood Derby recorded observations and ordered commands; early/middle/late windows; 17–121 retained units |
| Validation | 203 original checkpoint-selection validation orders per H; player/minute episodes and recorded-command feedback |
| Timing | Batch 1, greedy decoding; 254 preceding observations including 20 warm-ups; 100 measured calls × 3 fresh-process repeats per recording/phase/backend/precision |
| Comparison | Eager and optimized graph paths run on the same machine; backend order alternates. Each complete table cell pools 1,800 calls; first-use shape setup remains included |
| Timing boundary | Synchronized host wall time: recorded-command feedback, preprocessing, transfers, model, decoding and local JSON serialization |
| Paced load | 2 Hz/game; 100 ms response budget; 1/8 distinct mixed-H histories, synchronized/staggered arrivals |
| Completed work | 568 stages: 566 passed; 2 dynamic-INT8 capture failures. 47,400 measured single-game calls plus 2,160 load calls; driver runtime 2.30 hours |

## Experiments

| Comparison | Purpose | Finding |
|---|---|---|
| FP32 → safe-mask FP32 → FP16 | Separate the mask overflow correction from precision | FP32 control had zero logit/action differences; FP16 ran but was slower |
| INT8 weights → dynamic INT8 | Isolate activation quantization | Dynamic quantization introduced large host/transfer overhead |
| All 40 Linear layers → 14 history-block layers | Preserve the encoder and action heads | History-only variants preserved more action agreement |
| Every executable precision, eager → graphs | Measure composition rather than screen on eager speed | The graph path helped every captured configuration; FP32 remained fastest |

History-only quantization covers 90,624 weights; all-layer quantization covers329,344. Embeddings, normalization and biases retain their original precision. The methods are PTQ and need no calibration dataset. FP16 uses a finite dtype-safe mask sentinel; model weights remain FP32. The INT8+autocast arm records the actual resulting dtypes rather than assuming uniformly FP16 activations. KV state uses the native cache.

## Latency

Mean whole-decision latency, ms. **Optimized graph path** means contiguous KV slicing, tensor greedy decoding and bucketed decoder CUDA graphs.

| Precision | H=1 eager | H=1 +graphs | H=8 eager | H=8 +graphs |
| --- | --- | --- | --- | --- |
| FP32 | 7.78 | 6.42 | 7.92 | 6.48 |
| FP16 autocast | 9.03 | 7.31 | 9.13 | 7.41 |
| INT8 weights | 10.08 | 8.06 | 10.20 | 8.04 |
| INT8 weights, history only | 8.70 | 7.36 | 8.71 | 7.39 |
| Dynamic INT8 | 80.97 | Unsupported | 81.80 | Unsupported |
| Dynamic INT8, history only | 38.52 | 37.15 | 38.72 | 37.49 |
| INT8 weights + FP16 autocast | 11.84 | 9.25 | 12.06 | 9.34 |

- At H=1, FP32 + graphs reduced mean latency by **17.5%**; at H=8, **18.3%**. All three repeat means favored it; H=8 graph means ranged **6.41–6.55 ms**.
- INT8 weights + graphs improved **21.2%** over its own eager path, yet remained **24.1% slower** than FP32 + graphs. The optimized FP32 reference changes the operating-point decision.
- Eager dynamic INT8 exceeded 100 ms on **171/1,800 H=8 calls**; history-only dynamic INT8 + graphs exceeded it on **21/1,800**. These are unpaced service-budget exceedances; paced response deadlines are reported below.

![Quality versus latency](../../evidence/c07/quality_latency.png)

### Tail latency

p99 whole-decision latency, ms; 1,800 measured calls per supported cell.

| Precision | H=1 eager | H=1 graphs | H=8 eager | H=8 graphs |
|---|---:|---:|---:|---:|
| FP32 | 19.15 | 16.32 | 19.23 | 16.86 |
| FP16 autocast | 22.00 | 18.78 | 22.44 | 19.49 |
| INT8 weights | 24.14 | 20.89 | 24.13 | 21.36 |
| INT8 weights, history only | 22.21 | 19.67 | 22.67 | 20.13 |
| Dynamic INT8 | 178.73 | — | 180.54 | — |
| Dynamic INT8, history only | 123.94 | 122.33 | 123.75 | 123.62 |
| INT8 weights + FP16 autocast | 27.64 | 24.73 | 27.77 | 24.13 |

![Tail latency by precision and backend](../../evidence/c07/tail_latency.png)

Optimized FP32 reduced H=8 p99 by **12.3%**. Lower-precision graph paths had higher p99; dynamic INT8 exceeded the 100 ms service budget at the tail.

## Memory

H=8. Allocation is the maximum across18 isolated cases per path; serialized state uses the same `state_dict` format for every precision.

![Model storage and peak CUDA allocation](../../evidence/c07/memory_comparison.png)

[Exact memory values](../../evidence/c07/memory_peaks.csv); [serialized state sizes](../../evidence/c07/quality_summary.csv). Missing graph bars denote unsupported capture.

Weight-only INT8 saved **15.1%** of eager peak allocation and **11.9%** with graphs. FP16's cached values used FP16 while keys stayed FP32; its end-of-case KV maximum fell from **5.50 to 4.13 KiB**. This did not reduce overall eager peak allocation. INT8+autocast retained FP32 K/V in this implementation. Per-case KV/reserved/startup values are in the evidence CSVs.

## Action quality and disagreements

Agreement is with the FP32 policy. Validation uses recorded-command histories; own-feedback checks cover 240 greedy and 240 common-RNG sampled decisions per checkpoint across six C02 scenarios, including reset and eviction. Serving timings use greedy decoding.

![Complete-action agreement across precision and feedback modes](../../evidence/c07/action_agreement.png)

Eager-path agreement; recorded-feedback validation and own-feedback checks use different suites. [Exact agreement and NLL values](../../evidence/c07/quality_summary.csv).

Validation type accuracy stayed **79.31% at H=1 / 79.80% at H=8** for every precision. Small teacher-conditioned NLL changes did not guarantee unchanged own-feedback actions: H=8 weight-only INT8 matched **99.51%** of validation actions but **87.08%** of sampled-feedback actions. Protecting the encoder and decoder raised that sampled agreement to **99.58%** with history-only INT8 weights.

All validation disagreements changed the recipient unit. Command type, position and option bits stayed unchanged:

| H / frame | FP32 recipient | INT8 recipient | Shared prediction |
|---|---:|---:|---|
| H=1 / 14137 |22543 |6590 | MOVE to (1600, 1856), options 16 |
| H=8 / 13476 |17945 |6590 | MOVE to (1600, 1856), options 16 |

The units involved were alive and owned in the recorded observation. This changes which unit moves. Own-feedback sampling also exposed different failure modes in dynamic INT8:

| H=8 sampled case / frame | FP32 → dynamic INT8 | Interpretation |
|---|---|---|
| Several orders / 9330 | REPAIR target 6459 → 6455; same three recipients | Different repair target; both were present and alive |
| Reset sequence / 18045 | MOVE options 20 → 4; same recipients and positions | Right-click bit 16 removed; queue bit 32 unchanged |

[Saved examples](../../evidence/c07/disagreements.json) retain both complete predictions. The option-only change is distinct from a target substitution; neither is assigned a gameplay outcome here.

No locally rejected orders were found. Completed sampled-feedback runs exercised **27–28 unit-target orders per checkpoint/method**, with zero missing/dead targets in the recorded observations. Greedy validation produced no unit-target commands; the target head below is evaluated on its five applicable recorded labels.

### Per-head loss and divergence

H=8 eager, with the same recorded conditioning choices. NLL uses the original training reductions: recipient BCE averaged over owned units, location CE averaged over used slots, and option BCE summed over bits. Total NLL averages each order's applicable losses; the displayed head means use different order counts and are not directly additive. KL is calculated per head.

| Head | Orders | FP32 NLL | INT8 weights ΔNLL | INT8 weights KL | Dynamic INT8 KL |
| --- | --- | --- | --- | --- | --- |
| type | 203 | 1.56652 | -0.00004 | 1.20e-06 | 8.68e-06 |
| recipients | 203 | 0.22855 | +0.00014 | 4.83e-05 | 4.52e-04 |
| target | 5 | 3.03383 | -0.00586 | 2.81e-05 | 1.77e-04 |
| location | 184 | 6.81225 | -0.00142 | 1.04e-05 | 3.98e-05 |
| facing | 122 | 0.05905 | -0.00010 | 3.81e-07 | 2.17e-06 |
| radius | 5 | 0.09766 | +0.00029 | 9.09e-07 | 9.38e-06 |
| options | 203 | 1.00939 | +0.00057 | 2.56e-06 | 1.54e-05 |

## Profiling

Matched H=8 profiles cover the same four late-game decisions, frames 18000–18045. Profiles are separate from headline timings.

| Path | `aten::item` | Stream synchronizations | Graph launches | Copy/cast operations |
|---|---:|---:|---:|---:|
| FP32 eager |20 |137 |0 |134 |
| FP16 eager |20 |137 |0 |518 |
| INT8 weights eager |20 |137 |0 |291 |
| Dynamic INT8 eager |12,277 |12,960 |0 |1,386 |
| FP32 + graphs |0 |71 |4 |110 |
| Dynamic INT8 history+graphs |5,560 |5,791 |4 |590 |

- FP16 and weight-only INT8 added conversions and launches; the lower precision did not offset that overhead for this policy.
- Dynamic INT8 emitted integer operations but also CPU INT32 matmuls. TorchAO's dimension guard sends the 172-wide history MLP projections through a CPU fallback; saved trace shapes confirm 30 such calls in this profile.
- Both all-layer dynamic-INT8 graph attempts failed in `safe_int_mm`: tensor formatting reached `.item()` during capture. History-only dynamic INT8 captured the FP32 decoder successfully, but its uncaptured history remained expensive.

The pinned [TorchAO implementation](https://github.com/pytorch/ao/blob/v0.18.0/torchao/kernel/intmm.py#L37-L100), [operator counts](../../evidence/c07/profile_counts.csv), [shape/type evidence](../../evidence/c07/kernel_paths.csv) and [capture traceback](../../evidence/c07/capture_failure.txt) support this diagnosis.

## Serving and correctness checks

In the Great Divide late window, selected FP32 + graphs produced **zero misses in 600 decisions** across H=1/H=8. Queue-inclusive p99 was **11.58 ms /11.47 ms**, respectively.

| Load | Calls | Service mean (ms) | Response p99 (ms) | Misses >100 ms | Peak allocated (MiB) |
|---|---:|---:|---:|---:|---:|
| 1 game(s), synchronized | 120 | 5.61 | 9.37 | 0 | 65.68 |
| 1 game(s), staggered | 120 | 5.70 | 9.87 | 0 | 65.68 |
| 8 game(s), synchronized | 960 | 6.16 | 64.10 | 0 | 123.80 |
| 8 game(s), staggered | 960 | 6.24 | 14.13 | 0 | 123.80 |

The one-game rows use H=1/Great Divide early. The eight-game cohort has four H=1/Great Divide streams and four H=8/Pinewood streams, covering all three phases. Weights are shared; histories are separate. It is serial service, not batched execution. No lower-precision candidate passed the latency criterion for load expansion.

| Check | Result |
|---|---|
| Paired eager/graph decoded outputs |25,920 comparisons including warm-up;0 differences |
| Saved head/mapping checks |5,684 records;0 mask/unit-ID failures;0 nonfinite unmasked heads |
| FP32 mask-fix control |203 orders per checkpoint; maximum logit difference 0 |
| Interleaved versus isolated games |0 differences across 2,160 decisions |
| Endpoint reset/retry checks |H1/H8 passed; original results retained in the full archive |

## Recommended operating point

Use **FP32 + `cuda_graph_decoder`**, trained H=8 as the primary configuration; H=1 uses the same execution choice. It combines **KV slicing + tensor decoding + bucketed decoder graphs**.

It had the lowest paired mean latency, retained FP32 actions, met every measured paced deadline, and used at most **123.80 MiB** in the 8-game workload. Lower precision offered storage savings but no serving speed gain; the fastest lower-precision graph arm was still **14.2% slower** at H=8.

[Reproduction and reuse commands](reproduce.md#run)

## Evidence files

- [Raw timings](../../evidence/c07/timings.csv.gz), [paired comparisons](../../evidence/c07/paired_comparison.csv), [phase](../../evidence/c07/phase_summary.csv) and [repeat summaries](../../evidence/c07/repeat_summary.csv).
- [Memory](../../evidence/c07/memory_summary.csv), [peak allocations](../../evidence/c07/memory_peaks.csv), [startup](../../evidence/c07/startup.csv) and [quantized layers](../../evidence/c07/quantization_coverage.csv).
- [Validation predictions](../../evidence/c07/validation_orders.csv.gz), [per-head NLL](../../evidence/c07/head_nll.csv), [KL/logit changes](../../evidence/c07/head_divergence.csv), [quality slices](../../evidence/c07/quality_slices.csv), [feedback checks](../../evidence/c07/feedback_checks.csv) and [saved-head checks](../../evidence/c07/head_checks.csv).
- [Load measurements](../../evidence/c07/load_timings.csv.gz), [stages](../../evidence/c07/stages.csv), [runtime/packages](../../evidence/c07/runtime.txt) and [operating point](../../evidence/c07/operating_points.json). Full logits, traces, checkpoints and protocol examples stay in the archived run.

## References

- [C07 experiment requirements](https://github.com/Na00s/hpml/issues/37) and [C04 execution study](../c04/results.md).
- [History-policy training recipe](https://github.com/Na00s/hpml/blob/1cca97da573ca25f4579d8147f0a4d547f1fbadf/docs/b04/README.md#what-runs).
- [Faynt Appendix H](https://arxiv.org/pdf/2610.02144) and [TorchAO0.18 quantization implementation](https://github.com/pytorch/ao/tree/v0.18.0/torchao/quantization).
