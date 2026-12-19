# C01 BAR inference benchmark results

## Summary

FP32 snapshot and temporal policies ran on recorded BAR inputs from two matches. All **25,200 steady decisions** met the provisional **100 ms** deadline (the maximum response was **49.28 ms**).

- CPU had lower batch-one latency than T4 in every configuration.
- Cached temporal latency changed little across H=1/8/32/128.
- Six/eight-command feedback bursts produced the largest response tails.

## Run and workload

| Setting | Value |
|---|---|
| Hardware | Tesla T4 (`cuda:0`); Intel Xeon @2.00 GHz, one CPU thread |
| Environment | Python 3.13.16; PyTorch 2.11.0+cu130; CUDA 13.0; driver 580.178.04 |
| Precision / backend | FP32 eager, TF32 disabled; batch 1; greedy decoding |
| Models | Temporal: 394,341 parameters; snapshot: 236,453; unit cap 128 |
| Weights | Identical random weights across temporal H=1/8/32/128; reconstructed seed-0 trained temporal H=1/H=8 and snapshot H=1 |
| Cadence / deadline | 2 Hz observations and decisions; 100 ms target; zero initial synthetic observation age |
| Warm-up / repeats | 254 earlier observations for context fill, including 20 paced warm-ups; 100 steady calls × 3 repeats per recording/phase/configuration/device |
| Samples per table cell | 600 calls on 200 unique recorded observations; equal contributions from both recordings |
| Timing boundary | Scheduled release → local JSON receiver, including queue wait |

| Recording / phase | Game-time window | Mean / max units |
|---|---|---:|
| Great Divide / Early | 135–184.5 s | 22.98 / 29 |
| Great Divide / Middle | 300–349.5 s | 65.39 / 76 |
| Great Divide / Late | 600–649.5 s | 90.41 / 95 |
| Pinewood Derby / Early | 209–258.5 s | 26.98 / 30 |
| Pinewood Derby / Middle | 785–834.5 s | 78.09 / 81 |
| Pinewood Derby / Late | 1396–1445.5 s | 117.24 / 121 |

## Response latency

Each cell is **mean / p99, ms**. Percentiles pool raw steady calls across recordings/repeats.

### Random weights temporal — T4

| Phase | H=1 | H=8 | H=32 | H=128 |
|---|---:|---:|---:|---:|
| Early | 8.36 / 12.95 | 8.32 / 13.06 | 8.33 / 13.78 | 8.22 / 13.07 |
| Middle | 9.57 / 33.42 | 9.51 / 33.55 | 9.63 / 33.35 | 9.44 / 33.80 |
| Late | 9.79 / 15.85 | 9.82 / 20.13 | 9.84 / 17.96 | 9.73 / 15.57 |

### Random weights temporal — CPU

| Phase | H=1 | H=8 | H=32 | H=128 |
|---|---:|---:|---:|---:|
| Early | 4.87 / 7.41 | 5.00 / 8.85 | 5.03 / 9.15 | 5.12 / 8.07 |
| Middle | 6.06 / 17.17 | 6.11 / 16.82 | 6.12 / 18.22 | 6.31 / 17.99 |
| Late | 6.57 / 13.46 | 6.56 / 10.52 | 6.59 / 9.05 | 6.70 / 10.24 |

### Trained weights temporal — T4

| Phase | H=1 | H=8 |
|---|---:|---:|
| Early | 8.19 / 12.64 | 8.26 / 13.01 |
| Middle | 9.43 / 33.29 | 9.44 / 33.11 |
| Late | 9.65 / 16.03 | 9.69 / 14.87 |

### Trained weights temporal — CPU

| Phase | H=1 | H=8 |
|---|---:|---:|
| Early | 4.84 / 7.49 | 5.19 / 9.00 |
| Middle | 5.87 / 16.42 | 5.97 / 16.69 |
| Late | 6.67 / 10.39 | 6.30 / 10.12 |

### Trained weights snapshot

| Phase | CPU mean / p99 | T4 mean / p99 |
|---|---:|---:|
| Early | 3.25 / 4.31 | 4.42 / 5.30 |
| Middle | 4.41 / 7.04 | 5.27 / 9.16 |
| Late | 5.29 / 7.21 | 5.76 / 7.56 |

- Deadline misses: **0/25,200**
- maximum backlog **0** & maximum queue delay including warm-up **1.20 ms**.
- Paced completion: approximately **2.02 decisions/s**, limited by the offered 2 Hz schedule and finite measurement window.
- Trained H=8 GPU means were **54–59% higher** than CPU. Random H=1→128 CPU means increased **2–5%**; GPU means stayed roughly flat.

## Service stages and profiling

![Trained H=8 mean service stages](../../evidence/c01/trained_h8_stages.png)

- T4 temporal OBS update: approximately **3.4 ms**; CPU: **1.5–1.7 ms**.
- Late-game trained-H=8 CPU preprocessing: **2.10 ms**, about **34%** of service time.
- Slowest main call: Pinewood middle, trained H=1 GPU, **49.28 ms** response; **40.67 ms** in feedback updating eight commands.
- Trained-H=8 GPU mean response with 0/1/6/8 committed feedback commands: **8.52 / 12.82 / 33.32 / 41.16 ms**.

Separate profiles: **42 captures**, one decision per configuration/device/phase on Great Divide. Trained-H=8 middle GPU capture: **272 kernels**, **1.257 ms** summed kernel duration, **30 stream synchronizations**, **5 device synchronizations**. Counts include measurement instrumentation; profiles are separate from latency samples.

## Ordered-batch service cost

![Trained H=8 controlled order batches](../../evidence/c01/order_batch_sensitivity.png)

Fixed batches of 1/4/8 generated orders; trained H=8, both recordings/phases/devices, **48 calls per plotted cell**, unpaced. Proposals are fed back between orders within a batch. Eight-order mean service: **23.32–25.66 ms CPU**, **46.97–49.01 ms T4**; largest eight-order GPU p99 **61.93 ms**.

## CUDA memory

Random temporal sweep; maxima across phases/recordings/repeats. Allocation is measured during steady calls. KV sizes below also use steady rows.

| H | Peak allocated (MiB) | Persistent KV (KiB) |
|---:|---:|---:|
| 1 | 10.87 | 0.5 |
| 8 | 10.88 | 11 |
| 32 | 10.89 | 27 |
| 128 | 10.95 | 91 |

`memory_summary.csv` retains the notebook’s warm-up-plus-steady KV maximum; H=128 reaches 110 KiB on that basis. Host RSS samples the whole notebook process.

## Output checks and measurement scope

| Check | Result |
|---|---|
| Native/cache checks | 408 saved comparison rows passed; reset assertions passed |
| Stream vs masked full pass | Maximum hidden difference **4.77e-7** |
| Trained event-replay heads | 5,684 comparisons passed; maximum logit difference **5.25e-6**; atol=rtol=1e-4 |
| Saved outputs across devices/repeats | Identical for corresponding inputs/configurations |

- Native eager KV streaming; OBS and preceding CMD tokens follow the B04 cache semantics. Two-layer context is filled before measured calls.
- Training was event-anchored; main timing uses fixed 2 Hz observations. Requested feedback is encoded on the preceding available snapshot.
- Of **159** unique-window feedback requests, **87** were committed and **72** skipped by codec/mapping rules. Detailed reasons, including prefill, are in `memory.csv`.
- Trained temporal predictions were one-recipient `MOVE`; snapshot predictions were `BUILD_UNITDEF_506`, reaching 106 recipients on Pinewood.
- Both recordings are training matches with legacy observations. Pinewood uses the existing checkpoint vocabulary/grid. Stage fences add instrumentation overhead; capture, network and engine costs sit outside the recording boundary.

## Evidence files

[evidence/c01](../../evidence/c01) contains my Kaggle run’s supporting CSVs and selected figures.

| Files | Contents |
|---|---|
| `timings.csv.gz`, `summary.csv`, `stage_summary.csv` | Raw calls, repeat/recording percentiles and stage summaries |
| `workload.csv`, `model_sizes.csv`, `action_coverage.csv` | Inputs, model dimensions and output/feedback counts |
| `memory.csv`, `memory_summary.csv` | Per-repeat memory and aggregates |
| `native_checks.csv`, `event_replay_checks.csv` | Output/cache agreement and conditioned-head errors |
| `order_batch_timings.csv`, `order_batch_summary.csv` | Controlled multi-order service measurements |
| `profile_summary.csv`, `profile_operators.csv.gz` | Kernel summaries and operator tables |
| `trained_h8_stages.png`, `order_batch_sensitivity.png` | Selected stage and order-count figures |
