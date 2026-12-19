# Run the BAR precision benchmark

Compares FP32, FP16 autocast and INT8 quantization on trained H=1/H=8 policies. Every executable precision runs through native eager and the optimized graph execution path on the same GPU. Measures action changes, latency, memory and paced serving behavior.

## Setup and inputs

Run from the repository root on Linux with Python 3.13 and a CUDA-compatible NVIDIA driver. I used one Tesla T4 (Kaggle), driver 580.178.04.

```sh
python -m venv .venv-c07
source .venv-c07/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu129 -r scripts/c07/requirements-t4.txt
python -m pip install --no-deps torchao==0.18.0
```

Reconstruct the inputs from the pinned source/data revisions and published seed-0 training commands. Private-repository Git access is required; the script leaves the checked-out branch unchanged.

```sh
python scripts/c01/prepare_inputs.py --output-dir tmp/c01-inputs
```

Allow 6 GB of temporary disk space. This creates the directory used below; no pre-existing local archive is required. Reconstruction across environments can produce slightly different weights.

`--inputs` points to `c01-inputs/`, containing:

| Input | Contents |
|---|---|
| `temporal_h1.pt`, `temporal_h8.pt` | Frozen trained seed-0 checkpoints; 394,341 parameters; cap 128 |
| `bar_policy/` | Matching model, observation/action codecs and normalization |
| `event_pairs.json` | 203 original validation orders |
| `trace_data01.json`, `trace_pinewood.json` | Recorded observations, ordered commands and phase windows |
| `training_notes.json` | Reconstruction commands and pinned model revision |

The weights were reconstructed from the [published training commands](https://github.com/Na00s/hpml/blob/1cca97da573ca25f4579d8147f0a4d547f1fbadf/docs/b04/README.md#what-runs) before the execution-optimization study and are reused unchanged.

NOTE: The preparation command reconstructs the checkpoints; the precision study itself performs no training.

## Run

```sh
python scripts/c07/study.py \
  --inputs tmp/c01-inputs \
  --output tmp/c07-results
```

Defaults: GPU0, one CPU thread, H=1/H=8, two recordings, three phases, 20 warm-ups and 100 measured calls ×3 fresh-process repeats. Backend order alternates. The FP32 mask control is separate; all seven precision recipes receive eager and graph attempts without an eager-speed filter.

The measured driver took **2.30 hours**.


## Summaries and evidence

Regenerate CSV summaries, saved-output checks and comparison figures without repeating inference:

```sh
python scripts/c07/summarize.py \
  --inputs tmp/c01-inputs --output tmp/c07-results
```

Raw logits, profiler traces, weights and protocol examples remain in the full run directory/ZIP.

| Output | Contents |
|---|---|
| `quality_latency.png`, `tail_latency.png`, `memory_comparison.png`, `action_agreement.png` | Latency, memory and action-quality figures |
| `latency_summary.csv`, `paired_comparison.csv` | Whole-decision timings and paired eager/graph changes |
| `phase_summary.csv`, `repeat_summary.csv` | Phase and repeat breakdowns |
| `quality_summary.csv`, `graph_quality_summary.csv` | Reference-action agreement and normalized loss |
| `head_nll.csv`, `head_divergence.csv` | Per-head losses, KL and numerical changes |
| `feedback_checks.csv`, `head_checks.csv`, `disagreements.json` | Own-feedback validity/action changes, unit mappings, masks and finite logits |
| `memory_summary.csv`, `memory_peaks.csv`, `startup.csv` | Per-case memory, KV state and bucket setup |
| `profile_counts.csv`, `kernel_paths.csv` | Synchronizations, conversions and matmul type/shape evidence |
| `operating_points.json` | Selected precision and execution configuration |

## Recommended candidate and reuse

The measured recommendation remains **FP32 + `cuda_graph_decoder`**. To rerun one case:

```sh
python scripts/c07/case.py timing \
  --inputs tmp/c01-inputs --output tmp/c07-fp32-graph \
  --history 8 --mode fp32 --backend graph \
  --trace trace_data01.json --phase late --warmup 20 --measured 100
```

Other `--mode` values: `fp16_safe`, `int8_weight`, `int8_weight_history`, `int8_dynamic`, `int8_dynamic_history`, `int8_weight_fp16`; `fp32_safe` is the mask control. `--backend eager` runs native inference. INT8 transforms are applied to the frozen checkpoint at load time; no separate quantized checkpoint is required.

## Code layout

- `study.py`: experiment order, paired matrix, selection and serving measurements.
- `case.py`: one quality, timing or profiler case.
- `load.py`: paced serial requests with separate game histories.
- `summarize.py`: regenerate CSV summaries and plots from a saved run.
- `helpers/precision.py`: FP32/FP16 and weight-only/dynamic INT8 loading.
- `helpers/heads.py`, `helpers/quality.py`: head metrics and action evaluation.
- `helpers/feedback.py`: saved feedback and mapping summaries.
- `helpers/metrics.py`, `helpers/plots.py`: aggregate measurements and figures.
