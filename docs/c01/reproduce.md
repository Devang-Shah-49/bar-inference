# Run the BAR inference benchmark

Benchmarks BAR policy inference on CPU and GPU across early, middle and late game states. Compares snapshot and temporal models at different history lengths, measuring latency, memory use and stage bottlenecks against a 100 ms decision budget.

## Setup and inputs

Run from the repository root with Python 3.12+ and CUDA-enabled PyTorch for GPU measurements:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0
python -m pip install -r scripts/c01/requirements-bar.txt
```

Prepare the inputs from pinned repository revisions. Git access to this private repository's `origin` is required for revisions not already fetched. The script leaves your checked-out branch unchanged, selects the recorded windows, and reconstructs seed-0 checkpoints on CPU.

```sh
python scripts/c01/prepare_inputs.py --output-dir tmp/c01-inputs
```

Use a new output directory. Allow 6 GB of temporary disk space. Reconstruction uses the published training scripts and existing data-restoration utility; the first Git fetch may download substantially more data than the selected fixtures. Add `--zip` to the preparation command to also create `tmp/c01-inputs.zip` for future of compressed storing.

Generated files:

| Input | Contents |
|---|---|
| `bar_policy/` | Pinned B04 reference implementation |
| `random_temporal.pt` | Shared random weights for H=1/8/32/128 |
| `temporal_h1.pt`, `temporal_h8.pt` | Reconstructed trained temporal weights |
| `snapshot_h1.pt` | Reconstructed trained snapshot weights |
| `trace_data01.json`, `trace_pinewood.json` | Recorded observations, ordered requests and phase windows |
| `event_pairs.json` | Native event-replay check inputs |
| `training_snapshot.json`, `training_h1.json`, `training_h8.json`, `training_notes.json` | Reconstruction records |

`--inputs` points to the directory containing these files, not its parent.

reconstructed checkpoint values can vary slightly across platforms.

## Run

Small CPU run, including all models, phases, output comparisons and plots:

```sh
python scripts/c01/bench_bar.py \
  --inputs tmp/c01-inputs --devices cpu \
  --warmup 2 --measured 3 --repeats 1 --profile \
  --output-dir tmp/c01-cpu
```

Full workload, GPU first and CPU second:

```sh
python scripts/c01/bench_bar.py \
  --inputs tmp/c01-inputs --devices cuda:0 cpu \
  --warmup 20 --measured 100 --repeats 3 --profile \
  --output-dir tmp/c01-full
```

Supported ranges: warm-up 1–127, measured frames 1–200, and positive repeats/threads. Allow roughly 4.5–6 hours for the full run. Only GPU 0 is used.

## Code and outputs

- `prepare_inputs.py`: pinned source/data retrieval, checkpoint reconstruction and optional ZIP.
- `bench_bar.py`: CLI and experiment order.
- `bar_study.py`: settings, checkpoints and causal recorded inputs.
- `bar_reference.py`, `bar_checks.py`: decision stages and native/head/reset comparisons recorded in CSVs.
- `bar_measure.py`: paced calls and controlled order batches.
- `bar_results.py`, `bar_profile.py`: summaries, figures and separate profiler captures.

Raw timings/orders flush after each repeat. Memory/progress CSVs and ZIP snapshots retain completed work.


A successful full run records **25,200 steady calls**, **5,040 warm-ups**, **864 controlled-batch samples**, and **42 profiler captures**.

`completion.json` records completion; exceptions retain `failure.txt` and partial results.

Summaries separate recordings, repeats and warm-up/steady state.

Temporal timing uses 2 Hz observations and recorded requested-command feedback, native event replay is checked separately. [Measured results](results.md).
