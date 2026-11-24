# Run the BAR H=1 benchmark

Weights were reconstructed using the training commands in [Team B's reproduction instructions](https://github.com/Na00s/hpml/blob/team-b/b03-baseline/docs/b03/README.md#what-runs). Training code, model files and inputs are not included in this contribution.

## Setup and inputs

Run from the repository root with Python 3.12+:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0
python -m pip install -r scripts/c01/requirements-bar.txt
```

Provide these three paths:

| Argument | Required file/directory |
|---|---|
| `--model-dir` | Model checkout containing `bar_policy/`, using the [reference model code](https://github.com/Na00s/hpml/tree/team-b/b03-baseline/bar_policy) |
| `--checkpoint` | Reconstructed `h1_best.pt` |
| `--trace` | The notebook's recorded `trace.json` containing `states`, `requests`, `endpoints` and `map_name` |

Place the model code, `.pt` file and recorded trace in a local directory and replace these paths. The checkpoint alone is not sufficient to run recorded-input measurements.

## Run

Small CPU run, including all three game phases, history preparation and plots:

```sh
python scripts/c01/bench_bar.py \
  --model-dir "$C01_INPUT" --checkpoint "$C01_INPUT/h1_best.pt" \
  --trace "$C01_INPUT/trace.json" --devices cpu \
  --warmup 2 --measured 4 --repeats 1 --history-points 2 \
  --output-dir tmp/c01-cpu
```

Full notebook workload, GPU first and CPU second:

```sh
python scripts/c01/bench_bar.py \
  --model-dir "$C01_INPUT" --checkpoint "$C01_INPUT/h1_best.pt" \
  --trace "$C01_INPUT/trace.json" --devices cuda:0 cpu \
  --warmup 20 --measured 200 --repeats 3 --history-points 8 \
  --profile --output-dir tmp/c01-gpu
```

The full run takes about 33 minutes of paced calls, plus preparation/profiling. Only `cuda:0` is used. For Mac, use `--devices cpu`. Choose a new or empty output directory.

## Code and outputs

- `bench_bar.py`: entry point, model/input paths and experiment order.
- `bar_fixture.py`: recorded observations and causal history selection.
- `bar_reference.py`: trained policy, stage timings and native action checks.
- `bar_measure.py`: paced measurements, memory, profiling, summaries and plots.

Outputs: `timings.csv`, `summary.csv`, `stage_summary.csv`, `memory.csv`, `workload.csv`, `history_preparation.csv`, `native_unpaced.csv` and three plots. `--profile` also writes operator CSVs, `profile_summary.csv` and local Chrome trace files.

Native action checks run before timing and fail if outputs differ. Warm-up rows stay in `timings.csv` but are excluded from steady-state summaries. The full run measures 3,600 steady decisions plus 360 warm-up calls.

H=1 runs the model. H=1/8/32/128 history experiments measure CPU preparation only. The receiver records commands locally; it does not execute them in the game. [Measured results](results.md).
