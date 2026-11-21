# C00 Faynt inference benchmark

The benchmark compares full history recomputation with Faynt's KV cached on recorded Melee inputs.

Both paths produce one greedy controller per lane using the same observations and executed controller history.

Run commands from the repository root. [Results and evidence](results.md).

## Files

- [bench_faynt.py](../../scripts/c00/bench_faynt.py) - Entry point for checks, timing, profiling, exports
- [faynt_policy.py](../../scripts/c00/faynt_policy.py) - Loads pinned model, checkpoints & implements action, KV gathering, cache checks.
- [faynt_fixture.py](../../scripts/c00/faynt_fixture.py) - Replay loading and batch histories. Verifies and converts the pinned replay using the published [Faynt adapter conventions](https://github.com/Na00s/Faynt-Benchmarks/blob/39bc007537501c16d6e2dac6f2bcaafe3b84a8c9/evaluation/melee_rl/env/libmelee_frames.py).
- [plot_faynt.py](../../scripts/c00/plot_faynt.py) plots the exported timing summaries CSVs.

## Setup

Python 3.12+; Internet ON for the first model/replay download.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0
PYUBJSON_NO_EXTENSION=1 python -m pip install -r scripts/c00/requirements-faynt.txt
~~~

## CPU check

```sh
python scripts/c00/bench_faynt.py --device cpu --batch-sizes 1 8 --check-only --output-dir tmp/c00-checks
```

To exercise timing, file output, plotting with a shorter run. Replace `cuda:0` with `cpu`, use `--repeats 1 --native-measured-frames 16`, and omit `--profile` to skip traces.

```sh
python scripts/c00/bench_faynt.py --device cpu --batch-sizes 1 8 \
  --repeats 1 --native-measured-frames 16 --output-dir /tmp/c00-faynt-cpu-run
python scripts/c00/plot_faynt.py /tmp/c00-faynt-cpu-run
```

## GPU benchmark

Use Python 3.12+, PyTorch 2.11.0+cu130, CUDA build 13.0, driver 580.178.04.

```sh
PYUBJSON_NO_EXTENSION=1 python -m pip install -r scripts/c00/requirements-faynt.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'

python scripts/c00/bench_faynt.py --device cuda:0 --batch-sizes 1 8 --check-only
python scripts/c00/bench_faynt.py --device cuda:0 --batch-sizes 1 8 \
  --workloads original expanded --repeats 3 --native-measured-frames 768 \
  --profile --output-dir tmp/c00-gpu
python scripts/c00/plot_faynt.py tmp/c00-gpu
```
