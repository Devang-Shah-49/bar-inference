# C00 Faynt inference benchmark

The benchmark compares full history recomputation with Faynt's KV cached on recorded Melee inputs. 

Both paths produce one greedy controller per lane using the same observations and executed controller history. 

## Files

- [bench_faynt.py](../scripts/c00/bench_faynt.py) - Entry point for checks, timing, exports
- [faynt_policy.py](../scripts/c00/faynt_policy.py) - Loads pinned model & implements action, cache checks.
- [faynt_fixture.py](../scripts/c00/faynt_fixture.py) - Verifies and converts the pinned replay using the published [Faynt adapter conventions](https://github.com/Na00s/Faynt-Benchmarks/blob/39bc007537501c16d6e2dac6f2bcaafe3b84a8c9/evaluation/melee_rl/env/libmelee_frames.py).
- [plot_faynt.py](../scripts/c00/plot_faynt.py) plots the exported timing summaries.

## Commands - CPU Run

Use Python 3.12+. 

~~~sh
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0
PYUBJSON_NO_EXTENSION=1 python -m pip install -r scripts/c00/requirements-faynt.txt

python scripts/c00/bench_faynt.py --device cpu --batch-sizes 1 8 --check-only
~~~

To exercise timing, file output, plotting with a shorter run:

~~~sh
python scripts/c00/bench_faynt.py --device cpu --batch-sizes 1 8 \
  --repeats 1 --native-measured-frames 16 --output-dir /tmp/c00-faynt-cpu-run
python scripts/c00/plot_faynt.py /tmp/c00-faynt-cpu-run
~~~

## Commands - GPU Run

Use Python 3.12+, PyTorch 2.11.0+cu130, CUDA build 13.0, driver 580.178.04.

~~~sh
PYUBJSON_NO_EXTENSION=1 python -m pip install -r scripts/c00/requirements-faynt.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'

python scripts/c00/bench_faynt.py --device cuda:0 --batch-sizes 1 8 --check-only
python scripts/c00/bench_faynt.py --device cuda:0 --batch-sizes 1 8 \
  --repeats 3 --output-dir /tmp/c00-faynt-gpu-run
python scripts/c00/plot_faynt.py /tmp/c00-faynt-gpu-run
~~~