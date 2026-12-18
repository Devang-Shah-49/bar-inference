# Run the C05 cache-memory study

Run these commands from the repository root. The study uses the frozen C01
inputs, including the checkpoint and recorded-game fixtures under
`tmp/c01-inputs/`.

## Set up the environment

Create and activate a fresh venv from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0
python -m pip install -r scripts/c01/requirements-bar.txt
python -m pip install --upgrade matplotlib
```

The Linux `.venv` in this workspace is pre-built with CUDA PyTorch; on Windows
create a separate venv rather than overwriting it:

```powershell
py -3.14 -m venv .venv-c05-win
.\.venv-c05-win\Scripts\Activate.ps1
```

Confirm the environment sees CUDA before starting the study:

```sh
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA device')"
```

Prepare the C01 inputs (traces + checkpoints) if they are not already present:

```sh
python scripts/c01/prepare_inputs.py --output-dir tmp/c01-inputs
```

## Run everything

Run the full C05 study end-to-end on CPU (for a correctness check):

```sh
python scripts/c05/cache_study.py --device cpu --out-dir evidence/c05
```

Run on GPU (measurements comparable to other teams' results):

```sh
python scripts/c05/cache_study.py --device cuda:0 --out-dir evidence/c05
```

This runs the controlled-stream comparisons, recorded-game checks, async-reset
check, latency and memory sweep, Faynt ring-buffer comparison, HAL temporal
cache ablation, vLLM prefix-cache study, and figures. Results are written to
`evidence/c05/` by default.

Encoder, history, and decoder model work runs on the selected device. Timed GPU
blocks synchronize before and after each block. Fixture preparation, Python
control flow, agreement metrics, and the vLLM prefix-hash simulation remain
CPU-side. The latency sweep measures history execution only; it does not include
state encoding or action decoding.

Use `--device cpu` only for a correctness check; those timings are not
comparable to GPU measurements.

## Vary the study

Change the checkpoint, output directory, context window, sweep windows, or
controlled-stream length:

```sh
python scripts/c05/cache_study.py \
  --device cuda:0 \
  --checkpoint path/to/checkpoint.pt \
  --out-dir path/to/results \
  --H 8 \
  --sweep-H 4 8 16 32 \
  --n-steps 64
```

- `--device cpu` / `cuda:0`: execution device (CPU timings are not comparable to GPU).
- `--checkpoint`: path to a B04-format checkpoint (default `tmp/c01-inputs/temporal_h8.pt`).
- `--out-dir`: destination for all CSVs, figures, and `completion.json`.
- `--H`: context window size (default 8).
- `--sweep-H`: windows to sweep for latency/memory curves (default `4 8 16 32`).
- `--n-steps`: controlled stream length in timesteps; must be at least `2*H+1`.

## Code and outputs

- `scripts/c05/cache_study.py`: CLI and experiment order (orchestrates all modules).
- `scripts/c05/common.py`: shared constants, phase definitions, C02 tolerances.
- `scripts/c05/paths.py`: full-pass, exact-window recompute, KV-cache stream, ring-buffer stream.
- `scripts/c05/tokens.py`: controlled-stream token generation through B04's encoder.
- `scripts/c05/metrics.py`: per-head logit decoding and agreement metrics.
- `scripts/c05/controlled.py`: controlled-stream eviction study.
- `scripts/c05/recorded_games.py`: C02 ReferenceBackend vs HistoryStream agreement.
- `scripts/c05/async_reset.py`: async-reset test at representative token positions.
- `scripts/c05/sweep.py`: latency/memory sweep across window sizes.
- `scripts/c05/vllm.py`: vLLM prefix-cache hash simulation.
- `scripts/c05/figures.py`: information-retained diagram and latency/memory curves.

Modules can be imported individually (e.g. `from c05.controlled import
run_controlled_study`) and accept `policy`, `fspec`, `aspec`, and `H`, so they
can be driven with different checkpoints than the frozen ones in
`tmp/c01-inputs/`.

Outputs under `evidence/c05/`:

| Output | Contents |
|---|---|
| `results.csv` | Controlled-stream per-token, per-phase, per-head agreement |
| `recorded_games.csv` | C02 ReferenceBackend vs HistoryStream on 6 recorded cases |
| `async_reset.csv` | reset() at 4 points vs fresh stream |
| `sweep.csv` | Latency/memory sweep across H = 4, 8, 16, 32 |
| `vllm_prefix_cache.csv`, `vllm_prefix_cache.json` | vLLM APC hash simulation |
| `hal_temporal_cache.json` | HAL temporal-cache ablation |
| `retained_info.png` | Information-retained diagram |
| `curves.png` | Latency/memory curves |
| `completion.json` | Run summary, flags, and phase summaries |

`completion.json` records completion; exceptions retain partial results. Schema
`c05-cache-study-v2`.