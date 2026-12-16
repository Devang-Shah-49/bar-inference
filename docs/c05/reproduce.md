# Run the C05 cache study

Run these commands from the repository root. The study uses the frozen C01
inputs, including the checkpoint and recorded-game fixtures under
`tmp/c01-inputs/`.

## Set up the environment

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0
python -m pip install -r scripts/c01/requirements-bar.txt
python -m pip install --upgrade matplotlib
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run everything

```sh
python scripts/c05/cache_study.py
```

This runs the controlled-stream comparisons, recorded-game checks, async-reset
check, latency and memory sweep, Faynt ring-buffer comparison, HAL temporal
cache ablation, vLLM prefix-cache study, and figures. Results are written to
`evidence/c05/` by default.

The default checkpoint is `tmp/c01-inputs/temporal_h8.pt`. To choose another
checkpoint, output directory, context window, or sweep windows, pass options:

```sh
python scripts/c05/cache_study.py --checkpoint path/to/checkpoint.pt --out-dir path/to/results --H 8 --sweep-H 4 8 16 32
```

Use `--n-steps` to change the controlled stream length. It must be at least
`2*H+1` timesteps.
