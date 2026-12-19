# Reproduce the C03 vLLM feasibility runs

vLLM needs Linux and an NVIDIA GPU. These runs used a T4 on Colab or Kaggle. Keep vLLM and the C01/C02 eager environment in **separate runtimes**: vLLM installs its own PyTorch (2.14.0 for vLLM 0.34.0), while C01/C02 pin PyTorch 2.11.0.

## 1. Environment probe (vLLM runtime)

`probe_env.py` imports nothing from this repository, so it can be uploaded on its own.

```sh
pip install vllm==0.34.0
# restart the Python session after installing
python scripts/c03/probe_env.py --output-dir tmp/c03-env
```

The full run takes about 10 minutes and starts about ten vLLM engines. A quick check that starts two or three engines:

```sh
python scripts/c03/probe_env.py --output-dir tmp/c03-quick \
    --backends default --variants b04_fp32 --skip-cudagraph
```

Outputs:

- `summary.md`: tables.
- `results.json`: all results.
- `logs/`: one JSON result and one log per subprocess.
- `models/`: tiny test models. Not committed.

Committed logs are renamed `*.log.txt` because the repository ignores `*.log`.

## 2. C02 parity baseline (C01/C02 runtime)

Rebuild the inputs. This needs read access to this repository's `origin`; on Colab, pass a token through Colab Secrets.

```sh
pip install torch==2.11.0
pip install -r scripts/c01/requirements-bar.txt
python scripts/c01/prepare_inputs.py --output-dir tmp/c01-inputs --zip
python scripts/c02/check_parity.py --inputs tmp/c01-inputs --devices cpu cuda:0 --output-dir tmp/c02-check
```

`completion.json` must report `"passed": true` with 1,818 decisions. Keep `tmp/c01-inputs.zip` and `tmp/c02-check/fixtures` together. Later C03 backends are checked against these fixtures:

```sh
python scripts/c02/check_parity.py --inputs tmp/c01-inputs --fixtures tmp/c02-check/fixtures \
    --backend <name> --devices cuda:0 --skip-controls --output-dir tmp/c02-<name>
```

Reconstructed checkpoints vary across platforms. The hashes for the committed baseline are in [results.md](results.md).

## 3. B04 backbone in vLLM, window disabled (vLLM runtime)

This step needs `scripts/c02` and `scripts/c03` from this branch, the `c01-inputs`, and the C02 fixtures built from those inputs. It also needs `pandas`, which C02's modules import.

```sh
pip install vllm==0.34.0 pandas
python scripts/c03/backbone_parity.py --inputs tmp/c01-inputs \
    --fixtures tmp/c02-check/fixtures --output-dir tmp/c03-backbone
```

For each C02 configuration, the script converts the checkpoint with `b04_llama.py` and checks the conversion in Transformers. It then starts one vLLM engine and sends one request per token prefix. Outputs:

- `summary.md`, `results.json`.
- `per_token.csv`: per-token differences from B04 with the window off (`causal`) and on (`window`).
- `logs/`.
- `models/`: converted checkpoints and tensors. Not committed.

The exit code is 0 when vLLM matches the window-off B04 backbone within 1e-4 everywhere.

## 4. B04 backbone in vLLM, timestep-window mask (vLLM runtime)

Same environment and inputs as section 3:

```sh
python scripts/c03/backbone_parity.py --inputs tmp/c01-inputs \
    --fixtures tmp/c02-check/fixtures --window-mask --output-dir tmp/c03-window
```

The script installs the mask from `scripts/c03/vllm_window.py` in every vLLM engine and sets `VLLM_ALLOW_INSECURE_SERIALIZATION=1` inside the worker process only. The exit code is 0 when vLLM matches B04 *with its window* within 1e-4 everywhere.

## 5. C02 decision checks through vLLM (vLLM runtime)

`--backend vllm` swaps C02's history computation for `scripts/c03/vllm_backend.py`. The encoder, CommandEmbed and the B02 decoder still run in PyTorch on the chosen device. Each decision sends the episode so far to vLLM as one prompt-embeds request. There is one vLLM engine per configuration. The window mask is installed, and prefix caching is on with one salt per episode.

The vLLM runtime has PyTorch 2.14, not C02's 2.11. Install C02's other dependencies without pins so that vLLM's packages are left alone:

```sh
pip install vllm==0.34.0 pandas matplotlib psutil
python scripts/c02/check_parity.py --inputs tmp/c01-inputs --fixtures tmp/c02-check/fixtures \
    --backend vllm --devices cuda:0 --skip-controls --output-dir tmp/c02-vllm
```

`completion.json` must report `"passed": true` with 909 decisions. `--backend vllm_stream` checks the step 5 backend the same way. `vllm_engines.json` records each engine's startup time, request count, mask-table loads and prefix-cache counters. Optional environment variables: `C03_VLLM_MAX_MODEL_LEN` (default 1024), `C03_VLLM_PREWARM_TOKENS` (0, no warm-up), `C03_VLLM_KV_CACHE_BYTES` (256 MiB), `C03_VLLM_GPU_MEMORY_UTILIZATION` (0.2).

vLLM reserves room for one output token, so a prompt can hold at most `C03_VLLM_MAX_MODEL_LEN - 1` tokens. The startup warm-up is capped at that length. Real episodes are not: a decision whose episode is longer fails with a length error, so set `C03_VLLM_MAX_MODEL_LEN` above the longest episode you plan to run.

## 6. Decision latency (vLLM runtime)

`latency.py` replays C01's workload with C01's cadence: both recordings, early/middle/late phases, 254 context observations including 20 warm-ups, then 100 steady decisions at 2 Hz. It runs each path in its own subprocess: eager stream on cuda:0 and on CPU, `vllm_full`, `vllm_stream`, and `vllm_stream_inproc`. The full run takes about 40 minutes on a T4.

```sh
pip install vllm==0.34.0 pandas matplotlib psutil
python scripts/c03/latency.py --inputs tmp/c01-inputs --output-dir tmp/c03-latency
# quick check, about 3 minutes
python scripts/c03/latency.py --inputs tmp/c01-inputs --output-dir tmp/c03-latency-quick \
    --clips trace_data01.json --phases early --measured 20 --no-pace
```

Outputs:

- `summary.md`, `summary.csv`, `results.json`.
- Per path: `timings.csv` with stages, vLLM table/generate time and prompt/cached tokens; `orders.jsonl`; `hidden.pt`; `worker.json` with startup and memory.
- `logs/`.

Orders and hidden states are compared with `eager_cuda` decision by decision.

`--prewarm-tokens 1024` makes each vLLM engine replay a synthetic growing episode at startup. That moves FlexAttention's kernel compiles out of the measured decisions; the startup time includes them. Rerun only the vLLM paths with `--paths vllm_stream vllm_stream_inproc vllm_stream_b16`.
