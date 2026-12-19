# Run the BAR execution study

Compare complete decision latency, startup costs and memory for eager inference, compiler presets, explicit decoder graphs and vLLM. Uses the prepared C01 inputs and shared C02 correctness checks.

## Setup and inputs

Run from the repository root on Linux with Python 3.12+ and an NVIDIA GPU with a compatible CUDA driver. Measurements used a Tesla T4; the commands are independent of the hosting platform. Keep PyTorch and vLLM in separate environments:

```sh
bash scripts/c04/setup.sh torch tmp/c04-torch-env
bash scripts/c04/setup.sh vllm tmp/c04-vllm-env
```

The setup pins PyTorch 2.11.0+cu129 for native experiments and vLLM 0.34.0 for its PyTorch 2.14 runtime.

Prepare `tmp/c01-inputs` using [C01's input preparation](../c01/reproduce.md#setup-and-inputs):

```sh
tmp/c04-torch-env/bin/python scripts/c01/prepare_inputs.py --output-dir tmp/c01-inputs
```

Required inputs: `bar_policy/`, both trace JSON files, `event_pairs.json`, `random_temporal.pt`, `temporal_h1.pt` and `temporal_h8.pt`. Existing input directories can be passed directly with `--inputs`. Checkpoints are reconstructed from the published training commands.

## Run

Compiler presets, history confirmation, paced checks and the separate vLLM comparison:

```sh
tmp/c04-torch-env/bin/python scripts/c04/run_study.py \
  --inputs tmp/c01-inputs --output-dir tmp/c04-presets \
  --study presets --profile --paced \
  --vllm-python tmp/c04-vllm-env/bin/python
```

Run the eager and shape-policy ablation separately:

```sh
tmp/c04-torch-env/bin/python scripts/c04/run_study.py \
  --inputs tmp/c01-inputs --output-dir tmp/c04-ablation \
  --study baseline --profile --paced
```

Only the vLLM arm, including its same-environment PyTorch reference:

```sh
tmp/c04-vllm-env/bin/python scripts/c04/run_study.py \
  --inputs tmp/c01-inputs --output-dir tmp/c04-vllm \
  --study vllm --configs trained_h8 --profile
```

Defaults: both recordings, early/middle/late, 20 warm-ups, 100 measured decisions and three repeats. `--configs trained_h8` limits a study to H=8. Preset selection uses steady mean; it is not a deployment recommendation. The selected preset is checked at the other requested histories and, with `--paced`, at 2 Hz for trained H=1/H=8.

### Recommended candidate

Compare **`cuda_graph_decoder`** with native eager, including C02 checks, both recordings/all phases, profiles and paced trained H=1/H=8 validation:

```sh
tmp/c04-torch-env/bin/python scripts/c04/run_study.py \
  --inputs tmp/c01-inputs --output-dir tmp/c04-candidate \
  --study baseline --configs trained_h8 trained_h1 \
  --modes native_eager cuda_graph_decoder --profile --paced
```

This selects the explicit graph candidate directly; it does not run compiler presets or vLLM. Default counts remain 20 warm-ups, 100 measured calls and three repeats.

For reuse with the same B04 policy/stream, `bar_runtime.install(policy, "cuda_graph_decoder", stream)` installs KV slicing and bucketed tensor decoding/capture. Construct the stream first and install before observations; let its normal reset/observe/commit path manage history. Decoder graph buffers are created on first use of each bucket. The existing `make_runner` in `bar_native.py` shows the integration. Revalidate a changed model or serving workload through C02.

Reproduce the isolated eager-memory comparison only:

```sh
tmp/c04-torch-env/bin/python scripts/c04/run_study.py \
  --inputs tmp/c01-inputs --output-dir tmp/c04-eager-memory \
  --study memory --configs trained_h8
```

Runs six eager paths in 108 fresh cases with recorded orders checked against native eager; no compilation, graphs, paced waits or repeated C02 suite. Use the baseline study above for C02 acceptance. `memory.csv` retains per-case allocated/reserved peaks and persistent KV storage; `output_checks.csv` records agreement.

### Small local CPU run

For a Mac, install PyTorch and the C01 requirements in a local environment; CUDA/vLLM setup is for Linux GPUs. This checks the ordinary execution and output path:

```sh
python scripts/c04/run_study.py \
  --inputs tmp/c01-inputs --output-dir tmp/c04-cpu \
  --study baseline --configs trained_h8 --device cpu \
  --modes native_eager cache_slice --phases early \
  --warmup 2 --measured 3 --repeats 1
```

## Execution modes

| Mode | Implementation |
|---|---|
| `native_eager` | Unmodified reference inference |
| `cache_slice` | CPU timestep indices and contiguous KV eviction slices |
| `packed_transfer` | Input transfers packed by dtype |
| `decoder_tensor` | Tensor-based greedy selection and one packed output copy |
| `combined_eager` | Cache slicing + tensor decoder |
| `fixed_eager` | Combined path with at least 128 decoder unit slots |
| `padded_eager` | Combined path with power-of-two decoder buckets |
| `compile_decoder` | Bucketed decoder compiled with automatic CUDA graphs disabled |
| `default`, `reduce-overhead`, `max-autotune`, `max-autotune-no-cudagraphs` | Standard `torch.compile` presets on that same bucketed decoder |
| `cuda_graph_decoder` | Explicit bucketed decoder capture/replay |
| `vllm_stream` | C03 streaming adapter; eager, compile-only `NONE`, or `PIECEWISE` initialization |

Encoder, history updates, host unpacking, order conversion and serialization remain outside decoder capture. Sampled/forced decoding uses the native decoder. vLLM leaves its timestep-mask attention outside piecewise graphs. Full vLLM graphs are excluded because the mask is installed after initialization/capture.

C04 sets `C03_VLLM_EXECUTION` per child process; unset retains C03's original eager mode default. Engine statistics record the resolved `compilation_mode` and `cudagraph_mode`; backend selection remains in the vLLM logs.

## Code and outputs

- `bench_bar.py`: model/input setup and one timing case.
- `bar_runtime.py`: cache, transfer, tensor-decoder and execution changes.
- `check_bar.py`: C02 numerical, action, reset and service comparisons.
- `bar_native.py`: boundary-fenced wall timing, memory and separate profiles.
- `run_study.py`: the experiment coordinator, fresh subprocesses, parity gates and resume.
- `bar_results.py`: raw-call summaries, preparation/session costs, first-use costs and figures.

Outputs include `timings.csv.gz`, `summary.csv`, `repeat_summary.csv`, `session_totals.csv`, `session_summary.csv`, `amortization.csv`, `memory.csv`, `startup.csv`, `parity_summary.csv`, `output_checks.csv` and profiles. Case directories retain decoded orders and detailed checks. `completion.json` and `stages.json` record failures. Failed candidates are excluded from subsequent timing.

`postwarm` summaries retain every call after warm-up, including first-use compilation/capture. `steady` excludes calls labeled `startup`. Paced response includes queue delay. CUDA peaks include retained graph pools and are recorded separately for each case. [Measured results](results.md).
