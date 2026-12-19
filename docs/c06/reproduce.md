# Run the BAR serving capacity study

Plays recorded BAR games against one policy server on a fixed game clock and finds how many games each serving approach can handle within the decision deadline.

## Setup and inputs

Use Devang's shared input bundle (`hpml-c04-b04-frozen-inputs.zip`). Do not rebuild the weights:

```sh
unzip hpml-c04-b04-frozen-inputs.zip -d tmp
```

Native environment (PyTorch 2.11, as in C04), and a separate vLLM environment (vLLM 0.34, PyTorch 2.14, as in C03) only for the vLLM arm:

```sh
bash scripts/c04/setup.sh torch tmp/c06-torch-env
bash scripts/c04/setup.sh vllm tmp/c06-vllm-env
```

## Run

```sh
tmp/c06-torch-env/bin/python scripts/c06/run_capacity.py --inputs tmp/c01-inputs --output-dir tmp/c06-full
```

This takes about 2.5 hours on one GPU. The exit code is 0 only if every delivered decision equals the same game served alone. `--resume` continues an interrupted run in the same output directory.

vLLM arm (C03's backend, one game at a time, with C03's in-process engine and start-up warm-up). The model length must be above the 1,024 warm-up tokens, and the games here run longer than C03's episodes:

```sh
C03_VLLM_MAX_MODEL_LEN=2048 C03_VLLM_INPROC=1 C03_VLLM_PREWARM_TOKENS=1024 \
  tmp/c06-vllm-env/bin/python scripts/c06/run_capacity.py \
  --inputs tmp/c01-inputs --arms vllm_serial serial_eager --output-dir tmp/c06-vllm
```

On Colab, use a T4 GPU runtime and upload the bundle zip:

```sh
!git clone -b team-c/c06-concurrency https://github.com/Na00s/hpml.git
%cd hpml
!unzip -q /content/hpml-c04-b04-frozen-inputs.zip -d tmp
!bash scripts/c04/setup.sh torch tmp/c06-torch-env
!tmp/c06-torch-env/bin/python scripts/c06/run_capacity.py --inputs tmp/c01-inputs --output-dir tmp/c06-colab
```

If the runtime disconnects, run the last line again with `--resume`.

## What a run does

1. Checks that batching does not change decisions: every game in one batch versus each game alone.
2. Computes each game's decisions served alone by B04's unchanged stream. Every reply is compared with them.
3. Capacity sweep: each repeat runs every schedule, arm and game count once. An arm stops growing the game count when it misses the largest deadline on more than half of its decisions. `serial_batched` is the batched engine taking one request at a time, so engine speed and batching show up separately.
4. Cold cache: the server rebuilds each game's history for every request.
5. Overload: each arm gets twice the games it handled in the staggered sweep at 100 ms. A quarter of them play, then all, then a quarter again (half its capacity, double, half).

Games only use continuous stretches of a recording. The recordings join separate windows of a match, and crossing a join would send minutes of orders as one step.

An arm supports N games at a deadline when, over its repeats pooled, at most 1% of decisions miss it, no repeat misses more than 3%, and every reply matches the game served alone. `recommendation.csv` gives the largest passing N and the next tested N, where it first fails. Runs where the client sent 1% of requests more than 10 ms late while itself using over half a CPU are counted in `client_limited_runs`. Late sends with an idle client mean the server was too busy to read them, which counts against the server.

## Code and outputs

- `run_capacity.py`: CLI and step order.
- `capacity_study.py`: settings, game lanes, schedules, arms.
- `capacity_model.py`: one-game-at-a-time and batched engines, and the batching check.
- `capacity_server.py`: server process, queue, stale-request rule, batching policies.
- `capacity_client.py`: open-loop game client.
- `capacity_vllm.py`: C03's vLLM stream as an arm.
- `capacity_results.py`: summaries, recommendation, figures.

Outputs go to the output directory and a ZIP: per-request timings (`requests.csv.gz`), batches, `capacity.csv`, `recommendation.csv`, the overload timeline, `batching_check.csv`, figures and `completion.json`.

[Measured results](results.md).
