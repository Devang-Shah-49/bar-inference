# Run the C08 serving comparison

Run these commands from the repository root. C08 compares native inference
candidates (FP32 eager reference vs FP32 `cuda_graph_decoder`) through C07's
recording-executor timing path, and prepares hash-manifested candidate
artifact ZIPs. It uses the frozen C01 inputs under `tmp/c01-inputs/`.

It does not run live games; live-game integration with Team D's runner is
pending.

## Set up the environment

Create and activate a fresh venv from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0
python -m pip install -r scripts/c01/requirements-bar.txt
python -m pip install -r scripts/c07/requirements.txt
python -m pip install --upgrade matplotlib
```

The Linux `.venv` in this workspace is pre-built with CUDA PyTorch; on Windows
create a separate venv rather than overwriting it:

```powershell
py -3.14 -m venv .venv-c08-win
.\\.venv-c08-win\\Scripts\\Activate.ps1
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

Run the recording-executor comparison end-to-end on CPU (correctness check only):

```sh
python scripts/c08/recording.py --inputs tmp/c01-inputs --output-dir evidence/c08/recording-h8 --history 8 --device cpu
```

Run on GPU (measurements comparable to other teams' results):

```sh
python scripts/c08/recording.py --inputs tmp/c01-inputs --output-dir evidence/c08/recording-h8 --history 8 --device cuda:0
```

Then summarize the raw stage outputs into CSVs and a report:

```sh
python scripts/c08/summarize_recording.py --run-dir evidence/c08/recording-h8
```

Prepare hash-manifested candidate artifact ZIPs (eager, graph, vLLM at H=8):

```sh
python scripts/c08/package_candidates.py --inputs tmp/c01-inputs --output-dir evidence/c08/packages-h8 --history 8
```

Regenerate the C06 capacity extract into C08 evidence:

```sh
python scripts/c08/import_c06.py
```

This runs H=8 by default; pass `--history 1` for H=1. All outputs go under
`evidence/c08/` by default.

## Speed up the run

The default matrix is large: 2 candidates × 2 traces × 3 phases × 3 repeats,
each with 20 warm-up and 100 measured decisions. To reduce runtime:

- **Use `--device cuda:0`**: GPU inference is significantly faster than CPU.
- **Smoke run**: cut warm-up, measured, and repeats:

  ```sh
  python scripts/c08/recording.py --inputs tmp/c01-inputs --output-dir tmp/c08-smoke \
    --history 8 --device cuda:0 --warmup 2 --measured 10 --repeats 1
  ```

- **Single trace or phase**: limit the scope:

  ```sh
  python scripts/c08/recording.py --inputs tmp/c01-inputs --output-dir tmp/c08-smoke \
    --history 8 --device cuda:0 --traces trace_data01.json --phases early --repeats 1
  ```

- **H=1 instead of H=8**: shorter context, faster per-decision inference:

  ```sh
  python scripts/c08/recording.py --inputs tmp/c01-inputs --output-dir tmp/c08-smoke \
    --history 1 --device cuda:0 --warmup 2 --measured 10 --repeats 1
  ```

Each candidate/trace/phase/repeat combination spawns a fresh subprocess, so
reducing any of `--warmup`, `--measured`, `--repeats`, `--traces`, or
`--phases` cuts runtime roughly linearly.

## Vary the study

Change history, output directory, traces, phases, or timing budget:

```sh
python scripts/c08/recording.py \
  --inputs tmp/c01-inputs \
  --output-dir evidence/c08/recording-h1 \
  --history 1 \
  --device cuda:0 \
  --traces trace_data01.json trace_pinewood.json \
  --phases early middle late \
  --warmup 20 \
  --measured 100 \
  --repeats 3
```

- `--inputs`: C01 input bundle (default `tmp/c01-inputs`).
- `--output-dir`: destination for `run_manifest.json`, stage outputs, and summaries.
- `--history`: context window, 1 or 8 (default 8).
- `--device`: `cpu` or `cuda:0` (default `cuda:0`).
- `--traces`: which recordings to use (default both).
- `--phases`: early/middle/late (default all three).
- `--warmup`: warm-up decisions per case (default 20).
- `--measured`: measured decisions per case (default 100).
- `--repeats`: fresh-process repeats per case (default 3).

---

## Full pipeline (all steps, both histories)

The sections above show each step on its own. This block runs the whole
recording-executor, summary, packaging and C06-extract pipeline for H=8 and
H=1 in order, using only the commands and flags documented above. It stops at
the first failure. The default matrix is 2 candidates x 2 traces x 3 phases x 3
repeats = 36 fresh subprocesses per history, so expect it to take a while; use
a smoke run first (see "Speed up the run").

```sh
set -euo pipefail
for H in 8 1; do
  python scripts/c08/recording.py --inputs tmp/c01-inputs \
    --output-dir evidence/c08/recording-h${H} --history ${H} --device cuda:0
  python scripts/c08/summarize_recording.py --run-dir evidence/c08/recording-h${H}
  python scripts/c08/package_candidates.py --inputs tmp/c01-inputs \
    --output-dir evidence/c08/packages-h${H} --history ${H}
  python scripts/c08/import_c06.py --history ${H}
done
```

## Record the environment (do this before the run)

Save the facts a second person needs to match your setup. Run from the
repository root with the venv active:

```sh
mkdir -p evidence/c08
git rev-parse HEAD            | tee evidence/c08/git_revision.txt
git status --porcelain        | tee evidence/c08/git_status.txt   # should be empty
python --version              | tee evidence/c08/python_version.txt
python -m pip freeze          > evidence/c08/pip_freeze.txt
nvidia-smi                    | tee evidence/c08/nvidia_smi.txt
sha256sum tmp/c01-inputs/temporal_h8.pt tmp/c01-inputs/temporal_h1.pt \
                              | tee evidence/c08/checkpoint_sha256.txt
```

If `git status` is not empty, commit or stash first; results from an uncommitted
tree cannot be reproduced from a commit hash.

## Verify the packaged candidates

This checks every package ZIP against `package_manifest.json`, the packaged
checkpoint hash against the one in `tmp/c01-inputs`, and every file inside each
ZIP against the hashes in its own `candidate.json`:

```sh
python - <<'EOF'
import hashlib, json, pathlib, zipfile

def sha(b): return hashlib.sha256(b).hexdigest()
bad = 0
for mpath in sorted(pathlib.Path("evidence/c08").glob("packages-h*/package_manifest.json")):
    d, m = mpath.parent, json.loads(mpath.read_text())
    ckpt = pathlib.Path(f"tmp/c01-inputs/temporal_h{m['history']}.pt")
    if ckpt.exists() and sha(ckpt.read_bytes()) != m["checkpoint_sha256"]:
        print("CHECKPOINT MISMATCH", ckpt); bad += 1
    for p in m["packages"]:
        z = d / p["path"]
        if sha(z.read_bytes()) != p["sha256"]:
            print("ZIP HASH MISMATCH", z); bad += 1
        zf = zipfile.ZipFile(z)
        cand = json.loads(zf.read("candidate.json"))
        for name, info in cand["files"].items():
            if sha(zf.read(name)) != info["sha256"]:
                print("FILE MISMATCH", z.name, name); bad += 1
    print("checked", mpath)
print("OK" if bad == 0 else f"{bad} problem(s)")
EOF
```

ZIP bytes can differ between two packaging runs because ZIP files embed
timestamps, so when comparing against someone else's run, compare the
per-file hashes in `candidate.json`, not the ZIP hashes.


## What these measurements include

| Output | Covers | Does not cover |
|---|---|---|
| `recording.py` / `summarize_recording.py` | Model-side timing per decision through C07's recording-executor path, for the FP32 eager reference and the FP32 CUDA-graph decoder | Game engine communication, transport, engine submission, observation age in a live game; the vLLM candidate |
| `import_c06.py` | The C06 capacity extract (trace-driven client at the serving boundary, 100 ms deadline in the summary) | Live games; the vLLM runs used a different software stack from the native runs |
| `package_candidates.py` | Hash-manifested ZIPs of the eager, graph and vLLM candidates | A game adapter (`game_adapter` is `null` in every manifest) |

Any C08 figure that should include full engine communication needs the live
path below; until then, label these numbers "recording executor" or
"serving boundary".

## Live games (pending)

Not runnable yet. Each package manifest lists the outstanding work: bind the
candidate to Team D's approved reset/predict factory interface, and add the
EVAL-03 launch assets and matched game settings (maps, seeds, opponents,
resource allocations). When those exist, add the live launch command here and
record the workload manifest next to it.