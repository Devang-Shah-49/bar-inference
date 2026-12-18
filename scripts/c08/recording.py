"""Rerun C08's recording-executor comparison for the two exact H=1/8 paths.

Candidate selection follows the completed C07 result: FP32 eager is the
reference and FP32 cuda_graph_decoder is the fastest exact candidate. Quantized
paths did not show a useful speed tradeoff in C07. vLLM is run separately in
its pinned runtime with scripts/c03/latency.py.
"""
# TODO (needs additional input): live engine transport, order-application
# timings, and matched live-game outcomes require Team D's game runner and an
# approved EVAL-03 game list/settings/protocol. See manifest todo list.

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TRACES = ("trace_data01.json", "trace_pinewood.json")
PHASES = ("early", "middle", "late")
CANDIDATES = (
    {
        "name": "reference_fp32_eager",
        "mode": "fp32",
        "backend": "eager",
        "precision": "fp32",
        "implementation": "native eager",
    },
    {
        "name": "exact_fp32_cuda_graph_decoder",
        "mode": "fp32",
        "backend": "graph",
        "precision": "fp32",
        "implementation": "cuda_graph_decoder",
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hashes_under(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): sha256(path)
        for path in sorted(directory.rglob("*.py"))
        if path.is_file()
    }


def package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="C01 input bundle")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history", type=int, choices=(1, 8), default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--traces", nargs="+", default=list(TRACES), choices=TRACES)
    parser.add_argument("--phases", nargs="+", default=list(PHASES), choices=PHASES)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--measured", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    inputs = args.inputs.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = inputs / f"temporal_h{args.history}.pt"
    if not checkpoint.is_file():
        parser.error(f"missing checkpoint: {checkpoint}")
    if not (inputs / "bar_policy").is_dir():
        parser.error(f"missing policy codec sources: {inputs / 'bar_policy'}")
    missing = [name for name in args.traces if not (inputs / name).is_file()]
    if missing:
        parser.error(f"missing trace(s): {', '.join(missing)}")

    try:
        import torch

        runtime = {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device_name": (
                torch.cuda.get_device_name(args.device)
                if str(args.device).startswith("cuda") and torch.cuda.is_available()
                else None
            ),
        }
    except ImportError:
        runtime = {"torch": None, "cuda_runtime": None, "device_name": None}
    runtime["packages"] = package_versions(("numpy", "pandas", "matplotlib", "torchao", "vllm"))

    codecs = inputs / "bar_policy"
    codec_hashes = hashes_under(codecs) if codecs.is_dir() else {}
    code_hashes = {
        scope: hashes_under(ROOT / scope)
        for scope in ("scripts/c01", "scripts/c04", "scripts/c07")
    }
    requirement_files = (
        ROOT / "scripts" / "c01" / "requirements-bar.txt",
        ROOT / "scripts" / "c07" / "requirements.txt",
        ROOT / "scripts" / "c07" / "requirements-t4.txt",
    )

    manifest = {
        "issue": "C08",
        "status": "recording_executor_only",
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_revision": git_revision(),
        "python": sys.version,
        "platform": platform.platform(),
        "runtime": runtime,
        "device": args.device,
        "history": args.history,
        "checkpoint": {
            "path": checkpoint.name,
            "sha256": sha256(checkpoint),
        },
        "inputs": {name: sha256(inputs / name) for name in args.traces},
        "training_notes_sha256": (
            sha256(inputs / "training_notes.json")
            if (inputs / "training_notes.json").is_file()
            else None
        ),
        "codec_files": codec_hashes,
        "code_files": code_hashes,
        "requirement_files": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in requirement_files
            if path.is_file()
        },
        "runner_sha256": sha256(Path(__file__).resolve()),
        "c07_case_sha256": sha256(ROOT / "scripts" / "c07" / "case.py"),
        "c07_precision_helper_sha256": sha256(
            ROOT / "scripts" / "c07" / "helpers" / "precision.py"
        ),
        "timing_helper_sha256": sha256(ROOT / "scripts" / "c04" / "bar_native.py"),
        "protocol": {
            "warmup_decisions": args.warmup,
            "measured_decisions": args.measured,
            "fresh_process_repeats": args.repeats,
            "cadence_hz": 2,
            "deadline_ms": 100,
            "batch_size": 1,
            "decoding": "greedy",
        },
        "candidates": list(CANDIDATES),
        "stages": [],
        "todo": [
            "Record full engine transport and order-application timings with Team D runner.",
            "Add matched live games after EVAL-03 protocol approval.",
            "Verify C06 checkpoint identity against this package before reusing its capacity recommendation.",
            "Check C06 dynamic_w10 capacity in the live game path.",
        ],
    }
    manifest_path = output / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    script = ROOT / "scripts" / "c07" / "case.py"
    for candidate in CANDIDATES:
        for trace in args.traces:
            for phase in args.phases:
                for repeat in range(1, args.repeats + 1):
                    name = f"{candidate['name']}/{Path(trace).stem}/{phase}/repeat_{repeat}"
                    case_output = output / name
                    case_output.mkdir(parents=True, exist_ok=True)
                    command = [
                        sys.executable,
                        str(script),
                        "timing",
                        "--inputs",
                        str(inputs),
                        "--output",
                        str(case_output),
                        "--history",
                        str(args.history),
                        "--mode",
                        candidate["mode"],
                        "--backend",
                        candidate["backend"],
                        "--device",
                        args.device,
                        "--trace",
                        trace,
                        "--phase",
                        phase,
                        "--repeat",
                        str(repeat),
                        "--warmup",
                        str(args.warmup),
                        "--measured",
                        str(args.measured),
                        "--paced",
                    ]
                    started = time.monotonic()
                    with (case_output / "driver.log").open("w", encoding="utf-8") as log:
                        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    stage = {
                        "name": name,
                        "returncode": result.returncode,
                        "seconds": time.monotonic() - started,
                        "command": command,
                    }
                    manifest["stages"].append(stage)
                    manifest["status"] = "running"
                    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                    print(name, "PASS" if result.returncode == 0 else "FAILED", flush=True)

    manifest["status"] = (
        "recording_complete" if all(stage["returncode"] == 0 for stage in manifest["stages"])
        else "recording_incomplete"
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    from summarize_recording import summarize

    summarize(output)
    return 0 if manifest["status"] == "recording_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
