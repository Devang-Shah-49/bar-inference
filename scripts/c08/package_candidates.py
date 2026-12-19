"""Bundle the C07 inference artifacts for the C08 exact candidate set.

The archives contain weights, codecs, and candidate runtime sources. They are
not game-ready until Team D supplies the live policy factory/launcher.

"""

# TODO (needs additional input): binding each candidate to Team D's approved
# reset/predict factory interface, adding EVAL-03 launch assets and matched
# game settings, and producing a launchable game package require Team D's
# runner and final checkpoint/metadata confirmation from Team B.


from __future__ import annotations

import argparse
import json
import platform
import sys
import zipfile
from pathlib import Path

from recording import CANDIDATES, ROOT, git_revision, sha256

VLLM_CANDIDATE = {
    "name": "vllm_stream_inproc",
    "mode": "fp32",
    "backend": "vllm_stream_inproc",
    "precision": "fp32",
    "implementation": "C03 vLLM streaming with in-process engine",
    "config": "trained_h1|trained_h8 (selected by package history)",
}
PACKAGE_CANDIDATES = (*CANDIDATES, VLLM_CANDIDATE)


def package_files(inputs: Path, history: int, vllm: bool = False) -> dict[str, Path]:
    checkpoint = inputs / f"temporal_h{history}.pt"
    codecs = inputs / "bar_policy"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
    if not codecs.is_dir():
        raise FileNotFoundError(f"missing policy codec sources: {codecs}")

    files = {f"policy/{checkpoint.name}": checkpoint}
    for path in sorted(codecs.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            files[f"policy/bar_policy/{path.relative_to(codecs).as_posix()}"] = path
    notes = inputs / "training_notes.json"
    if notes.is_file():
        files["policy/training_notes.json"] = notes

    sources = (
        ROOT / "scripts" / "c04" / "bar_native.py",
        ROOT / "scripts" / "c04" / "bar_runtime.py",
        ROOT / "scripts" / "c07" / "helpers" / "precision.py",
        ROOT / "scripts" / "c07" / "requirements-t4.txt",
        ROOT / "scripts" / "c07" / "requirements.txt",
    )
    for path in sources:
        if path.is_file():
            files[f"source/{path.relative_to(ROOT).as_posix()}"] = path
    if vllm:
        for scope in (ROOT / "scripts" / "c02", ROOT / "scripts" / "c03"):
            for path in sorted(scope.rglob("*")):
                if path.is_file() and path.suffix in (".py", ".json"):
                    files[f"source/{path.relative_to(ROOT).as_posix()}"] = path
        reproduce = ROOT / "docs" / "c03" / "reproduce.md"
        if reproduce.is_file():
            files["source/docs/c03/reproduce.md"] = reproduce
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=ROOT / "tmp" / "c01-inputs",
        help="C01 input bundle (defaults to the repository's tmp/c01-inputs)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="package output directory; defaults to evidence/c08/packages-hN",
    )
    parser.add_argument(
        "--history",
        type=int,
        choices=(1, 8),
        help="history length (defaults to building both 1 and 8)",
    )
    args = parser.parse_args()
    inputs = args.inputs.resolve()
    histories = (args.history,) if args.history is not None else (1, 8)
    for history in histories:
        output = (
            args.output_dir.resolve()
            if args.output_dir is not None and args.history is not None
            else args.output_dir.resolve() / f"packages-h{history}"
            if args.output_dir is not None
            else ROOT / "evidence" / "c08" / f"packages-h{history}"
        )
        output.mkdir(parents=True, exist_ok=True)
        checkpoint = inputs / f"temporal_h{history}.pt"
        packages = []
        for candidate in PACKAGE_CANDIDATES:
            candidate_metadata = dict(candidate)
            if candidate["backend"].startswith("vllm"):
                candidate_metadata["config"] = f"trained_h{history}"
            try:
                files = package_files(
                    inputs, history, vllm=candidate["backend"].startswith("vllm")
                )
            except FileNotFoundError as error:
                parser.error(str(error))
            entries = {
                archive_path: {
                    "sha256": sha256(source_path),
                    "bytes": source_path.stat().st_size,
                }
                for archive_path, source_path in files.items()
            }
            manifest = {
                "issue": "C08",
                "candidate": candidate_metadata,
                "git_revision": git_revision(),
                "history": history,
                "precision": candidate["precision"],
                "checkpoint": {
                    "file": f"policy/{checkpoint.name}",
                    "sha256": sha256(checkpoint),
                },
                "codec_source_sha256": {
                    name: details["sha256"]
                    for name, details in entries.items()
                    if name.startswith("policy/bar_policy/")
                },
                "runtime": (
                    {
                        "python": "3.13.16",
                        "torch": "2.14.0+cu130",
                        "vllm": "0.34.0",
                        "transformers": "5.22.2",
                        "gpu": "Tesla T4",
                        "requirements": "source/docs/c03/reproduce.md",
                    }
                    if candidate["backend"].startswith("vllm")
                    else {
                        "python": "3.13.16",
                        "torch": "2.11.0+cu129",
                        "torchao": "0.18.0",
                        "cuda_runtime": "12.9",
                        "gpu": "Tesla T4",
                        "requirements": "source/scripts/c07/requirements-t4.txt",
                    }
                ),
                "prepared_on": {"python": sys.version, "platform": platform.platform()},
                "files": entries,
                "status": "artifacts_packaged_game_adapter_pending",
                "game_adapter": None,
                "todo": [
                    "Bind the candidate to Team D's approved reset/predict factory interface.",
                    "Add EVAL-03 launch assets and matched game settings before live evaluation.",
                ],
            }
            archive_path = output / f"{candidate['name']}_h{history}.zip"
            with zipfile.ZipFile(
                archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
            ) as archive:
                for archive_name, source_path in files.items():
                    archive.write(source_path, archive_name)
                archive.writestr("candidate.json", json.dumps(manifest, indent=2) + "\n")
            packages.append(
                {
                    "candidate": candidate["name"],
                    "path": archive_path.name,
                    "sha256": sha256(archive_path),
                    "bytes": archive_path.stat().st_size,
                }
            )

        (output / "package_manifest.json").write_text(
            json.dumps(
                {
                    "issue": "C08",
                    "history": history,
                    "checkpoint_sha256": sha256(checkpoint),
                    "packages": packages,
                    "status": "artifacts_packaged_game_adapter_pending",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(PACKAGE_CANDIDATES)} candidate artifact archives to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
