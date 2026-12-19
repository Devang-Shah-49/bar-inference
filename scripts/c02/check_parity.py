"""Check that the served BAR policy makes the same decisions as the training model."""

import argparse
import traceback
from pathlib import Path
from parity_study import Study, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, required=True, help="Extracted c01-inputs directory"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=None,
        help="Existing fixtures directory. Without it, fixtures are built in the output directory",
    )
    parser.add_argument(
        "--backend",
        choices=["stream", "reference", "vllm", "vllm_stream"],
        default="stream",
        help="vllm, vllm_stream: the C03 backends (scripts/c03/vllm_backend.py); need the vLLM runtime",
    )
    parser.add_argument(
        "--devices", nargs="+", choices=["cpu", "cuda:0"], default=["cpu", "cuda:0"]
    )
    parser.add_argument("--cpu-threads", dest="cpu_threads", type=int, default=4)
    parser.add_argument("--skip-controls", dest="controls", action="store_false")

    args = parser.parse_args()

    study = Study(args)
    engine_stats = None
    if args.backend.startswith("vllm"):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "c03"))
        import parity_reference
        import vllm_backend

        vllm_backend.register(parity_reference.BACKENDS)
        engine_stats = vllm_backend.engine_stats
    from parity_fixtures import build_fixtures
    from parity_checks import run_parity, run_controls
    from parity_service import run_service_checks
    from parity_results import summarize

    try:
        prepare(study)
        if study.build:
            build_fixtures(study)
        run_parity(study)
        if study.run_controls:
            run_controls(study)
        run_service_checks(study)
        summarize(study)

        passed = (
            all(row["passed"] for row in study.parity_summary)
            and all(row["passed"] for row in study.service_rows)
            and (not study.run_controls or bool(study.controls.caught.all()))
        )
        completion = {
            "passed": passed,
            "decisions_compared": len(study.parity_rows),
            "cases_failed": sum(not row["passed"] for row in study.parity_summary),
            "controls_caught": (
                int(study.controls.caught.sum()) if study.run_controls else None
            ),
            "service_checks_failed": sum(
                not row["passed"] for row in study.service_rows
            ),
        }

        if engine_stats is not None:
            study.save_json("vllm_engines.json", engine_stats())
        study.save_json("completion.json", completion)
        study.archive_results()
        print("Finished:", study.run_dir, "PASSED" if passed else "FAILED", flush=True)
        raise SystemExit(0 if passed else 1)
    except Exception:
        (study.run_dir / "failure.txt").write_text(traceback.format_exc())
        study.archive_results()
        raise


if __name__ == "__main__":
    main()
