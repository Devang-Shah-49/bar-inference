"""Run the recorded BAR snapshot and temporal inference study."""

import argparse
import traceback
from pathlib import Path
from bar_study import Study, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, required=True, help="Extracted c01-inputs directory"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--devices", nargs="+", choices=["cpu", "cuda:0"], default=["cuda:0", "cpu"]
    )
    parser.add_argument("--warmup", dest="warmup", type=int, default=20)
    parser.add_argument("--measured", dest="measured", type=int, default=100)
    parser.add_argument("--repeats", dest="repeats", type=int, default=3)
    parser.add_argument("--cpu-threads", dest="cpu_threads", type=int, default=1)
    parser.add_argument("--deadline-ms", dest="deadline_ms", type=float, default=100)
    parser.add_argument("--profile", dest="run_profiler", action="store_true")

    args = parser.parse_args()

    study = Study(args)
    from bar_checks import run_checks
    from bar_measure import run_measurements, measure_order_batches
    from bar_results import summarize
    from bar_profile import capture_profiles

    try:
        prepare(study)
        run_checks(study)
        run_measurements(study)
        measure_order_batches(study)
        summarize(study)
        if study.run_profiler:
            capture_profiles(study)

        completion = {
            "steady_decisions": len(study.steady),
            "warmup_decisions": len(study.timings) - len(study.steady),
            "native_check_rows": len(study.check_rows),
            "event_replay_head_checks": len(study.event_checks),
            "controlled_batch_samples": len(study.batch_rows),
            "deadline_misses": int(study.steady.deadline_miss.sum()),
        }

        study.save_json("completion.json", completion)
        study.archive_results()
        print("Finished:", study.run_dir, flush=True)
    except Exception:
        (study.run_dir / "failure.txt").write_text(traceback.format_exc())
        study.archive_results()
        raise


if __name__ == "__main__":
    main()
