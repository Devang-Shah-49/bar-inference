"""Copy the completed C06 100 ms capacity recommendations into C08 evidence.

"""


# TODO (needs additional input): C06's run_config.json omits checkpoint_hash, so
# C06 capacity counts (16/64/16 games for dynamic_w10 at 100 ms) cannot yet be
# attributed to a specific packaged ZIP without Team B confirming checkpoint
# identity. Verify checkpoint lineage before treating C06 counts as measurements
# of these exact packages.


from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rows_for(root: Path, engine: str) -> list[dict]:
    config = read_json(root / "run_config.json")
    completion = read_json(root / "completion.json")
    rows = []
    with (root / "recommendation.csv").open(newline="", encoding="utf-8") as stream:
        for recommendation in csv.DictReader(stream):
            if float(recommendation["deadline_ms"]) != 100:
                continue
            rows.append(
                {
                    "engine": engine,
                    "arm": recommendation["arm"],
                    "schedule": recommendation["schedule"],
                    "deadline_ms": recommendation["deadline_ms"],
                    "max_games": recommendation["max_games"],
                    "first_failing_games": recommendation["first_failing_games"],
                    "repeats": recommendation["repeats"],
                    "client_limited_runs": recommendation["client_limited_runs"],
                    "history": config["history_window"],
                    "parameters": config["parameters"],
                    "checkpoint": config["checkpoint"],
                    "checkpoint_sha256": config.get("checkpoint_sha256"),
                    "repo_commit": config.get("repo_commit"),
                    "python": config["python"],
                    "torch": config["torch"],
                    "gpu": config["gpu"],
                    "precision": config["precision"],
                    "run_passed": completion["passed"],
                    "decisions_delivered": completion["decisions_delivered"],
                    "decisions_different_from_alone": completion[
                        "decisions_different_from_alone"
                    ],
                    "evidence_dir": str(root.relative_to(ROOT)).replace("\\", "/"),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evidence" / "c08" / "c06_capacity_summary.csv",
    )
    args = parser.parse_args()
    evidence = ROOT / "evidence" / "c06"
    rows = rows_for(evidence, "native") + rows_for(evidence / "vllm", "vllm")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} C06 capacity rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
