"""Aggregate a C08 recording-executor run without changing the raw traces.

"""
# TODO (no external input needed): run this script on a completed recording
# output directory to produce all_timings.csv, candidate_summary.csv,
# phase_summary.csv, repeat_summary.csv, action_agreement.csv, and report.md.
# It reads run_manifest.json from the run directory, so recording.py must be
# executed first.


from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_orders(path: Path) -> dict[int, object]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return {int(row["frame"]): row["orders"] for row in map(json.loads, stream)}


def summarize(run_dir: Path) -> None:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    raw_rows = []
    order_pairs = defaultdict(dict)

    for stage in manifest["stages"]:
        if stage["returncode"] != 0:
            continue
        stage_path = Path(stage["name"])
        candidate, recording, phase, repeat = stage_path.parts
        repeat_number = int(repeat.removeprefix("repeat_"))
        case_dir = run_dir / stage_path
        timing_path = case_dir / "timings.csv"
        if timing_path.exists():
            with timing_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if int(row["index"]) < 0:
                        continue
                    raw_rows.append(
                        {
                            **row,
                            "candidate": candidate,
                            "recording": recording,
                            "phase": phase,
                            "repeat": repeat_number,
                            "history": manifest["history"],
                            "timing_boundary": "recording_executor",
                        }
                    )
        order_path = case_dir / "orders.jsonl.gz"
        if order_path.exists():
            order_pairs[(recording, phase, repeat_number)][candidate] = read_orders(order_path)

    raw_fields = (
        list(raw_rows[0])
        if raw_rows
        else ["candidate", "recording", "phase", "repeat", "history", "timing_boundary"]
    )
    write_csv(run_dir / "all_timings.csv", raw_rows, raw_fields)

    grouped = defaultdict(list)
    by_phase = defaultdict(list)
    by_repeat = defaultdict(list)
    for row in raw_rows:
        latency = float(row["response_ms"])
        grouped[row["candidate"]].append(latency)
        by_phase[(row["candidate"], row["recording"], row["phase"])].append(latency)
        by_repeat[(row["candidate"], int(row["repeat"]))].append(latency)

    def stats(label: dict, values: list[float]) -> dict:
        return {
            **label,
            "calls": len(values),
            "mean_ms": fmean(values) if values else math.nan,
            "p50_ms": quantile(values, 0.50),
            "p95_ms": quantile(values, 0.95),
            "p99_ms": quantile(values, 0.99),
            "max_ms": max(values) if values else math.nan,
            "deadline_misses_over_100ms": sum(value > 100 for value in values),
        }

    summary = [stats({"candidate": candidate}, values) for candidate, values in sorted(grouped.items())]
    phase_summary = [
        stats(dict(zip(("candidate", "recording", "phase"), key)), values)
        for key, values in sorted(by_phase.items())
    ]
    repeat_summary = [
        stats(dict(zip(("candidate", "repeat"), key)), values)
        for key, values in sorted(by_repeat.items())
    ]
    summary_fields = [
        "candidate", "calls", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms",
        "deadline_misses_over_100ms",
    ]
    write_csv(run_dir / "candidate_summary.csv", summary, summary_fields)
    write_csv(
        run_dir / "phase_summary.csv",
        phase_summary,
        ["candidate", "recording", "phase", *summary_fields[1:]],
    )
    write_csv(
        run_dir / "repeat_summary.csv",
        repeat_summary,
        ["candidate", "repeat", *summary_fields[1:]],
    )

    comparisons = []
    for (recording, phase, repeat), candidates in sorted(order_pairs.items()):
        reference = candidates.get("reference_fp32_eager")
        exact = candidates.get("exact_fp32_cuda_graph_decoder")
        if reference is None or exact is None:
            continue
        common_frames = sorted(set(reference) & set(exact))
        comparisons.append(
            {
                "recording": recording,
                "phase": phase,
                "repeat": repeat,
                "reference_frames": len(reference),
                "candidate_frames": len(exact),
                "compared_frames": len(common_frames),
                "orders_equal": sum(reference[frame] == exact[frame] for frame in common_frames),
                "agreement_rate": (
                    sum(reference[frame] == exact[frame] for frame in common_frames)
                    / len(common_frames)
                    if common_frames
                    else math.nan
                ),
                "frames_missing_from_candidate": len(set(reference) - set(exact)),
                "frames_missing_from_reference": len(set(exact) - set(reference)),
            }
        )
    write_csv(
        run_dir / "action_agreement.csv",
        comparisons,
        [
            "recording", "phase", "repeat", "reference_frames", "candidate_frames",
            "compared_frames", "orders_equal", "agreement_rate", "frames_missing_from_candidate",
            "frames_missing_from_reference",
        ],
    )

    lines = [
        "# C08 recording-executor comparison",
        "",
        f"History: H={manifest['history']}. Device: {manifest['device']}.",
        "Timing boundary: recording executor through serialized local orders; excludes live engine communication and order application.",
        "",
        "## Candidate summary",
        "",
        "| Candidate | Calls | Mean ms | p50 ms | p95 ms | p99 ms | Max ms | >100 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['candidate']} | {row['calls']} | {row['mean_ms']:.2f} | {row['p50_ms']:.2f} | "
            f"{row['p95_ms']:.2f} | {row['p99_ms']:.2f} | {row['max_ms']:.2f} | "
            f"{row['deadline_misses_over_100ms']} |"
        )
    lines.extend(
        [
            "",
            "## Action equality",
            "",
            "See `action_agreement.csv` for frame counts and exact decoded-order agreement by recording, phase, and repeat.",
            "",
        ]
    )
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.run_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
