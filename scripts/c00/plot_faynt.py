#!/usr/bin/env python3
"""Plot matched Faynt latency, estimated rate, and cache overhead from saved CSVs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BANDS = ["1-32", "33-128", "129-256"]
LABELS = ["1–32", "33–128", "129–256"]
PATHS = {
    "full_latest": ("Full recompute", "#0072B2", "o"),
    "cached_latest": ("Cached step", "#D55E00", "s"),
}


def read_bands(run_dir):
    results = {}
    for filename, default_batch in (("timing_summary.csv", 1), ("batch8_summary.csv", 8)):
        path = run_dir / filename
        if filename == "batch8_summary.csv" and not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["mode"] in PATHS and row["repeat"] == "all" and row["context_group"] in BANDS:
                    batch_size = int(row.get("batch_size") or default_batch)
                    results.setdefault(batch_size, {})[row["mode"], row["context_group"]] = row
    expected = {(mode, band) for mode in PATHS for band in BANDS}
    if not results or any(rows.keys() != expected for rows in results.values()):
        raise ValueError("No complete timing bands found. Run the benchmark with timings enabled.")
    return results


def plot_results(results, hardware, output):
    fig, axes = plt.subplots(len(results), 3, figsize=(14, 3.8 * len(results)), sharex=True, squeeze=False)
    x = range(len(BANDS))

    for row_index, (batch, rows) in enumerate(sorted(results.items())):
        latency_ax, rate_ax, gap_ax = axes[row_index]
        means = {}

        for mode, (name, color, marker) in PATHS.items():
            points = [rows[mode, band] for band in BANDS]
            means[mode] = [float(point["mean_ms"]) for point in points]
            p50 = [float(point["p50_ms"]) for point in points]
            p95 = [float(point["p95_ms"]) for point in points]
            rate = [batch * 1000 / ms for ms in means[mode]]

            latency_ax.fill_between(x, p50, p95, color=color, alpha=0.14)
            latency_ax.plot(x, means[mode], color=color, marker=marker, label=name)
            rate_ax.plot(x, rate, color=color, marker=marker)

        gap = [
            100 * (cached / full - 1)
            for full, cached in zip(means["full_latest"], means["cached_latest"])
        ]
        gap_ax.bar(x, gap, color=["#D55E00" if g > 0 else "#009E73" for g in gap], alpha=0.8)
        gap_ax.axhline(0, color="0.35", linewidth=1)
        gap_ax.yaxis.set_major_formatter(PercentFormatter())
        gap_ax.set_ylim(min(0, min(gap)) - 4, max(0, max(gap)) + 10)
        for i, g in enumerate(gap):
            gap_ax.annotate(
                f"{g:+.1f}%", (i, g), xytext=(0, 4 if g >= 0 else -4),
                textcoords="offset points", ha="center",
                va="bottom" if g >= 0 else "top",
            )

        latency_ax.set_title(f"Batch {batch} · Mean batch latency")
        latency_ax.set_ylabel("Milliseconds per batch")
        rate_ax.set_title(f"Batch {batch} · Estimated throughput")
        rate_ax.set_ylabel("Decisions per second")
        gap_ax.set_title(f"Batch {batch} · Cache latency change")
        gap_ax.set_ylabel("Relative to full recompute")

        for ax in axes[row_index]:
            ax.set_xticks(list(x), LABELS)
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_xlabel("History length (frames)")
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)

        latency_ax.set_ylim(bottom=0)
        max_rate = batch * 1000 / min(min(series) for series in means.values())
        rate_ax.set_ylim(0, 1.10 * max_rate)

    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Faynt-10M-Expert · Full recompute v/s KV cached", fontsize=16, y=0.98)
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 0.88))

    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, help="Destination PNG")
    args = parser.parse_args()
    output = args.output or args.run_dir / "faynt_batch_context_comparison.png"
    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    plot_results(read_bands(args.run_dir), manifest["hardware"], output)
    print(output)


if __name__ == "__main__":
    main()
