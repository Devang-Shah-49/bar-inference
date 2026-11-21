#!/usr/bin/env python3
"""Plot Faynt latency, estimated throughput, memory, and synchronization counts."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_results(run_dir, hardware):
    summary = pd.read_csv(run_dir / "timing_summary.csv")
    memory_table = pd.read_csv(run_dir / "matched_memory.csv")
    variants = ("full_recompute", "cached_native", "cached_gather")
    matched = summary[summary["variant"].isin(variants)]
    batches = sorted(matched["batch_size"].unique())
    workloads = list(matched["workload"].unique())
    bands = (("all", 1, 256), ("1-32", 1, 32), ("33-128", 33, 128), ("129-256", 129, 256))
    profile_path = run_dir / "profile_summary.csv"
    profile_rows = pd.read_csv(profile_path).to_dict("records") if profile_path.is_file() else []
    profile_workload = "expanded" if "expanded" in workloads else workloads[0]
    colors = {"full_recompute": "#0072B2", "cached_native": "#D55E00", "cached_gather": "#009E73"}
    labels = {"full_recompute": "Full recompute", "cached_native": "Native cache", "cached_gather": "Batched gather"}
    for workload in workloads:
        fig, axes = plt.subplots(len(batches), 3, figsize=(14, 3.8 * len(batches)), squeeze=False)
        for row, batch in enumerate(batches):
            data = summary[(summary["workload"] == workload) & (summary["batch_size"] == batch)
                           & (summary["repeat"] == "all") & (summary["context_band"] != "all")]
            x = np.arange(3)
            for variant in variants:
                points = data[data["variant"] == variant].set_index("context_band").loc[[b[0] for b in bands[1:]]]
                axes[row, 0].plot(x, points["mean_ms"], marker="o", color=colors[variant], label=labels[variant])
                axes[row, 0].fill_between(x, points["p50_ms"].to_numpy(), points["p95_ms"].to_numpy(),
                                        color=colors[variant], alpha=0.12)
                axes[row, 1].plot(x, points["estimated_decisions_per_s"], marker="o", color=colors[variant])
            peaks = memory_table[(memory_table["workload"] == workload) & (memory_table["batch_size"] == batch)]
            allocated = peaks.groupby("variant")["peak_allocated_bytes"].max().reindex(variants).astype(float) / 2**20
            axes[row, 2].bar(x, allocated, color=[colors[v] for v in variants])
            axes[row, 2].set_xticks(x, ["Full", "Native cache", "Batched gather"])
            for col in (0, 1):
                axes[row, col].set_xticks(x, ["1–32", "33–128", "129–256"])
                axes[row, col].set_xlabel("History length (frames)")
            for col, (title, unit) in enumerate((
                ("Mean batch latency", "ms per batch"), ("Estimated throughput", "decisions/s"),
                ("Peak CUDA allocation", "MiB"))):
                axes[row, col].set_title(f"Batch {batch} · {title}")
                axes[row, col].set_ylabel(unit)
                axes[row, col].set_ylim(bottom=0)
                axes[row, col].grid(axis="y", alpha=0.25)
                axes[row, col].set_axisbelow(True)
        fig.suptitle(f"Faynt FP32 · {workload} workload · {hardware}", fontsize=15)
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=3, frameon=False)
        fig.text(0.5, 0.02, "Shading spans p50–p95. Memory is the maximum across repeats; CPU runs have no CUDA memory measurement.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.06, 1, 0.90))
        fig.savefig(run_dir / f"results_{workload}.png", dpi=180)
        plt.close(fig)

    if profile_rows:
        prof_table = pd.DataFrame(profile_rows)
        fig, axes = plt.subplots(1, len(batches), figsize=(6 * len(batches), 4), squeeze=False)
        for col, batch in enumerate(batches):
            data = prof_table[(prof_table["workload"] == profile_workload) & (prof_table["batch_size"] == batch)]
            for variant in variants:
                points = data[data["variant"] == variant].sort_values("context_frames")
                axes[0, col].plot(points["context_frames"], points["cudaStreamSynchronize_per_call"],
                                  marker="o", color=colors[variant], label=labels[variant])
            axes[0, col].set_title(f"Batch {batch} · {profile_workload.capitalize()} workload")
            axes[0, col].set_xlabel("History length (frames)")
            axes[0, col].set_ylabel("CUDA stream synchronizations per profiled call")
            axes[0, col].set_ylim(bottom=0)
            axes[0, col].grid(alpha=0.25)
        axes[0, 0].legend()
        fig.tight_layout()
        fig.savefig(run_dir / "profile_sync_counts.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    plot_results(args.run_dir, manifest["hardware"])
    print(args.run_dir)


if __name__ == "__main__":
    main()
