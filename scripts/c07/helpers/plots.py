"""Plot and summarize the measured precision comparisons."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_results(output):
    plot_tail_latency(output)
    plot_memory(output)
    plot_action_agreement(output)
    if (output / "quality_summary.csv").exists() and (output / "latency_summary.csv").exists():
        native = pd.read_csv(output / "quality_summary.csv").assign(backend="eager")
        graphs = output / "graph_quality_summary.csv"
        graph = pd.read_csv(graphs).assign(backend="graph") if graphs.exists() else pd.DataFrame()
        quality = pd.concat([native, graph], ignore_index=True)
        timing = pd.read_csv(output / "latency_summary.csv")
        timing = timing[timing.experiment.isin(["timing", "graph"])].copy()
        timing["backend"] = timing.experiment.map({"timing": "eager", "graph": "graph"})
        joined = timing.merge(quality, on=["precision", "history", "backend"])
        plot_frontier(joined, output, "quality_latency")


def plot_frontier(joined, output, name):
    if joined.empty:
        return
    modes = [
        "fp32",
        "fp16_safe",
        "int8_weight",
        "int8_weight_history",
        "int8_dynamic",
        "int8_dynamic_history",
        "int8_weight_fp16",
    ]
    labels = [
        "FP32",
        "FP16 autocast",
        "INT8 weights",
        "INT8 weights, history",
        "INT8 dynamic",
        "INT8 dynamic, history",
        "INT8 weights + autocast",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for history, ax in zip((1, 8), axes):
        for index, mode in enumerate(modes):
            group = joined[(joined.history == history) & (joined.precision == mode)]
            for _, row in group.iterrows():
                ax.scatter(
                    row.mean_ms,
                    100 * row.order_agreement,
                    color=f"C{index}",
                    marker="s" if row.backend == "graph" else "o",
                    s=45,
                )
        ax.set(
            xscale="log",
            xlabel="Mean decision latency (ms, log scale)",
            title=f"Trained H={history}",
        )
        ax.set_xticks([6, 10, 20, 40, 80], [6, 10, 20, 40, 80])
        ax.set_ylim(97.5, 100.2)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Greedy action agreement with FP32 (%)")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="", color=f"C{i}", label=label)
        for i, label in enumerate(labels)
    ]
    handles.extend(
        [
            Line2D([], [], marker="o", linestyle="", color="grey", label="Native eager"),
            Line2D([], [], marker="s", linestyle="", color="grey", label="Optimized graph path"),
        ]
    )
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(output / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    joined.to_csv(output / (name + ".csv"), index=False)




def plot_tail_latency(output):
    timing = pd.read_csv(output / "latency_summary.csv")
    labels = {
        "fp32": "FP32", "fp16_safe": "FP16 autocast",
        "int8_weight": "INT8 weights", "int8_weight_history": "INT8 history weights",
        "int8_dynamic": "Dynamic INT8", "int8_dynamic_history": "Dynamic INT8 history",
        "int8_weight_fp16": "INT8 weights + autocast",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for history, ax in zip((1, 8), axes):
        rows = timing[(timing.history == history) & timing.experiment.isin(["timing", "graph"])]
        for experiment, label, marker in [("timing", "Eager", "o"), ("graph", "Optimized graphs", "s")]:
            group = rows[rows.experiment == experiment].set_index("precision").reindex(labels)
            ax.scatter(group.p99_ms, range(len(labels)), label=label, marker=marker)
        ax.axvline(100, color="gray", linestyle="--", label="100 ms service budget")
        ax.set(title=f"Trained H={history}", xlabel="p99 whole-decision latency (ms)", xscale="log")
        ax.set_yticks(range(len(labels)), labels.values())
        ax.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "tail_latency.png", dpi=150)
    plt.close(fig)


def plot_memory(output):
    quality = pd.read_csv(output / "quality_summary.csv")
    memory = pd.read_csv(output / "memory_peaks.csv")
    modes = ["fp32", "fp16_safe", "int8_weight", "int8_weight_history", "int8_dynamic", "int8_dynamic_history", "int8_weight_fp16"]
    labels = ["FP32", "FP16 autocast", "INT8 weights", "INT8 history weights", "Dynamic INT8", "Dynamic INT8 history", "INT8 weights + autocast"]
    state = quality[quality.history == 8].set_index("precision").reindex(modes)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    axes[0].barh(range(len(modes)), state.weight_mib)
    axes[0].set(xlabel="Serialized state (MiB)", title="H=8 model storage")
    for experiment, label, offset in [("timing", "Eager", -0.18), ("graph", "Optimized graphs", 0.18)]:
        rows = memory[(memory.history == 8) & (memory.experiment == experiment)].set_index("precision").reindex(modes)
        axes[1].barh([i + offset for i in range(len(modes))], rows.peak_allocated_mib, height=0.35, label=label)
    axes[1].set(xlabel="Peak allocated CUDA memory (MiB)", title="H=8 runtime allocation")
    axes[0].set_yticks(range(len(modes)), labels)
    axes[0].invert_yaxis()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "memory_comparison.png", dpi=150)
    plt.close(fig)


def plot_action_agreement(output):
    quality = pd.read_csv(output / "quality_summary.csv")
    modes = ["fp32", "fp16_safe", "int8_weight", "int8_weight_history", "int8_dynamic", "int8_dynamic_history", "int8_weight_fp16"]
    labels = ["FP32", "FP16 autocast", "INT8 weights", "INT8 history weights", "Dynamic INT8", "Dynamic INT8 history", "INT8 weights + autocast"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for history, ax in zip((1, 8), axes):
        rows = quality[quality.history == history].set_index("precision").reindex(modes)
        for column, label, marker in [("order_agreement", "Recorded feedback", "o"), ("greedy_agreement", "Own greedy feedback", "s"), ("sampled_agreement", "Own sampled feedback", "^")]:
            ax.scatter(100 * rows[column], range(len(modes)), label=label, marker=marker)
        ax.set(title=f"Trained H={history}", xlabel="Complete-action agreement with FP32 (%)", xlim=(70, 101))
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(range(len(modes)), labels)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(output / "action_agreement.png", dpi=150)
    plt.close(fig)
