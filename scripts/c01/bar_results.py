"""Save timing summaries and plot latency and service stages."""

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bar_reference import STAGES


def summarize(study):
    study.timings = pd.read_csv(study.run_dir / "timings.csv")
    study.memory = pd.read_csv(study.run_dir / "memory.csv")
    GROUP = ["model", "architecture", "weight_status", "history", "device", "phase"]
    summary_rows = []
    stage_rows = []

    for scope, group_columns in [
        ("per_recording", GROUP + ["replay"]),
        ("pooled_recordings", GROUP),
    ]:
        for keys, group in study.timings.groupby(
            group_columns + ["sample_phase"], sort=False
        ):
            labels = dict(zip(group_columns + ["sample_phase"], keys))
            for repeat_label, part in [("all", group)] + list(group.groupby("repeat")):
                elapsed = sum(
                    (
                        (g.executor_received_ns.max() - g.due_ns.min()) / 1000000000.0
                        for (_, g) in part.groupby(["replay", "repeat"])
                    )
                )
                values = part.end_to_end_ms
                summary_rows.append(
                    {
                        **labels,
                        "scope": scope,
                        "repeat": repeat_label,
                        "samples": len(part),
                        "unique_recorded_observations": len(
                            part[["replay", "source_frame"]].drop_duplicates()
                        ),
                        "mean_ms": values.mean(),
                        **{f"p{q}_ms": values.quantile(q / 100) for q in (50, 95, 99)},
                        "max_ms": values.max(),
                        "mean_service_ms": part.service_ms.mean(),
                        "paced_completed_per_s": len(part) / elapsed,
                        "deadline_misses": int(part.deadline_miss.sum()),
                        "deadline_miss_fraction": part.deadline_miss.mean(),
                        "max_queue_ms": part.queue_wait_ms.max(),
                        "max_backlog": int(part.backlog_at_start.max()),
                        "mean_recipients": part.recipients.mean(),
                        "max_recipients": part.recipients.max(),
                        "max_cache_tokens": int(part.cache_tokens.max()),
                        "mean_history_observations": part.history_observations.mean(),
                        "mean_committed_feedback_orders": part.committed_feedback_orders.mean(),
                    }
                )

            for stage in STAGES:
                values = group[stage]
                stage_rows.append(
                    {
                        **labels,
                        "scope": scope,
                        "stage": stage,
                        "unique_recorded_observations": len(
                            group[["replay", "source_frame"]].drop_duplicates()
                        ),
                        "mean_ms": values.mean(),
                        **{f"p{q}_ms": values.quantile(q / 100) for q in (50, 95, 99)},
                    }
                )

    summary = pd.DataFrame(summary_rows)
    stages = pd.DataFrame(stage_rows)
    summary.to_csv(study.run_dir / "summary.csv", index=False)
    stages.to_csv(study.run_dir / "stage_summary.csv", index=False)

    study.steady = study.timings[study.timings.sample_phase == "steady"]
    coverage = (
        study.steady.groupby(GROUP + ["replay", "command_name"])
        .agg(
            decisions=("source_frame", "size"),
            mean_recipients=("recipients", "mean"),
            max_recipients=("recipients", "max"),
            requested_feedback=("requested_feedback_orders", "sum"),
            committed_feedback=("committed_feedback_orders", "sum"),
            skipped_feedback=("skipped_feedback_orders", "sum"),
            dropped_feedback_recipients=("feedback_recipients_dropped", "sum"),
        )
        .reset_index()
    )
    coverage.to_csv(study.run_dir / "action_coverage.csv", index=False)

    headlines = summary[
        (summary.scope == "pooled_recordings")
        & (summary["repeat"] == "all")
        & (summary.sample_phase == "steady")
    ]

    memory_summary = (
        study.memory.groupby(GROUP)
        .agg(
            peak_allocated_mib=("steady_peak_allocated_mib", "max"),
            peak_reserved_mib=("steady_peak_reserved_mib", "max"),
            persistent_kv_mib=("max_persistent_kv_mib", "max"),
            sampled_host_peak_mib=("sampled_host_peak_mib", "max"),
            cold_prefill_mean_ms=("cold_prefill_ms", "mean"),
        )
        .reset_index()
    )
    memory_summary.to_csv(study.run_dir / "memory_summary.csv", index=False)

    plot_latency(study, headlines)
    plot_stages(study, stages)
    study.archive_results()


def plot_latency(study, summary):
    for family in ("random_temporal", "trained_temporal", "trained_snapshot"):
        group = summary[summary.model.str.startswith(family)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))

        for (device, phase), part in group.groupby(["device", "phase"]):
            part = part.sort_values("history")
            for axis, metric in zip(axes, ("mean_ms", "p99_ms")):
                axis.plot(part.history, part[metric], "o-", label=f"{device}/{phase}")

        for axis, title in zip(axes, ("Mean", "p99")):
            axis.axhline(study.deadline_ms, ls="--", label="Deadline")
            axis.set(
                xlabel="History (observations)",
                ylabel="End-to-end latency (ms)",
                title=title,
            )
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
            axis.set_xticks(
                sorted(group.history.unique()), labels=sorted(group.history.unique())
            )
            axis.legend()

        fig.suptitle(family.replace("_", " "))
        fig.tight_layout()
        fig.savefig(study.run_dir / f"{family}_latency.png")
        plt.close(fig)


def plot_stages(study, stages):
    group = stages[
        (stages.scope == "pooled_recordings")
        & (stages.sample_phase == "steady")
        & (stages.model == "trained_temporal_h8")
    ]
    table = group.pivot(index=["device", "phase"], columns="stage", values="mean_ms")
    table = table[list(STAGES)]
    axis = table.plot.bar(stacked=True, figsize=(10, 5), rot=0)
    axis.set(
        xlabel="Device / game phase",
        ylabel="Mean service time (ms)",
        title="Trained temporal H=8",
    )
    axis.figure.tight_layout()
    axis.figure.savefig(study.run_dir / "trained_h8_stages.png")
    plt.close(axis.figure)
