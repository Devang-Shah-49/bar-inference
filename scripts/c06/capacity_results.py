"""Per-run summaries, capacity curves, recommended game counts and the overload timeline.

Recommendation rule: an arm supports N games at deadline D when, over its repeats pooled, at most 1%
of offered decisions miss D (late, replaced or never answered), no single repeat misses more than 3%,
and no reply differs from the game served alone or fails. The recommended maximum is the largest
tested N for which that N and every smaller one pass; the next tested N is where it first fails.
A run is flagged client-limited when the client sent 1% of its requests more than 10% of the primary
deadline late while using over half a CPU itself; its latencies then partly measure the load
generator. Late sends with an idle client are the server not reading fast enough, and count.
"""

import json
import os

os.environ["MPLBACKEND"] = (
    "Agg"  # Colab sets a notebook-only backend that other environments reject
)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from capacity_study import OVERLOAD_PHASES, TICK_NS  # noqa: E402

MAX_MISS_RATE = 0.01
MAX_REPEAT_MISS_RATE = 0.03
CLIENT_LAG_SHARE = 0.10
CLIENT_CPU_SHARE = 0.5
FRAMES_PER_MS = 30 / 1000


def condition_summary(frame, study):
    rows = frame[frame.measured]
    ok = rows[rows.status == "ok"]
    seconds = rows.tick.nunique() * TICK_NS / 1e9
    equal = ok.orders_equal.astype(bool) if len(ok) else pd.Series(dtype=bool)
    summary = {
        "offered": len(rows),
        "delivered": len(ok),
        "replaced": int((rows.status == "replaced").sum()),
        "unfinished": int((rows.status == "unfinished").sum()),
        "errors": int((rows.status == "error").sum()),
        "mismatches": int((~equal).sum()),
        "offered_per_s": len(rows) / seconds,
        "send_lag_p50_ms": float(rows.send_lag_ms.median()),
        "send_lag_p99_ms": float(np.percentile(rows.send_lag_ms, 99)),
    }
    # Late sends alone do not mean the client is the bottleneck: a server too busy to read the pipe
    # also blocks the client. Count a run only when the client was also busy on the CPU.
    wall_s = frame.offset_ms.max() / 1000 + TICK_NS / 1e9
    summary["client_cpu_share"] = float(frame.client_cpu_s.iloc[0] / wall_s)
    summary["client_limited"] = bool(
        summary["send_lag_p99_ms"] > CLIENT_LAG_SHARE * study.primary_deadline
        and summary["client_cpu_share"] > CLIENT_CPU_SHARE
    )
    summary["late_delivered"] = int((ok.latency_ms > study.primary_deadline).sum())
    for q in (50, 95, 99):
        summary[f"latency_p{q}_ms"] = (
            float(np.percentile(ok.latency_ms, q)) if len(ok) else np.nan
        )
    for deadline in study.deadlines:
        valid = int(((ok.latency_ms <= deadline) & equal).sum())
        summary[f"valid_per_s_{deadline:g}ms"] = valid / seconds
        summary[f"miss_rate_{deadline:g}ms"] = 1 - valid / max(1, len(rows))
    if len(ok):
        age = ok.transport_in_ms + ok.queue_ms
        summary.update(
            {
                "age_at_dispatch_p50_ms": float(age.median()),
                "age_at_dispatch_p99_ms": float(np.percentile(age, 99)),
                "age_at_order_p99_frames": float(
                    np.percentile(ok.latency_ms, 99) * FRAMES_PER_MS
                ),
                "transport_in_ms": ok.transport_in_ms.mean(),
                "queue_ms": ok.queue_ms.mean(),
                "prep_ms": ok.prep_ms.mean(),
                "model_ms": ok.model_ms.mean(),
                "decode_ms": ok.decode_ms.mean(),
                "reply_ms": (
                    ok.service_ms - ok.prep_ms - ok.model_ms - ok.decode_ms
                ).mean(),
                "transport_out_ms": ok.transport_out_ms.mean(),
                "batch_mean": ok.batch_size.mean(),
                "batch_max": int(ok.batch_size.max()),
                "cache_hit_rate": ok.tokens_cached.sum()
                / max(1, ok.tokens_cached.sum() + ok.tokens_computed.sum()),
            }
        )
    return summary


def load(study, suffix):
    paths = sorted((study.run_dir / "conditions").glob(f"*{suffix}"))
    paths = [
        p
        for p in paths
        if suffix != ".csv.gz" or not p.name.endswith(".batches.csv.gz")
    ]
    frames = [pd.read_csv(p) for p in paths]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def capacity_table(requests, study):
    keys = ["condition", "arm", "schedule", "cache", "games", "repeat"]
    rows = []
    for values, frame in requests.groupby(keys, sort=False):
        first = frame.iloc[0]
        rows.append(
            {
                **dict(zip(keys, values)),
                **condition_summary(frame, study),
                "peak_allocated_mib": first.peak_allocated_mib,
                "kv_mib": first.kv_mib,
                "server_cpu_s": first.server_cpu_s,
                "client_cpu_s": first.client_cpu_s,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["cache", "schedule", "arm", "games", "repeat"]
    )


def recommend(capacity, study):
    warm = capacity[(capacity.cache == "warm") & (capacity.schedule != "overload")]
    rows = []
    for (arm, schedule), frame in warm.groupby(["arm", "schedule"]):
        tested = sorted(frame.games.unique())
        for deadline in study.deadlines:
            miss = f"miss_rate_{deadline:g}ms"
            best, failed = 0, None
            for games in tested:
                runs = frame[frame.games == games]
                pooled = (runs[miss] * runs.offered).sum() / runs.offered.sum()
                passed = (
                    pooled <= MAX_MISS_RATE
                    and (runs[miss] <= MAX_REPEAT_MISS_RATE).all()
                    and (runs.mismatches == 0).all()
                    and (runs.errors == 0).all()
                )
                if not passed:
                    failed = games
                    break
                best = games
            rows.append(
                {
                    "arm": arm,
                    "schedule": schedule,
                    "deadline_ms": deadline,
                    "max_games": best,
                    "first_failing_games": failed,
                    "repeats": int(frame[frame.games == tested[0]].repeat.nunique()),
                    "client_limited_runs": int(frame.client_limited.sum()),
                }
            )
    return pd.DataFrame(rows)


def overload_timeline(requests, batches, study):
    frame = requests[
        requests.condition.str.startswith("overload") & requests.measured
    ].copy()
    if not len(frame):
        return pd.DataFrame(), pd.DataFrame()
    frame["second"] = (frame.offset_ms // 500) * 0.5
    deadline = study.primary_deadline
    frame["valid"] = (
        (frame.status == "ok")
        & (frame.latency_ms <= deadline)
        & frame.orders_equal.fillna(False).astype(bool)
    )
    timeline = (
        frame.groupby(["arm", "second"])
        .agg(
            offered=("game", "size"),
            valid=("valid", "sum"),
            replaced=("status", lambda s: int((s == "replaced").sum())),
            late=("latency_ms", lambda s: int((s > deadline).sum())),
            p99_ms=(
                "latency_ms",
                lambda s: float(np.nanpercentile(s, 99)) if s.notna().any() else np.nan,
            ),
        )
        .reset_index()
    )
    timeline["miss_rate"] = 1 - timeline.valid / timeline.offered
    over = batches[batches.condition.str.startswith("overload")].copy()
    if len(over):
        over["second"] = (over.dispatch_ms // 500) * 0.5
        grouped = over.groupby(["arm", "second"])
        queue = pd.concat(
            [
                grouped.backlog_after_pick.max().rename("backlog_max"),
                grouped.oldest_wait_ms.max().rename("oldest_wait_ms"),
            ],
            axis=1,
        )
        timeline = timeline.merge(queue.reset_index(), on=["arm", "second"], how="left")
    low, high, _ = OVERLOAD_PHASES
    drop = (low + high) * TICK_NS / 1e9
    rise = low * TICK_NS / 1e9
    summary = []
    games = frame.groupby("arm").games.first()
    for arm, rows in timeline.groupby("arm"):
        rows = rows.sort_values("second")
        before = rows[rows.second < rise]
        high_rows = rows[(rows.second >= rise) & (rows.second < drop)]
        after = rows[rows.second >= drop]
        # Recovered at the start of the first 2 s window after the drop that misses at most 1%,
        # with the queue back to its low-load size. Later one-off stalls show in miss_rate_after.
        window = after.rolling(4, min_periods=4).sum(numeric_only=True)
        rate = 1 - window.valid / window.offered
        backlog_low = before.backlog_max.max() if "backlog_max" in rows else 0
        calm = rate <= MAX_MISS_RATE
        if "backlog_max" in rows:
            calm = calm & (after.backlog_max.fillna(0) <= backlog_low)
        calm = calm.to_numpy()
        recovered = next(
            (
                after.second.iloc[i] - 1.5
                for i in range(len(after))
                if calm[i] and rate.notna().iloc[i]
            ),
            np.nan,
        )
        summary.append(
            {
                "arm": arm,
                "games_at_peak": int(games[arm]),
                "miss_rate_low_load": 1 - before.valid.sum() / before.offered.sum(),
                "miss_rate_high_load": 1
                - high_rows.valid.sum() / high_rows.offered.sum(),
                "miss_rate_after": 1 - after.valid.sum() / after.offered.sum(),
                "replaced_high_load": int(high_rows.replaced.sum()),
                "late_high_load": int(high_rows.late.sum()),
                "backlog_max": rows.get("backlog_max", pd.Series([np.nan])).max(),
                "oldest_wait_max_ms": rows.get(
                    "oldest_wait_ms", pd.Series([np.nan])
                ).max(),
                "recovery_s": (
                    max(0.0, recovered - drop) if recovered == recovered else np.nan
                ),
            }
        )
    return timeline, pd.DataFrame(summary)


def plot_capacity(capacity, study):
    warm = capacity[(capacity.cache == "warm") & (capacity.schedule != "overload")]
    schedules = [s for s in study.schedules if s in set(warm.schedule)]
    if not schedules:
        return
    fig, axes = plt.subplots(
        2, len(schedules), figsize=(4.2 * len(schedules), 6.4), squeeze=False
    )
    deadline = study.primary_deadline
    for column, schedule in enumerate(schedules):
        frame = warm[warm.schedule == schedule]
        for arm, rows in frame.groupby("arm"):
            grouped = rows.groupby("games")
            for row, metric in enumerate(
                ("latency_p99_ms", f"valid_per_s_{deadline:g}ms")
            ):
                mean, low, high = (
                    grouped[metric].mean(),
                    grouped[metric].min(),
                    grouped[metric].max(),
                )
                axes[row, column].errorbar(
                    mean.index,
                    mean,
                    yerr=[mean - low, high - mean],
                    marker="o",
                    capsize=2,
                    label=arm,
                )
        axes[0, column].axhline(deadline, color="grey", linestyle="--", linewidth=1)
        axes[0, column].set_yscale("log")
        axes[0, column].set_title(schedule)
        axes[0, column].set_ylabel("p99 latency, ms")
        offered = sorted(frame.games.unique())
        axes[1, column].plot(
            offered,
            [2 * g for g in offered],
            color="grey",
            linestyle=":",
            label="offered",
        )
        axes[1, column].set_ylabel(f"valid decisions/s ({deadline:g} ms)")
        for row in range(2):
            axes[row, column].set_xscale("log", base=2)
            axes[row, column].set_xlabel("games")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(study.run_dir / "capacity_curves.png", dpi=150)
    plt.close(fig)


def plot_overload(timeline, study):
    if not len(timeline):
        return
    arms = sorted(timeline.arm.unique())
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    for arm in arms:
        rows = timeline[timeline.arm == arm]
        axes[0].plot(rows.second, rows.miss_rate, label=arm)
        if "backlog_max" in rows:
            axes[1].plot(rows.second, rows.backlog_max, label=arm)
    low, high, _ = OVERLOAD_PHASES
    for axis in axes:
        for tick in (low, low + high):
            axis.axvline(
                tick * TICK_NS / 1e9, color="grey", linestyle="--", linewidth=1
            )
    axes[0].set_ylabel(f"missed {study.primary_deadline:g} ms")
    axes[1].set_ylabel("queued games")
    axes[1].set_xlabel("seconds (load rises, then falls, at the dashed lines)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(study.run_dir / "overload.png", dpi=150)
    plt.close(fig)


def summarize(study):
    requests = load(study, ".csv.gz")
    batches = load(study, ".batches.csv.gz")
    requests.to_csv(study.run_dir / "requests.csv.gz", index=False)
    batches.to_csv(study.run_dir / "batches.csv.gz", index=False)

    capacity = capacity_table(requests, study)
    capacity.to_csv(study.run_dir / "capacity.csv", index=False)
    recommendation = recommend(capacity, study)
    recommendation.to_csv(study.run_dir / "recommendation.csv", index=False)
    timeline, overload = overload_timeline(requests, batches, study)
    timeline.to_csv(study.run_dir / "overload_timeline.csv", index=False)
    overload.to_csv(study.run_dir / "overload.csv", index=False)
    plot_capacity(capacity, study)
    plot_overload(timeline, study)

    path = study.run_dir / "batching_check.csv"
    check = (
        pd.read_csv(path)
        if path.exists()
        else pd.DataFrame(
            {
                "orders_equal": [],
                "history_output_max_diff": [],
                "type_logit_max_diff": [],
            }
        )
    )
    completion = {
        "passed": bool(
            (capacity.mismatches == 0).all()
            and (capacity.errors == 0).all()
            and check.orders_equal.all()
        ),
        "batching_check_decisions": len(check),
        "batching_check_orders_different": int(
            (~check.orders_equal.astype(bool)).sum()
        ),
        "batching_check_history_max_diff": (
            float(check.history_output_max_diff.max()) if len(check) else None
        ),
        "batching_check_type_logit_max_diff": (
            float(check.type_logit_max_diff.max()) if len(check) else None
        ),
        "client_limited_runs": int(capacity.client_limited.sum()),
        "runs": len(capacity),
        "decisions_delivered": int(capacity.delivered.sum()),
        "decisions_different_from_alone": int(capacity.mismatches.sum()),
        "errors": int(capacity.errors.sum()),
    }
    study.save_json("completion.json", completion)

    primary = recommendation[recommendation.deadline_ms == study.primary_deadline]
    print(
        primary.pivot(index="arm", columns="schedule", values="max_games").to_string(),
        flush=True,
    )
    print(json.dumps(completion), flush=True)
