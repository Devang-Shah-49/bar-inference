"""Summarize raw C07 quality, latency, memory and feedback measurements."""

import json
from pathlib import Path

import pandas as pd


def read(path):
    return json.loads(path.read_text())


def feedback_summary(output, history, mode, group="feedback"):
    reference = output / f"{group}/fp32/h{history}/orders.json"
    candidate = output / f"{group}/{mode}/h{history}/orders.json"
    if not reference.exists() or not candidate.exists():
        return {"greedy_agreement": 0.0, "sampled_agreement": 0.0}
    a, b = read(reference), read(candidate)
    result = {}
    for kind in ("greedy", "sampled"):
        pairs = [(x, y) for key in a if key.endswith("/" + kind) for x, y in zip(a[key], b[key])]
        result[kind + "_agreement"] = sum(x == y for x, y in pairs) / len(pairs)
    return result


def latency(rows):
    return {
        "calls": len(rows),
        "mean_ms": rows.wall_ms.mean(),
        "p50_ms": rows.wall_ms.quantile(0.5),
        "p95_ms": rows.wall_ms.quantile(0.95),
        "p99_ms": rows.wall_ms.quantile(0.99),
        "max_ms": rows.wall_ms.max(),
        "response_p99_ms": rows.response_ms.quantile(0.99),
        "deadline_misses": int((rows.response_ms > 100).sum()),
        "estimated_decisions_s": 1000 / rows.wall_ms.mean(),
    }


def collect(output, inputs=None):
    """Aggregate the saved measurements by experiment family."""
    summaries = collect_timings(output)
    collect_quality(output)
    collect_graph_quality(output)
    collect_paired_latency(output, summaries)
    collect_load(output)
    collect_operators(output)
    from helpers.profiling import summarize_profiles, summarize_startup

    summarize_profiles(output)
    summarize_startup(output)
    if inputs is not None:
        from helpers.feedback import summarize_feedback, saved_head_checks

        summarize_feedback(output, inputs)
        saved_head_checks(output)




def collect_timings(output):
    """Summarize measured latency and peak memory by workload."""
    timings, memories, summaries = [], [], []
    for group in ("screen", "timing", "graph", "paced"):
        for path in sorted((output / group).glob("*/*/timings.csv")):
            if read(path.parent / "stage.json")["returncode"] != 0:
                continue
            mode = path.parent.parent.name
            rows = pd.read_csv(path)
            rows["precision"] = mode
            rows["experiment"] = group
            timings.append(rows)
            memory = read(path.parent / "memory.json")
            memories.append(
                {
                    **memory,
                    "precision": mode,
                    "experiment": group,
                    "case": str(path.parent.relative_to(output)),
                }
            )
    if timings:
        all_rows = pd.concat(timings, ignore_index=True)
        all_rows.to_csv(output / "all_timings.csv", index=False)
        measured = all_rows[all_rows["index"] >= 0]
        keys = ["experiment", "precision", "history"]
        for key, rows in measured.groupby(keys):
            summaries.append(dict(zip(keys, key), **latency(rows)))
        pd.DataFrame(summaries).to_csv(output / "latency_summary.csv", index=False)
        phases = []
        for key, rows in measured.groupby(keys + ["phase"]):
            phases.append(dict(zip(keys + ["phase"], key), **latency(rows)))
        pd.DataFrame(phases).to_csv(output / "phase_summary.csv", index=False)
        repeats = []
        for key, rows in measured.groupby(keys + ["repeat"]):
            repeats.append(dict(zip(keys + ["repeat"], key), **latency(rows)))
        pd.DataFrame(repeats).to_csv(output / "repeat_summary.csv", index=False)
        pd.DataFrame(memories).to_csv(output / "memory_summary.csv", index=False)
    if memories:
        memory = pd.DataFrame(memories)
        keys = ["experiment", "precision", "history"]
        columns = ["peak_allocated_mib", "peak_reserved_mib", "persistent_kv_mib"]
        memory.groupby(keys)[columns].max().reset_index().to_csv(
            output / "memory_peaks.csv", index=False
        )
    return summaries


def collect_quality(output):
    """Aggregate action agreement, head losses and quantized coverage."""
    coverage = []
    quality, slices, heads, differences, changes = [], [], [], [], []
    for path in sorted((output / "quality").glob("*/h*/orders.csv")):
        mode, history = path.parent.parent.name, int(path.parent.name[1:])
        rows = pd.read_csv(path)
        settings = {"precision": mode, "history": history}
        summary = read(path.parent / "summary.json")
        summary.update(settings, **feedback_summary(output, history, mode))
        summary.update(
            read(path.parent / "model.json") if (path.parent / "model.json").exists() else {}
        )
        summary["weight_mib"] = summary.get("weight_state_bytes", 0) / 2**20
        quality.append(summary)
        modules = (
            read(path.parent / "modules.json") if (path.parent / "modules.json").exists() else []
        )
        coverage.append(
            {
                **settings,
                "linear_layers": len(modules),
                "quantized_linear_layers": sum("Int8" in m["weight_class"] for m in modules),
                "linear_parameters": sum(m["parameters"] for m in modules),
                "quantized_parameters": sum(
                    m["parameters"] for m in modules if "Int8" in m["weight_class"]
                ),
            }
        )
        for column in (
            "type_changed",
            "recipients_changed",
            "target_changed",
            "options_changed",
            "parameters_changed",
        ):
            if column in rows:
                changes.append(
                    {
                        **settings,
                        "change": column,
                        "orders": len(rows),
                        "changed": int(rows[column].sum()),
                        "rate": rows[column].mean(),
                    }
                )
        for column in ("phase", "units", "visibility", "family"):
            for value, group in rows.groupby(column):
                slices.append(
                    {
                        **settings,
                        "slice": column,
                        "value": value,
                        "orders": len(group),
                        "mean_nll": group.nll_total.mean(),
                        "order_agreement": group.order_agreement.mean(),
                        "type_accuracy": group.type_correct.mean(),
                        "reject_rate": group.rejected.mean(),
                    }
                )
        for column in rows.columns:
            if column.startswith("nll_") and column != "nll_total":
                values = rows[column].dropna()
                heads.append(
                    {
                        **settings,
                        "field": column[4:],
                        "orders": len(values),
                        "mean_nll": values.mean(),
                    }
                )
        errors = pd.read_csv(path.parent / "head_errors.csv")
        for field, group in errors.groupby("field"):
            differences.append(
                {
                    **settings,
                    "field": field,
                    "orders": len(group),
                    "mean_kl": group.kl.mean(),
                    "max_abs_logit_diff": group.max_abs.max(),
                    "top1_agreement": group.top1_agreement.mean(),
                }
            )
    for name, rows in [
        ("quantization_coverage", coverage),
        ("quality_summary", quality),
        ("quality_slices", slices),
        ("head_nll", heads),
        ("head_divergence", differences),
        ("changed_parameters", changes),
    ]:
        if rows:
            pd.DataFrame(rows).to_csv(output / (name + ".csv"), index=False)


def collect_graph_quality(output):
    """Summarize action quality with graph execution enabled."""
    graph_quality = []
    for path in sorted((output / "graph_quality").glob("*/h*/summary.json")):
        summary = read(path)
        history = int(path.parent.name[1:])
        mode = path.parent.parent.name
        summary.update(
            precision=mode,
            history=history,
            **feedback_summary(output, history, mode, "graph_feedback"),
        )
        graph_quality.append(summary)
    if graph_quality:
        pd.DataFrame(graph_quality).to_csv(output / "graph_quality_summary.csv", index=False)


def collect_paired_latency(output, summaries):
    """Compare matched eager and graph timing summaries."""
    comparisons = []
    table = pd.DataFrame(summaries)
    if len(table):
        for (mode, history), rows in table.groupby(["precision", "history"]):
            eager = rows[rows.experiment == "timing"]
            graph = rows[rows.experiment == "graph"]
            if len(eager) and len(graph):
                a, b = eager.iloc[0], graph.iloc[0]
                comparisons.append(
                    {
                        "precision": mode,
                        "history": history,
                        "eager_calls": int(a.calls),
                        "graph_calls": int(b.calls),
                        "eager_mean_ms": a.mean_ms,
                        "graph_mean_ms": b.mean_ms,
                        "graph_latency_change_pct": 100 * (b.mean_ms / a.mean_ms - 1),
                        "eager_p99_ms": a.p99_ms,
                        "graph_p99_ms": b.p99_ms,
                    }
                )
    if comparisons:
        pd.DataFrame(comparisons).to_csv(output / "paired_comparison.csv", index=False)


def collect_load(output):
    """Summarize paced multi-game responses and isolated-history agreement."""
    loads = []
    for path in sorted((output / "load").glob("*/*/timings.csv")):
        if read(path.parent / "stage.json")["returncode"] != 0:
            continue
        rows = pd.read_csv(path)
        for games in rows.games.unique():
            memory_path = path.parent / f"memory_{games}.json"
            if memory_path.exists():
                rows.loc[rows.games == games, "peak_allocated_mib"] = read(memory_path)[
                    "peak_allocated_mib"
                ]
        rows["recipe"] = path.parent.parent.name
        rows["schedule"] = path.parent.name.split("_r")[0]
        rows["repeat"] = int(path.parent.name.split("_r")[1])
        loads.append(rows)
    if loads:
        table = pd.concat(loads, ignore_index=True)
        table["reference_order_agreement"] = 1.0
        reference_orders = {}
        for path in (output / "load/reference").glob("*/orders.json"):
            reference_orders[path.parent.name] = read(path)
        for path in (output / "load/candidate").glob("*/orders.json"):
            if path.parent.name in reference_orders:
                candidate = read(path)
                reference = reference_orders[path.parent.name]
                keys = [(x["games"], x["lane"], x["index"]) for x in reference]
                compared = dict(zip(keys, [x["orders"] for x in reference]))
                equal = {
                    (x["games"], x["lane"], x["index"]): x["orders"]
                    == compared[(x["games"], x["lane"], x["index"])]
                    for x in candidate
                }
                schedule, repeat = path.parent.name.split("_r")
                selection = (
                    (table.recipe == "candidate")
                    & (table.schedule == schedule)
                    & (table.repeat == int(repeat))
                )
                table.loc[selection, "reference_order_agreement"] = [
                    float(equal[(r.games, r.lane, r.index)])
                    for r in table[selection].itertuples(index=False)
                ]
        table.to_csv(output / "load_timings.csv", index=False)
        summary = []
        keys = ["recipe", "schedule", "games"]
        for key, rows in table.groupby(keys):
            summary.append(
                dict(
                    zip(keys, key),
                    **latency(rows),
                    order_mismatches=int((~rows.orders_equal).sum()),
                    reference_order_agreement=rows.reference_order_agreement.mean(),
                    peak_allocated_mib=(
                        rows.peak_allocated_mib.max() if "peak_allocated_mib" in rows else None
                    ),
                )
            )
        pd.DataFrame(summary).to_csv(output / "load_summary.csv", index=False)


def collect_operators(output):
    """Collect the relevant profiler operator measurements."""
    operators = []
    paths = list((output / "profiles").glob("*/h*/operators.csv")) + list(
        (output / "graph_profiles").glob("*/h*/operators.csv")
    )
    for path in sorted(paths):
        table = pd.read_csv(path)
        for _, row in table.iterrows():
            name = str(row["operator"])
            if any(
                term in name.lower()
                for term in (
                    "int_mm",
                    "quant",
                    "dequant",
                    "synchronize",
                    "graphlaunch",
                    "aten::mm",
                    "aten::linear",
                )
            ):
                operators.append(
                    {
                        "precision": path.parent.parent.name,
                        "backend": "graph" if "graph_profiles" in path.parts else "eager",
                        "history": int(path.parent.name[1:]),
                        **row.to_dict(),
                    }
                )
    if operators:
        pd.DataFrame(operators).to_csv(output / "operator_summary.csv", index=False)
