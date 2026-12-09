"""Summarize raw calls, first-use costs, memory and output comparisons."""

import json
from pathlib import Path

import pandas as pd


def select_candidate(directory, modes=None):
    frames = []
    for path in Path(directory).glob("*/*/timings.csv"):
        label = path.parents[1].name
        if modes is None or label in modes:
            rows = pd.read_csv(path)
            rows["label"] = label
            frames.append(rows[rows.sample_phase == "steady"])
    if not frames:
        return None
    means = pd.concat(frames).groupby("label").wall_ms.mean()
    return means.idxmin()


def collect(root):
    root = Path(root)
    frames, memory, parity, output_checks, profiles = [], [], [], [], []
    for workload in ("timing", "paced"):
        for path in (root / workload).glob("*/*/*/timings.csv"):
            config, label, case = path.parts[-4:-1]
            status_file = path.parent / "status.json"
            if not status_file.exists() or json.loads(status_file.read_text())["status"] != "completed":
                continue
            rows = pd.read_csv(path)
            rows["config"] = config
            rows["label"] = label
            rows["workload"] = workload
            frames.append(rows)
            fields = {"config": config, "label": label, "workload": workload, "case": case}
            memory.append({**json.loads((path.parent / "memory.json").read_text()), **fields})
            comparison = json.loads((path.parent / "output_parity.json").read_text())
            output_checks.append({**fields, "compared": comparison["compared"],
                                  "mismatches": len(comparison["mismatches"])})
            for operators in path.parent.glob("*/operators.csv"):
                table = pd.read_csv(operators)
                for key, value in fields.items():
                    table[key] = value
                table["kind"] = operators.parent.name
                profiles.append(table)

    for path in (root / "parity").glob("*/*/completion.json"):
        value = json.loads(path.read_text())
        if isinstance(value, dict) and "passed" in value:
            parity.append({"label": path.parents[1].name, **value})
    pd.DataFrame(parity).to_csv(root / "parity_summary.csv", index=False)
    if not frames:
        return

    rows = pd.concat(frames, ignore_index=True)
    rows.to_csv(root / "timings.csv.gz", index=False, compression="gzip")
    pd.DataFrame(memory).to_csv(root / "memory.csv", index=False)
    pd.DataFrame(output_checks).to_csv(root / "output_checks.csv", index=False)
    if profiles:
        pd.concat(profiles, ignore_index=True).to_csv(
            root / "profile_operators.csv.gz", index=False, compression="gzip"
        )

    summaries = []
    keys = ["workload", "config", "label", "phase"]
    for group_keys in (keys, keys[:-1]):
        for fields, group in rows.groupby(group_keys):
            for scope, data in (
                ("postwarm", group[group["index"] >= 0]),
                ("steady", group[group.sample_phase == "steady"]),
            ):
                if data.empty:
                    continue
                summaries.append({
                    "phase": "all",
                    **dict(zip(group_keys, fields)), "scope": scope, "calls": len(data),
                    "mean_ms": data.wall_ms.mean(), "p50_ms": data.wall_ms.quantile(.5),
                    "p95_ms": data.wall_ms.quantile(.95), "p99_ms": data.wall_ms.quantile(.99),
                    "max_ms": data.wall_ms.max(),
                    "response_p99_ms": data.response_ms.quantile(.99),
                    "response_over_100ms": int((data.response_ms > 100).sum()),
                })
    pd.DataFrame(summaries).to_csv(root / "summary.csv", index=False)
    steady = rows[rows.sample_phase == "steady"]
    steady.groupby(keys + ["repeat"]).wall_ms.agg(
        mean_ms="mean", p99_ms=lambda values: values.quantile(.99)
    ).reset_index().to_csv(root / "repeat_summary.csv", index=False)

    startup = []
    for entry in memory:
        for record in entry.get("shape_startups", []):
            startup.append({
                **{key: entry[key] for key in ("config", "label", "workload", "case")},
                **record,
            })
    pd.DataFrame(startup).to_csv(root / "startup.csv", index=False)
    paired_changes(rows, memory).to_csv(root / "changes.csv", index=False)
    plot(rows, root)


def paired_changes(rows, memory):
    steady = rows[(rows.workload == "timing") & (rows.sample_phase == "steady")]
    keys = ["config", "replay", "phase", "repeat", "index"]
    changes = []
    for (config, label), group in steady.groupby(["config", "label"]):
        if label in ("native_eager", "vllm_reference"):
            continue
        reference = "vllm_reference" if group["mode"].iloc[0] == "vllm_stream" else "native_eager"
        base = steady[(steady.config == config) & (steady.label == reference)]
        paired = group.merge(base[keys + ["wall_ms"]], on=keys, suffixes=("", "_baseline"))
        if paired.empty:
            continue
        saving = paired.wall_ms_baseline.mean() - paired.wall_ms.mean()
        cases = [entry for entry in memory if entry["config"] == config
                 and entry["label"] == label and entry["workload"] == "timing"]
        setup = sum(record["startup_ms"] for entry in cases
                    for record in entry.get("shape_startups", [])) / len(cases)
        changes.append({
            "config": config, "label": label, "reference": reference,
            "paired_calls": len(paired), "baseline_mean_ms": paired.wall_ms_baseline.mean(),
            "candidate_mean_ms": paired.wall_ms.mean(),
            "latency_change_pct": -100 * saving / paired.wall_ms_baseline.mean(),
            "mean_shape_setup_ms": setup,
            "setup_break_even_decisions": setup / saving if saving > 0 else None,
        })
    return pd.DataFrame(changes)


def plot(rows, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    measured = rows[(rows.workload == "timing") & (rows.config == "trained_h8")]
    groups = {
        "torch": ["native_eager", "cache_slice", "packed_transfer", "decoder_tensor",
                  "combined_eager", "fixed_eager", "padded_eager", "compile_decoder", "cuda_graph_decoder",
                  "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
        "vllm": ["vllm_reference", "vllm_eager", "vllm_NONE", "vllm_PIECEWISE"],
    }
    for name, labels in groups.items():
        selected = measured[measured.label.isin(labels)]
        if selected.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, scope in zip(axes, ("steady", "postwarm")):
            data = selected[selected.sample_phase == "steady"] if scope == "steady" else selected[selected["index"] >= 0]
            data.groupby("label").wall_ms.mean().reindex(labels).dropna().plot.barh(ax=ax)
            ax.set_xlabel("Mean complete decision latency (ms)")
            ax.set_title("Steady calls" if scope == "steady" else "Including first-use calls")
        fig.tight_layout()
        fig.savefig(root / f"trained_h8_{name}.png")
        plt.close(fig)
