"""Save per-head summaries and plot the logit errors against the tolerance."""

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from parity_reference import HEADS


def summarize(study):
    decisions = pd.read_csv(study.run_dir / "parity_decisions.csv.gz")
    rows = []
    for (path, device, config), group in decisions.groupby(
        ["path", "device", "config"]
    ):
        for head in HEADS:
            rows.append(
                {
                    "path": path,
                    "device": device,
                    "config": config,
                    "head": head,
                    "decisions": len(group),
                    "max_abs": group[f"{head}_max_abs"].max(),
                    "mean_abs": group[f"{head}_mean_abs"].mean(),
                    "max_kl": group[f"{head}_kl"].max(),
                    "top1_agreement": group[f"{head}_top1_agree"].mean(),
                    "mask_agreement": group[f"{head}_mask_ok"].mean(),
                }
            )
    study.by_head = pd.DataFrame(rows)
    study.by_head.to_csv(study.run_dir / "parity_by_head.csv", index=False)

    figure, axis = plt.subplots(figsize=(8, 3.6))
    trained = study.by_head[study.by_head.config == "trained_h8"]
    devices = list(trained.device.unique())
    width = 0.8 / max(1, len(devices))
    for index, device in enumerate(devices):
        part = trained[trained.device == device].set_index("head").loc[list(HEADS)]
        axis.bar(
            [i + index * width for i in range(len(HEADS))],
            part.max_abs,
            width,
            label="GPU" if device.startswith("cuda") else "CPU",
        )
    axis.axhline(
        study.tolerances["logit_abs"],
        color="black",
        linestyle="--",
        linewidth=1,
        label="tolerance",
    )
    axis.set_yscale("log")
    axis.set_xticks(
        [i + width * (len(devices) - 1) / 2 for i in range(len(HEADS))], HEADS
    )
    axis.set_ylabel("max |logit difference|")
    axis.set_title("Served stream vs training pass, trained H=8, all cases")
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(study.run_dir / "head_logit_errors.png", dpi=150)
    plt.close(figure)

    summary = pd.DataFrame(study.parity_summary)
    print(
        summary.groupby(["device", "config"])[
            [
                "decisions",
                "max_logit_abs",
                "max_kl",
                "greedy_order_agreement",
                "sampled_order_agreement",
                "passed",
            ]
        ]
        .agg(
            {
                "decisions": "sum",
                "max_logit_abs": "max",
                "max_kl": "max",
                "greedy_order_agreement": "mean",
                "sampled_order_agreement": "mean",
                "passed": "all",
            }
        )
        .to_string(),
        flush=True,
    )
