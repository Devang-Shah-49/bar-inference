"""Run the complete C05 cache, eviction, and serving-cost study."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "scripts", ROOT / "scripts" / "c02"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from bar_policy import history_model as HM

from c05 import async_reset, common, controlled, figures, metrics, paths
from c05 import recorded_games, sweep, vllm


def _write_csv(out_dir: Path, filename: str, rows: list[dict]) -> None:
    with (out_dir / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="C05 cache-memory eviction study")
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "tmp" / "c01-inputs" / "temporal_h8.pt"),
    )
    parser.add_argument("--out-dir", default=str(ROOT / "evidence" / "c05"))
    parser.add_argument(
        "--device", default="cuda:0",
        help="model device (default: cuda:0; pass cpu only for a non-performance check)",
    )
    parser.add_argument("--H", type=int, default=8)
    parser.add_argument(
        "--n-steps", type=int, default=None,
        help="controlled-stream timesteps (default 3*H; must be >= 2*H+1)",
    )
    parser.add_argument("--sweep-H", type=int, nargs="+", default=[4, 8, 16, 32])
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    H = args.H
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; install a CUDA-enabled PyTorch build or pass --device cpu")
        torch.cuda.set_device(device)
        props = torch.cuda.get_device_properties(device)
        hardware = {
            "name": props.name,
            "capability": f"{props.major}.{props.minor}",
            "total_memory_bytes": props.total_memory,
        }
    elif device.type == "cpu":
        hardware = {"name": "CPU"}
    else:
        parser.error("--device must be cpu or cuda:N")
    n_steps = args.n_steps or 3 * H
    if H < 1 or n_steps < 2 * H + 1:
        parser.error("H must be positive and n-steps must be at least 2*H+1")

    with torch.inference_mode():
        policy, fspec, aspec, _ = HM.load_checkpoint(args.checkpoint, device=device)
        policy.history.window = H
        policy.eval()
        layers = len(policy.history.blocks)

        rows, n_ts, n_tok = controlled.run_controlled_study(
            policy, fspec, aspec, H, n_steps
        )
        faynt_comparison = paths.run_faynt_ring_comparison(
            policy, fspec, aspec, H, n_steps
        )
        recorded_rows = recorded_games.run_recorded_games(
            policy, fspec, aspec, H
        )
        reset_rows = async_reset.run_async_reset_test(
            policy, fspec, aspec, H, n_steps
        )
        sweep_rows = sweep.sweep_windows(policy, fspec, aspec, args.sweep_H)
        vllm_rows, vllm_summary = vllm.run_vllm_prefix_cache_study(
            policy, fspec, aspec, H, n_steps
        )

    _write_csv(out, "results.csv", rows)
    _write_csv(out, "recorded_games.csv", recorded_rows)
    _write_csv(out, "async_reset.csv", reset_rows)
    _write_csv(out, "sweep.csv", sweep_rows)
    _write_csv(out, "vllm_prefix_cache.csv", vllm_rows)
    (out / "vllm_prefix_cache.json").write_text(
        json.dumps(vllm_summary, indent=2), encoding="utf-8"
    )

    phase_summary = metrics.summarize(rows)
    print(f"{'phase':18s} {'pair':16s} {'head':8s} max_abs   kl_max    tv_max   disagree")
    for (phase, pair, head), summary in sorted(phase_summary.items()):
        print(
            f"{phase:18s} {pair:16s} {head:8s} {summary['max_abs']:.2e} "
            f"{summary['kl_max']:.2e} {summary['tv_max']:.2e} "
            f"{summary['action_disagreement']:.4f}"
        )
    for row in reset_rows:
        print(
            f"async reset @ {row['reset_point']:18s} "
            f"max_abs_vs_fresh={row['max_abs_vs_fresh']:.2e}"
        )

    recorded_summary = {}
    for row in recorded_rows:
        summary = recorded_summary.setdefault(
            row["head"],
            {"max_abs": 0.0, "mean_abs_sum": 0.0, "kl_max": 0.0,
             "disagree": 0.0, "n": 0},
        )
        summary["max_abs"] = max(summary["max_abs"], row["max_abs"] or 0.0)
        summary["mean_abs_sum"] += row["mean_abs"] or 0.0
        summary["kl_max"] = max(summary["kl_max"], row["kl"] or 0.0)
        summary["disagree"] += row["action_disagreement"]
        summary["n"] += 1
    print("\nRecorded-game ReferenceBackend vs HistoryStream")
    print(f"{'head':12s} max_abs   mean_abs  kl_max    action_disagreement")
    for head, summary in sorted(recorded_summary.items()):
        print(
            f"{head:12s} {summary['max_abs']:.2e} "
            f"{summary['mean_abs_sum'] / summary['n']:.2e} "
            f"{summary['kl_max']:.2e} "
            f"{summary['disagree'] / summary['n']:.4f}"
        )

    figures.draw_retained_info(out / "retained_info.png", H=H, layers=layers)
    figures.draw_curves(
        out / "curves.png", sweep_rows, layers, 4, 2, 16,
        device=str(device), hardware=hardware["name"],
    )

    hal_rows = [row for row in rows if row["pair"] == "stream_vs_recomp"]
    hal_accum = {}
    for row in hal_rows:
        key = (row["phase"], row["head"])
        summary = hal_accum.setdefault(
            key,
            {"max_abs": 0.0, "mean_abs_sum": 0.0, "kl_max": 0.0,
             "tv_max": 0.0, "disagree_sum": 0.0, "n": 0},
        )
        summary["max_abs"] = max(summary["max_abs"], row["max_abs"])
        summary["mean_abs_sum"] += row["mean_abs"]
        summary["kl_max"] = max(summary["kl_max"], row["kl_max"])
        summary["tv_max"] = max(summary["tv_max"], row["tv_max"])
        summary["disagree_sum"] += row["action_disagreement"]
        summary["n"] += 1
    hal_summary = {
        f"{phase}|{head}": {
            "max_abs": summary["max_abs"],
            "mean_abs": summary["mean_abs_sum"] / summary["n"],
            "kl_max": summary["kl_max"],
            "tv_max": summary["tv_max"],
            "action_disagreement": summary["disagree_sum"] / summary["n"],
            "tokens": summary["n"],
        }
        for (phase, head), summary in sorted(hal_accum.items())
    }
    hal_comparison = {
        "reference": "HAL",
        "reference_commit": "cdf84f904d322d2a8c342fe3ea75d926e10346ba",
        "comparison": "incremental temporal KV cache vs exact rolling-window recomputation",
        "cached": "per-layer projected K/V; evict tokens older than H timesteps",
        "rolling_recompute": "recompute each prediction from only the latest H timesteps",
        "receptive_field_timesteps": {
            "rolling_recompute": H,
            "incremental_cache_max": min(n_steps, 1 + layers * (H - 1)),
            "incremental_cache_formula": "1 + layers * (H - 1)",
        },
        "tokens_compared": len({row["token"] for row in hal_rows}),
        "summary_by_phase_and_head": hal_summary,
    }
    (out / "hal_temporal_cache.json").write_text(
        json.dumps(hal_comparison, indent=2), encoding="utf-8"
    )

    completion = {
        "schema": "c05-cache-study-v3",
        "checkpoint": args.checkpoint,
        "device": str(device),
        "hardware": hardware,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "timing_synchronizes_cuda": device.type == "cuda",
        "b04_commit": "1cca97da573ca25f4579d8147f0a4d547f1fbadf",
        "H": H,
        "layers": layers,
        "n_timesteps": n_ts,
        "n_tokens": n_tok,
        "complete_windows": n_ts // H,
        "heads_wired": common.HEADS_WIRED,
        "c02_procedure_used": True,
        "recorded_games_run": True,
        "vllm_prefix_cache_run": True,
        "vllm_prefix_cache": vllm_summary,
        "faynt_comparison_run": True,
        "faynt_ring_buffer": faynt_comparison,
        "hal_comparison_run": True,
        "hal_temporal_cache": hal_comparison,
        "todo": [],
        "phase_summary": {
            f"{phase}|{pair}|{head}": summary
            for (phase, pair, head), summary in sorted(phase_summary.items())
        },
        "async_reset": reset_rows,
        "recorded_games_summary": recorded_summary,
        "sweep": sweep_rows,
    }
    (out / "completion.json").write_text(
        json.dumps(completion, indent=2), encoding="utf-8"
    )
    print("\nDone (see completion.json for unfinished items).")


if __name__ == "__main__":
    main()
