#!/usr/bin/env python3
"""Measure trained BAR H=1 decisions and CPU history preparation."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from bar_fixture import HISTORIES, Trace
from bar_measure import measure_history, measure_native, measure_paced_repeat, profile_policy, save_results
from bar_reference import Reference, check_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Checkout containing bar_policy/")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Reconstructed H=1 .pt file")
    parser.add_argument("--trace", type=Path, required=True, help="Recorded trace.json used by the notebook")
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda:0"), default=["cuda:0", "cpu"])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--measured", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--history-points", type=int, default=8)
    parser.add_argument("--deadline-ms", type=float, default=100.0)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.warmup <= 127 and 1 <= args.measured <= 200 and args.repeats > 0
            and args.cpu_threads > 0 and 1 <= args.history_points <= 200 and args.deadline_ms > 0):
        parser.error("Use warmup 1–127, measured/history-points 1–200, and positive repeats/threads/deadline.")
    if len(set(args.devices)) != len(args.devices):
        parser.error("Specify each device once.")
    if "cuda:0" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --devices cpu for a local run.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory must be new or empty.")

    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    args.hz = 2.0  # Recorded observations are spaced by 15 game frames at 30 FPS.
    args.observation_age_ms = 0.0
    args.histories = HISTORIES
    devices = [torch.device(name) for name in args.devices]
    reference = Reference(args.model_dir, args.checkpoint)
    trace = Trace(args.trace)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trace.workload(reference, args.measured)).to_csv(args.output_dir / "workload.csv", index=False)

    for device in devices:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        policy = reference.policy(trace, device)
        checks = check_reference(policy, args.measured)
        print(f"{device}: {len(checks)} native action/device checks passed.", flush=True)
        del policy

    history = measure_history(reference, trace, args)
    pd.DataFrame(history).to_csv(args.output_dir / "history_preparation.csv", index=False)
    rows, memory = [], []
    for device in devices:
        policy = reference.policy(trace, device)
        for phase, frames in trace.endpoints.items():
            for repeat in range(1, args.repeats + 1):
                samples, peak = measure_paced_repeat(policy, phase, frames, repeat, args)
                rows.extend(samples)
                memory.append(peak)
                print(f"{device} / {phase}: repeat {repeat}/{args.repeats} complete.", flush=True)
        del policy
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame([{key: value for key, value in row.items() if key != "orders"} for row in rows]).to_csv(
        args.output_dir / "timings.csv", index=False,
    )
    pd.DataFrame(memory).to_csv(args.output_dir / "memory.csv", index=False)
    summary = save_results(args.output_dir, args.deadline_ms)

    native = []
    for device in devices:
        policy = reference.policy(trace, device)
        native.extend(measure_native(policy, args.measured))
        del policy
    pd.DataFrame(native).to_csv(args.output_dir / "native_unpaced.csv", index=False)
    if args.profile:
        profiles = []
        for device in devices:
            policy = reference.policy(trace, device)
            profiles.extend(profile_policy(policy, args.measured, args.output_dir))
            del policy
        pd.DataFrame(profiles).to_csv(args.output_dir / "profile_summary.csv", index=False)
    print(summary[(summary["repeat"] == "all") & (summary.sample_phase == "steady")].to_string(index=False))


if __name__ == "__main__":
    main()
