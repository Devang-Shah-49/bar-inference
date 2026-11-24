"""Run paced H=1 timing, CPU history preparation and separate reference/profiler checks."""

import json
import resource
import sys
import threading
import time

import numpy as np
import pandas as pd
import psutil
import torch

from bar_fixture import FRAME_STEP, STAGES
from bar_reference import fence, receive_order


class HostMemory:
    """Sample process RSS every 10 ms, as in the notebook."""

    def __init__(self):
        self.stop_event = threading.Event()
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss

    def sample(self):
        while not self.stop_event.wait(.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def start(self):
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def stop(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop_event.set()
        self.thread.join()


def measure_paced_repeat(policy, phase, frames, repeat, args):
    rows = []
    device = policy.device
    monitor = HostMemory()
    monitor.start()
    warm_peak = None
    fence(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    interval_ns = int(1e9 / args.hz)
    origin = time.perf_counter_ns() + 20_000_000
    total = args.warmup + args.measured
    try:
        for i in range(total):
            if i == args.warmup and device.type == "cuda":
                warm_peak = torch.cuda.max_memory_allocated(device) / 2**20
                torch.cuda.reset_peak_memory_stats(device)
            due = origin + i * interval_ns
            frame = frames[0] + (i - args.warmup) * FRAME_STEP
            release = due - int(args.observation_age_ms * 1e6)
            remaining = (due - time.perf_counter_ns()) / 1e9
            if remaining > 0:
                time.sleep(remaining)
            result = policy.decide(frame)
            wait = max(0, result["processing_ns"] - due)
            latency = (result["executor_received_ns"] - due) / 1e6
            result.update({
                "device": str(device), "phase": phase, "repeat": repeat,
                "sample_phase": "warmup" if i < args.warmup else "steady", "index": i - args.warmup,
                "source_frame": frame, "source_phase": policy.trace.states[str(frame)]["phase"],
                "due_ns": due, "observation_available_ns": release, "queue_wait_ms": wait / 1e6,
                "end_to_end_ms": latency, "observation_age_ms": (result["executor_received_ns"] - release) / 1e6,
                "backlog_at_start": min(total - i - 1, wait // interval_ns),
                "deadline_miss": latency > args.deadline_ms,
            })
            rows.append(result)
    finally:
        monitor.stop()
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory = {
        "device": str(device), "phase": phase, "repeat": repeat,
        "sampled_host_peak_mib": monitor.peak / 2**20,
        "process_hwm_mib": hwm / (2**20 if sys.platform == "darwin" else 1024),
        "warmup_peak_allocated_mib": warm_peak,
        "steady_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "steady_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None,
    }
    return rows, memory


def measure_history(reference, trace, args):
    rows = []
    for phase, frames in trace.endpoints.items():
        selected = [frames[int(i)] for i in np.linspace(0, args.measured - 1, min(args.history_points, args.measured), dtype=int)]
        for length in args.histories:
            reference.collate([reference.fspec.encode(row, map_name=trace.map_name)
                               for row in trace.history_rows(selected[0], length)])
            for repeat in range(1, args.repeats + 1):
                for frame in selected:
                    start = time.perf_counter_ns()
                    history = trace.history_rows(frame, length)
                    preceding = trace.preceding_requests(int(history[0]["frame"]), frame)
                    encoded = [reference.fspec.encode(row, map_name=trace.map_name) for row in history]
                    batch = reference.collate(encoded)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    assert batch["unit_mask"].shape[0] == length
                    assert all(action["frame"] < frame for action in preceding)
                    rows.append({"phase": phase, "history": length, "repeat": repeat, "frame": frame,
                                 "prepare_ms": elapsed, "padded_unit_slots": int(batch["unit_mask"].shape[1]),
                                 "preceding_requested_orders": len(preceding)})
    return rows


def measure_native(policy, measured):
    rows = []
    for phase, frames in policy.trace.endpoints.items():
        selected = [frames[int(i)] for i in np.linspace(0, measured - 1, 10, dtype=int)]
        for _ in range(3):
            policy.native_orders(policy.trace.states[str(selected[0])])
            policy.decide(selected[0])
        for i, frame in enumerate(selected):
            outputs = {}
            for mode in (("native", "instrumented") if i % 2 == 0 else ("instrumented", "native")):
                fence(policy.device)
                if mode == "native":
                    start = time.perf_counter_ns()
                    row = policy.trace.history_rows(frame, 1)[-1]
                    orders = policy.native_orders(row)
                    encoded = json.dumps({"orders": orders}, allow_nan=False).encode()
                    fence(policy.device)
                    received, _ = receive_order(encoded)
                    elapsed = (received - start) / 1e6
                else:
                    result = policy.decide(frame)
                    orders, elapsed = result["orders"], result["service_ms"]
                outputs[mode] = orders
                rows.append({"device": str(policy.device), "phase": phase, "frame": frame,
                             "sample": i, "mode": mode, "service_ms": elapsed})
            assert outputs["native"] == outputs["instrumented"], (phase, frame)
    return rows


def profile_policy(policy, measured, run_dir):
    from torch.profiler import ProfilerActivity, profile, record_function

    rows = []
    for phase, frames in policy.trace.endpoints.items():
        frame = frames[measured // 2]
        for _ in range(3):
            policy.decide(frame)
        activities = [ProfilerActivity.CPU]
        if policy.device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities) as prof:
            with record_function("c01_h1_decision"):
                policy.decide(frame)
        tag = f"{str(policy.device).replace(':', '_')}_{phase}"
        path = run_dir / f"profile_{tag}.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
        spans = [event for event in events if event.get("cat") == "user_annotation" and event.get("name") == "c01_h1_decision"]
        kernels = [event for event in events if event.get("cat") == "kernel"
                   and any(span["ts"] <= event["ts"] < span["ts"] + span["dur"] for span in spans)]
        rows.append({"device": str(policy.device), "phase": phase,
                     "kernel_count": len(kernels) if policy.device.type == "cuda" else None,
                     "kernel_sum_ms": sum(event["dur"] for event in kernels) / 1000 if kernels else None,
                     "kernel_capture_status": "captured" if kernels else ("not captured" if policy.device.type == "cuda" else "CPU"),
                     "trace": path.name})
        pd.DataFrame([{"operator": event.key, "calls": event.count, "self_cpu_us": event.self_cpu_time_total,
                       "self_device_us": getattr(event, "self_device_time_total", 0)}
                      for event in prof.key_averages()]).to_csv(run_dir / f"operators_{tag}.csv", index=False)
    return rows


PHASES = ("early", "middle", "late")


def summarize(timings):
    rows = []
    for (device, phase, sample_phase), group in timings.groupby(["device", "phase", "sample_phase"], sort=False):
        for label, part in [("all", group)] + list(group.groupby("repeat")):
            elapsed = sum((g.executor_received_ns.max() - g.due_ns.min()) / 1e9
                          for _, g in part.groupby("repeat"))
            rows.append({
                "device": device, "phase": phase, "sample_phase": sample_phase, "repeat": label,
                "samples": len(part), "mean_ms": part.end_to_end_ms.mean(),
                **{f"p{q}_ms": part.end_to_end_ms.quantile(q / 100) for q in (50, 95, 99)},
                "mean_service_ms": part.service_ms.mean(), "completed_per_s": len(part) / elapsed,
                "deadline_miss_fraction": part.deadline_miss.mean(), "max_queue_ms": part.queue_wait_ms.max(),
                "max_backlog": int(part.backlog_at_start.max()), "mean_observation_age_ms": part.observation_age_ms.mean(),
            })
    return pd.DataFrame(rows)


def summarize_stages(timings):
    rows = []
    for keys, group in timings.groupby(["device", "phase", "sample_phase"]):
        for stage in STAGES:
            values = group[stage]
            rows.append({"device": keys[0], "phase": keys[1], "sample_phase": keys[2], "stage": stage,
                         "mean_ms": values.mean(), **{f"p{q}_ms": values.quantile(q / 100) for q in (50, 95, 99)}})
    return pd.DataFrame(rows)


def plot_run(run_dir, timings, history, deadline_ms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steady = timings[timings.sample_phase == "steady"]
    stage_means = steady.groupby(["device", "phase"])[list(STAGES)].mean()
    order = [(device, phase) for device in steady.device.unique() for phase in PHASES
             if (device, phase) in stage_means.index]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    stage_means.loc[order].plot.bar(stacked=True, ax=axes[0], rot=25)
    axes[0].set_title("H=1 service stages (queue excluded)")
    axes[0].set_ylabel("Mean ms")
    for (device, phase, repeat), group in steady.groupby(["device", "phase", "repeat"]):
        axes[1].plot(group["index"], group.end_to_end_ms, alpha=.6, label=f"{device}/{phase}/r{repeat}")
        axes[2].plot(group["index"], group.backlog_at_start, alpha=.6)
    axes[1].axhline(deadline_ms, color="black", linestyle="--", label="Provisional deadline")
    axes[1].set_title("Due to recording receiver")
    axes[1].set_ylabel("ms")
    axes[1].legend(fontsize=5)
    axes[2].set_title("Other due requests at processing start")
    axes[2].set_ylabel("Backlog count")
    for axis in axes[1:]:
        axis.set_xlabel("Steady decision index")
    fig.tight_layout()
    fig.savefig(run_dir / "timing_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for (device, phase, repeat), group in timings.groupby(["device", "phase", "repeat"]):
        label = f"{device}/{phase}/r{repeat}"
        axes[0].plot(group["index"], group.service_ms, alpha=.5, label=label)
        axes[1].plot(group["index"], group.queue_wait_ms, alpha=.5)
    axes[0].axvline(0, color="black", linestyle="--")
    axes[0].set_title("Warm-up (negative indices) to steady")
    axes[0].set_ylabel("Service ms")
    axes[1].set_title("Queue wait retained across warm-up/steady")
    axes[1].set_ylabel("ms")
    for axis in axes:
        axis.set_xlabel("Decision index")
    fig.tight_layout()
    fig.savefig(run_dir / "warmup_queue.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4))
    for phase in PHASES:
        group = history[history.phase == phase]
        if len(group):
            means = group.groupby("history").prepare_ms.mean()
            axis.plot(means.index, means.values, marker="o", label=phase)
    axis.set_xticks(sorted(history.history.unique()))
    axis.set_title("History preparation only; no temporal backbone")
    axis.set_xlabel("H")
    axis.set_ylabel("CPU preparation ms")
    axis.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "history_preparation.png", dpi=160)
    plt.close(fig)


def save_results(run_dir, deadline_ms):
    timings = pd.read_csv(run_dir / "timings.csv")
    history = pd.read_csv(run_dir / "history_preparation.csv")
    summary = summarize(timings)
    summary.to_csv(run_dir / "summary.csv", index=False)
    summarize_stages(timings).to_csv(run_dir / "stage_summary.csv", index=False)
    plot_run(run_dir, timings, history, deadline_ms)
    return summary

