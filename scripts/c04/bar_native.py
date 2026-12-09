"""Measure and profile native BAR inference without internal timing fences."""

import gc
import gzip
import json
import shutil
import time

import pandas as pd
import torch
from bar_reference import DecisionRunner, HostMemory, fence
from bar_runtime import install, vllm_runner


def save_json(path, value):
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def make_runner(study, clip, device, first, stop):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    started = time.perf_counter_ns()
    if study.mode == "vllm_stream":
        runner = vllm_runner(study, clip, device)
        runner.execution = None
    else:
        runner = DecisionRunner(study, study.config, clip, device)
        runner.execution = install(runner.policy, study.mode, runner.stream)
    fence(device)
    load_ms = (time.perf_counter_ns() - started) / 1e6

    started = time.perf_counter_ns()
    for frame in range(first - 254 * 15, stop, 15):
        runner.native(frame)
    fence(device)
    prefill_ms = (time.perf_counter_ns() - started) / 1e6
    return runner, load_ms, prefill_ms


def measure_repeat(study, clip, phase, device, repeat, output):
    first = clip.endpoints[phase][0]
    runner, load_ms, prefill_ms = make_runner(
        study, clip, device, first, first - study.warmup * 15
    )
    fields = {
        "mode": study.mode,
        "model": study.config["model"],
        "history": study.config["history"],
        "replay": clip.replay,
        "map": clip.map_name,
        "phase": phase,
        "device": str(device),
        "repeat": repeat,
    }
    monitor = HostMemory()
    monitor.start()
    rows = []
    mismatches = []
    expected = {}
    if study.reference is not None:
        with gzip.open(study.reference / "orders.jsonl.gz", "rt") as source:
            expected = {row["frame"]: row["orders"] for row in map(json.loads, source)}
    release = time.perf_counter_ns()

    try:
        with gzip.open(output / "orders.jsonl.gz", "wt") as actions:
            for index in range(-study.warmup, study.measured):
                frame = first + index * 15
                if index == 0 and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                if study.paced and index == 0:
                    release = time.perf_counter_ns()
                scheduled = release + max(index, 0) * 500_000_000
                if study.paced and index >= 0:
                    time.sleep(max(0, (scheduled - time.perf_counter_ns()) / 1e9))
                fence(device)
                startup_count = len(runner.execution.records) if runner.execution else 0
                start = time.perf_counter_ns()
                orders = runner.native(frame)
                payload = json.dumps({"orders": orders}, allow_nan=False).encode()
                fence(device)
                finished = time.perf_counter_ns()
                wall_ms = (finished - start) / 1e6
                startup = bool(
                    runner.execution and len(runner.execution.records) > startup_count
                )

                if expected and orders != expected[frame]:
                    mismatches.append(frame)

                rows.append(
                    {
                        **fields,
                        "index": index,
                        "frame": frame,
                        "sample_phase": (
                            "warmup"
                            if index < 0
                            else "startup" if startup else "steady"
                        ),
                        "wall_ms": wall_ms,
                        "response_ms": (
                            (finished - scheduled) / 1e6
                            if study.paced and index >= 0
                            else wall_ms
                        ),
                        "queue_ms": (
                            max(0, start - scheduled) / 1e6
                            if study.paced and index >= 0
                            else 0
                        ),
                        "paced": study.paced,
                        "requested_feedback": len(clip.preceding(frame - 15, frame)),
                        "cache_tokens": (
                            runner.stream.cache_size()
                            if study.mode != "vllm_stream"
                            else None
                        ),
                        "prompt_tokens": (
                            len(runner.stream.tokens)
                            if study.mode == "vllm_stream"
                            else None
                        ),
                        "units_total": runner.stream.cur[0].n_units_total,
                        "units_retained": len(runner.stream.cur[0].unit_ids),
                        "decoder_slots": (
                            runner.execution.last_slots
                            if runner.execution
                            else len(runner.stream.cur[0].unit_ids)
                        ),
                        "recipients": sum(len(order["unit_ids"]) for order in orders),
                        "serialized_bytes": len(payload),
                    }
                )
                actions.write(
                    json.dumps({**fields, "frame": frame, "orders": orders}) + "\n"
                )
    finally:
        monitor.stop()

    pd.DataFrame(rows).to_csv(output / "timings.csv", index=False)
    memory = {
        **fields,
        "model_load_ms": load_ms,
        "prefill_ms": prefill_ms,
        "persistent_kv_mib": (
            sum(
                k.numel() * k.element_size() + v.numel() * v.element_size()
                for k, v, _ in runner.stream.cache
            )
            / 2**20
            if study.mode != "vllm_stream"
            else None
        ),
        "sampled_host_peak_mib": monitor.peak / 2**20,
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved(device) / 2**20
            if device.type == "cuda"
            else None
        ),
    }
    if study.mode == "vllm_stream":
        memory["engine"] = runner.stream.engine.stats()
    if runner.execution is not None:
        memory.update(runner.execution.stats())
    save_json(output / "memory.json", memory)
    save_json(
        output / "output_parity.json",
        {"compared": len(expected), "mismatches": mismatches},
    )
    save_json(
        output / "status.json",
        {"status": "failed" if mismatches else "completed", "calls": len(rows)},
    )
    del runner
    gc.collect()


def profile_case(study, clip, phase, device, kind, output):
    from torch.profiler import profile, ProfilerActivity, record_function

    first = clip.endpoints[phase][0]
    frames = list(range(first, first + study.measured * 15, 15))
    counts = [len(clip.preceding(frame - 15, frame)) for frame in frames]
    selector = max if kind == "burst" else min
    target = selector(range(len(frames)), key=lambda index: counts[index])
    start_index = max(0, target - 2)
    stop_index = min(len(frames), target + 3)
    runner, _, _ = make_runner(study, clip, device, first, frames[start_index])

    def annotate(function, label):
        def measured(*args, **kwargs):
            with record_function(label):
                return function(*args, **kwargs)

        return measured

    runner.feedback = annotate(runner.feedback, "feedback")
    runner.fspec.encode = annotate(runner.fspec.encode, "preprocess")
    runner.encoder.forward = annotate(runner.encoder.forward, "encoder")
    if study.mode == "vllm_stream":
        runner.stream.state = annotate(runner.stream.state, "history")
    else:
        runner.stream._push = annotate(runner.stream._push, "history")
    runner.decoder.decode = annotate(runner.decoder.decode, "decoder")
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, record_shapes=True) as prof:
        for frame in frames[start_index:stop_index]:
            with record_function("bar_decision"):
                orders = runner.native(frame)
                json.dumps({"orders": orders}, allow_nan=False).encode()
                fence(device)

    path = output / "trace.json"
    prof.export_chrome_trace(str(path))
    with path.open("rb") as source, gzip.open(
        output / "trace.json.gz", "wb"
    ) as target_file:
        shutil.copyfileobj(source, target_file)
    path.unlink()
    pd.DataFrame(
        [
            {
                "operator": event.key,
                "calls": event.count,
                "self_cpu_us": event.self_cpu_time_total,
                "total_cpu_us": event.cpu_time_total,
                "total_device_us": event.device_time_total,
                "self_device_us": event.self_device_time_total,
            }
            for event in prof.key_averages()
        ]
    ).to_csv(output / "operators.csv", index=False)
    save_json(
        output / "status.json",
        {
            "status": "completed",
            "kind": kind,
            "selected_frame": frames[target],
            "selected_requested_feedback": counts[target],
            "profile_frames": frames[start_index:stop_index],
        },
    )
    del runner
    gc.collect()
