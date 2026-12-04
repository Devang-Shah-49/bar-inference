"""Measure paced decisions and retain per-request timings, orders and memory."""

import gc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
import gzip
import json
import resource
import sys
import time
import pandas as pd
import torch
from bar_reference import DecisionRunner, HostMemory, fence


def case_fields(config, clip, phase, device, repeat):
    return {
        **config,
        "replay": clip.replay,
        "map": clip.map_name,
        "phase": phase,
        "device": str(device),
        "repeat": repeat,
    }


def measure_repeat(study, config, clip, phase, device, repeat, writer, actions):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    runner = DecisionRunner(study, config, clip, device)
    frames = clip.frames(phase)
    prefill = study.context_observations - study.warmup
    cold_start = time.perf_counter_ns()
    for frame in frames[:prefill]:
        runner.decide(frame, decode=False)
    fence(device)
    cold_ms = (time.perf_counter_ns() - cold_start) / 1000000.0

    monitor = HostMemory()
    monitor.start()
    warm_peak = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    fields = case_fields(config, clip, phase, device, repeat)
    origin = time.perf_counter_ns() + 20000000
    interval = int(1000000000.0 / study.hz)

    samples = []
    try:
        for index, frame in enumerate(frames[prefill:]):
            if index == study.warmup and device.type == "cuda":
                warm_peak = torch.cuda.max_memory_allocated(device) / 2**20
                torch.cuda.reset_peak_memory_stats(device)

            due = origin + index * interval
            remaining = (due - time.perf_counter_ns()) / 1000000000.0
            if remaining > 0:
                time.sleep(remaining)

            result = runner.decide(frame)
            wait_ns = max(0, result["processing_ns"] - due)
            response_ms = (result["executor_received_ns"] - due) / 1000000.0
            sample = {
                **fields,
                **result,
                "index": index - study.warmup,
                "sample_phase": "warmup" if index < study.warmup else "steady",
                "due_ns": due,
                "observation_available_ns": due,
                "queue_wait_ms": wait_ns / 1000000.0,
                "end_to_end_ms": response_ms,
                "observation_age_ms": response_ms,
                "backlog_at_start": min(
                    len(frames) - prefill - index - 1, wait_ns // interval
                ),
                "deadline_miss": response_ms > study.deadline_ms,
            }

            orders = sample.pop("orders")
            writer.writerow(sample)
            actions.write(
                json.dumps(
                    {
                        **fields,
                        "index": sample["index"],
                        "sample_phase": sample["sample_phase"],
                        "source_frame": frame,
                        "orders": orders,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
            samples.append(sample)
    finally:
        monitor.stop()

    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    study.memory = {
        **fields,
        "cold_prefill_ms": cold_ms,
        "prefill_observations": prefill,
        "sampled_host_peak_mib": monitor.peak / 2**20,
        "process_hwm_mib": hwm / (2**20 if sys.platform == "darwin" else 1024),
        "warmup_peak_allocated_mib": warm_peak,
        "steady_peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None
        ),
        "steady_peak_reserved_mib": (
            torch.cuda.max_memory_reserved(device) / 2**20
            if device.type == "cuda"
            else None
        ),
        "max_persistent_kv_mib": max((row["persistent_kv_mib"] for row in samples)),
        "feedback_skip_reasons_including_prefill": json.dumps(
            dict(runner.skip_reasons), sort_keys=True
        ),
    }

    del runner
    return (samples, study.memory)


def run_measurements(study):
    probe = DecisionRunner(study, study.configs[0], study.clips[0], study.devices[0])
    example = probe.decide(study.clips[0].frames("early")[0])
    del probe

    example.pop("orders")
    for name in ("feedback", "encoder", "temporal", "decoder"):
        example.setdefault(name + "_event_ms", None)

    extra_columns = [
        "index",
        "sample_phase",
        "due_ns",
        "observation_available_ns",
        "queue_wait_ms",
        "end_to_end_ms",
        "observation_age_ms",
        "backlog_at_start",
        "deadline_miss",
    ]
    columns = (
        list(
            case_fields(study.configs[0], study.clips[0], "early", study.devices[0], 1)
        )
        + list(example)
        + extra_columns
    )

    study.all_rows, study.memory_rows = ([], [])
    with (study.run_dir / "timings.csv").open("w", newline="") as raw, gzip.open(
        study.run_dir / "orders.jsonl.gz", "wt"
    ) as actions:
        writer = csv.DictWriter(raw, fieldnames=columns)
        writer.writeheader()
        for device in study.devices:
            for config in study.configs:
                for clip in study.clips:
                    for phase in study.phases:
                        for repeat in range(1, study.repeats + 1):
                            samples, study.memory = measure_repeat(
                                study,
                                config,
                                clip,
                                phase,
                                device,
                                repeat,
                                writer,
                                actions,
                            )
                            study.all_rows.extend(samples)
                            study.memory_rows.append(study.memory)
                            raw.flush()
                            actions.flush()
                            pd.DataFrame(study.memory_rows).to_csv(
                                study.run_dir / "memory.csv", index=False
                            )

                            steady = pd.DataFrame(samples)

                            steady = steady[steady.sample_phase == "steady"]
                            progress = {
                                **case_fields(config, clip, phase, device, repeat),
                                "steady_samples": len(steady),
                                "mean_ms": steady.end_to_end_ms.mean(),
                                "p99_ms": steady.end_to_end_ms.quantile(0.99),
                                "deadline_misses": int(steady.deadline_miss.sum()),
                            }
                            progress_path = study.run_dir / "progress.csv"
                            pd.DataFrame([progress]).to_csv(
                                progress_path,
                                mode="a",
                                header=not progress_path.exists(),
                                index=False,
                            )

                            print(
                                f"{device} {config['model']} H={config['history']} {clip.map_name}/{phase} r{repeat}/{study.repeats} saved",
                                flush=True,
                            )
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                study.archive_results()
    study.archive_results()
    print("Paced measurements saved:", len(study.all_rows), "rows.", flush=True)


def measure_order_batches(study):
    study.batch_rows = []
    batch_config = next(
        (c for c in study.configs if c["model"] == "trained_temporal_h8")
    )
    for device in study.devices:
        for clip in study.clips:
            for phase in study.phases:
                runner = DecisionRunner(study, batch_config, clip, device)
                frames = clip.frames(phase)
                for frame in frames[: study.context_observations]:
                    runner.decide(frame, decode=False)
                for frame in frames[
                    study.context_observations : study.context_observations
                    + min(8, study.measured)
                ]:
                    stream = runner.stream
                    saved = (
                        stream.cache.copy(),
                        stream.pos,
                        stream.step,
                        stream.last,
                        stream.cur,
                        runner.previous,
                    )

                    def restore():
                        cache, pos, step, last, cur, previous = saved
                        stream.cache = cache.copy()
                        stream.pos = pos
                        stream.step = step
                        stream.last = last
                        stream.cur = cur
                        runner.previous = previous

                    for count in (1, 4, 8):
                        restore()
                        runner.native(frame, order_count=count)
                        restore()
                        reference = runner.native(frame, order_count=count)
                        for repeat in range(1, study.repeats + 1):
                            restore()
                            fence(device)
                            if device.type == "cuda":
                                torch.cuda.reset_peak_memory_stats(device)
                            row = runner.decide(frame, order_count=count)
                            study.batch_rows.append(
                                {
                                    **case_fields(
                                        batch_config, clip, phase, device, repeat
                                    ),
                                    "source_frame": frame,
                                    "order_count": count,
                                    "service_ms": row["service_ms"],
                                    "decoder_and_intrabatch_feedback_ms": row[
                                        "decoder_ms"
                                    ],
                                    "recipients": row["recipients"],
                                    "serialized_bytes": row["serialized_bytes"],
                                    "peak_allocated_mib": (
                                        torch.cuda.max_memory_allocated(device) / 2**20
                                        if device.type == "cuda"
                                        else None
                                    ),
                                    "native_orders_match": row["orders"] == reference,
                                }
                            )
                    restore()
                    runner.decide(frame)
                pd.DataFrame(study.batch_rows).to_csv(
                    study.run_dir / "order_batch_timings.csv", index=False
                )
                del runner
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    table = pd.DataFrame(study.batch_rows)
    batch_summary = (
        table.groupby(["device", "phase", "order_count"])
        .service_ms.agg(
            samples="size",
            mean_ms="mean",
            p50_ms=lambda s: s.quantile(0.5),
            p95_ms=lambda s: s.quantile(0.95),
            p99_ms=lambda s: s.quantile(0.99),
        )
        .reset_index()
    )
    batch_summary.to_csv(study.run_dir / "order_batch_summary.csv", index=False)

    fig, axis = plt.subplots(figsize=(8, 4))
    for (device, phase), part in batch_summary.groupby(["device", "phase"]):
        axis.plot(part.order_count, part.mean_ms, marker="o", label=f"{device}/{phase}")
    axis.set(
        xlabel="Controlled orders per decision",
        ylabel="Mean complete service ms (unpaced)",
        title="Trained H=8: ordered-batch sensitivity",
    )
    axis.set_xticks([1, 4, 8])
    axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(study.run_dir / "order_batch_sensitivity.png", dpi=160)
    plt.close(fig)
    study.archive_results()
