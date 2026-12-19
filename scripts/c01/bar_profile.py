"""Capture profiler operators and kernel traces separately from timed calls."""

import gc
import gzip
import json
import shutil
import pandas as pd
import torch
from bar_reference import DecisionRunner


def capture_profiles(study):
    study.profile_rows = []
    if study.run_profiler:
        from torch.profiler import profile, ProfilerActivity, record_function

        for device in study.devices:
            for config in study.configs:
                for phase in study.phases:
                    clip = study.clips[0]
                    runner = DecisionRunner(study, config, clip, device)
                    frames = clip.frames(phase)
                    for frame in frames[: study.context_observations]:
                        runner.decide(frame, decode=False)

                    activities = [ProfilerActivity.CPU] + (
                        [ProfilerActivity.CUDA] if device.type == "cuda" else []
                    )
                    with profile(activities=activities) as prof:
                        with record_function("c01_decision"):
                            result = runner.decide(frames[study.context_observations])

                    tag = f"{config['model']}_h{config['history']}_{str(device).replace(':', '_')}_{phase}"
                    trace_path = study.run_dir / f"profile_{tag}.json"
                    prof.export_chrome_trace(str(trace_path))

                    events = json.loads(trace_path.read_text())["traceEvents"]
                    spans = [
                        event
                        for event in events
                        if event.get("cat") == "user_annotation"
                        and event.get("name") == "c01_decision"
                    ]
                    kernels = [
                        event
                        for event in events
                        if event.get("cat") == "kernel"
                        and any(
                            (
                                span["ts"] <= event["ts"] < span["ts"] + span["dur"]
                                for span in spans
                            )
                        )
                    ]

                    pd.DataFrame(
                        [
                            {
                                "operator": event.key,
                                "calls": event.count,
                                "self_cpu_us": event.self_cpu_time_total,
                                "self_device_us": getattr(
                                    event, "self_device_time_total", 0
                                ),
                            }
                            for event in prof.key_averages()
                        ]
                    ).to_csv(study.run_dir / f"operators_{tag}.csv", index=False)

                    with trace_path.open("rb") as raw, gzip.open(
                        str(trace_path) + ".gz", "wb"
                    ) as compressed:
                        shutil.copyfileobj(raw, compressed)
                    trace_path.unlink()

                    study.profile_rows.append(
                        {
                            **config,
                            "device": str(device),
                            "phase": phase,
                            "replay": clip.replay,
                            "source_frame": frames[study.context_observations],
                            "kernel_count": (
                                len(kernels) if device.type == "cuda" else None
                            ),
                            "kernel_sum_ms": (
                                sum((event["dur"] for event in kernels)) / 1000
                                if kernels
                                else None
                            ),
                            "profiled_service_ms": result["service_ms"],
                            "trace": trace_path.name + ".gz",
                        }
                    )

                    pd.DataFrame(study.profile_rows).to_csv(
                        study.run_dir / "profile_summary.csv", index=False
                    )

                    del runner
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                study.archive_results()
