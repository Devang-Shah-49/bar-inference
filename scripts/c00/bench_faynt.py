#!/usr/bin/env python3
"""Run the Faynt C00 checks and benchmark and write per-run evidence."""

import argparse
import csv
import gc
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time

import numpy as np
import torch
import ubjson

from faynt_fixture import (
    Trace, group_id, inputs, lane_groups, load_replay, load_workloads, move_game, tensor_rows,
)
from faynt_policy import (
    ATOL, CAPACITY, LIFECYCLE_STEPS, MODEL_FILES, MODEL_ID, MODEL_REV, MODES, RTOL, SEED,
    cache_implementation, check_cache_lifecycle, check_comparison, check_continuous,
    check_gather_storage, check_independent_reset, decision, load_model, native_examples,
    synthetic_smoke,
)

CLIP_STARTS = (64, 640)
BANDS = ((1, 32), (33, 128), (129, CAPACITY))
PACKAGES = ("transformers", "safetensors", "PyYAML", "melee", "py-ubjson",
            "numpy", "huggingface-hub", "pyenet-vladfi", "matplotlib", "pandas")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def driver_version():
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.splitlines()[0].strip()
    return None


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def memory_start(device):
    if device.type != "cuda":
        return {}
    sync(device)
    torch.cuda.reset_peak_memory_stats(device)
    return {
        "baseline_allocated_bytes": torch.cuda.memory_allocated(device),
        "baseline_reserved_bytes": torch.cuda.memory_reserved(device),
    }

def memory_result(device, baseline, cache, workload, mode, repeat):
    peak = {}
    if baseline:
        peak = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    return {
        "workload": workload, "batch_size": cache.batch_size if cache is not None else 0, "mode": mode, "repeat": repeat, **baseline, **peak,
        "persistent_cache_bytes": cache.storage_report()["bytes"] if cache is not None else 0,
    }

def clear_unused_cuda_allocations(device):
    if device.type == "cuda":
        sync(device)
        torch.cuda.empty_cache()

clock = time.perf_counter_ns

@torch.inference_mode()
def measure_native_repeat(model, recorded, device, measured_frames, repeat):
    clear_unused_cuda_allocations(device)
    reset_one = torch.ones(1, dtype=torch.bool, device=device)
    keep_one = torch.zeros_like(reset_one)
    cache = model.init_cache(batch_size=1)
    generator = torch.Generator(device=device).manual_seed(SEED + repeat)
    rows = []
    for index in range(CAPACITY + measured_frames):
        if index == CAPACITY:
            baseline = memory_start(device)

        t0 = clock()
        cpu_game = tensor_rows([recorded[index]])
        t1 = clock()
        game = move_game(cpu_game, device)
        sync(device)
        t2 = clock()
        output = model.step(
            **inputs(game), cache=cache, reset_mask=reset_one if index == 0 else keep_one,
            temperature=1.0, generator=generator,
        )
        sync(device)
        t3 = clock()
        packed = output.controller.as_packed_tensor()
        sync(device)
        t4 = clock()
        host_controller = packed.cpu()
        t5 = clock()
        host_action = host_controller[0].tolist()  # Recording sink.
        t6 = clock()

        if index >= CAPACITY:
            rows.append({
                "workload": "recorded_continuous", "mode": "native_sampled_step", "repeat": repeat,
                "clip_start": 0, "frame": index, "context_frames": CAPACITY,
                "preprocess_ms": (t1 - t0) / 1e6,
                "h2d_stage_ms": (t2 - t1) / 1e6,
                "model_sample_codec_ms": (t3 - t2) / 1e6,
                "pack_controller_ms": (t4 - t3) / 1e6,
                "d2h_stage_ms": (t5 - t4) / 1e6,
                "host_postprocess_ms": (t6 - t5) / 1e6,
                "wall_ms": (t6 - t0) / 1e6,
            })
        del cpu_game, game, output, packed, host_controller, host_action

    mem = memory_result(device, baseline, cache, "recorded_continuous", "native_sampled_step", repeat)
    assert int(cache.valid_length[0]) == CAPACITY
    return rows, mem


@torch.inference_mode()
def measure_comparison_repeat(model, clips, device, workload, batch, variant, repeat):
    gc.collect()
    clear_unused_cuda_allocations(device)
    cache = model.init_cache(batch_size=batch) if variant != "full_recompute" else None
    yes = torch.ones(batch, dtype=torch.bool, device=device)
    no = torch.zeros_like(yes)
    groups = lane_groups(workload, batch)

    def request(history, length):
        return history.prefix(0, length) if variant == "full_recompute" else history.frame(length - 1)

    rows = []
    with cache_implementation(model, variant):
        history = clips.select(groups[0])
        for length in range(1, CAPACITY + 1):
            decision(model, variant, request(history, length), cache, yes if length == 1 else no)
        sync(device)
        baseline = memory_start(device)
        for ids in groups:
            history = clips.select(ids)
            for length in range(1, CAPACITY + 1):
                game = request(history, length)
                reset = yes if length == 1 else no
                sync(device)
                started_call = clock()
                output = decision(model, variant, game, cache, reset)
                packed = output.controller.as_packed_tensor()
                sync(device)
                elapsed = (clock() - started_call) / 1e6
                rows.append({
                    "workload": workload, "batch_size": batch, "variant": variant,
                    "repeat": repeat, "group": group_id(ids), "context_frames": length,
                    "wall_ms": elapsed,
                })
                del output, packed, game
    peak = {
        "workload": workload, "batch_size": batch, "variant": variant, "repeat": repeat,
        **baseline,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "persistent_cache_bytes": cache.storage_report()["bytes"] if cache is not None else 0,
    }
    return rows, peak


def profile_native(model, trace, device, run_dir):
    from torch.profiler import ProfilerActivity, profile, record_function

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with torch.inference_mode():
        cache = model.init_cache(batch_size=1)
        generator = torch.Generator(device=device).manual_seed(SEED)
        for index in range(CAPACITY):
            model.step(**inputs(trace.frame(index)), cache=cache, generator=generator)
        sync(device)
        with profile(activities=activities) as prof:
            for index in range(CAPACITY, CAPACITY + 8):
                with record_function("faynt_native_sampled_step"):
                    model.step(**inputs(trace.frame(index)), cache=cache, generator=generator)
            sync(device)
        del cache
    prof.export_chrome_trace(str(run_dir / "native_profile.json"))

@torch.inference_mode()
def profile_matched(model, clips, device, run_dir, workload, batch, variant, context):
    from torch.profiler import ProfilerActivity, profile, record_function
    groups = lane_groups(workload, batch)
    # One group per trace keeps the profiles small and exactly matched across paths.
    ids = groups[0]
    history = clips.select(ids)
    yes = torch.ones(batch, dtype=torch.bool, device=device)
    no = torch.zeros_like(yes)
    with cache_implementation(model, variant):
        cache = model.init_cache(batch_size=batch) if variant != "full_recompute" else None
        for length in range(1, context + 1):
            game = history.prefix(0, length) if variant == "full_recompute" else history.frame(length - 1)
            decision(model, variant, game, cache, yes if length == 1 else no)
        # Four independent caches measure the same final decision repeatedly.
        caches = []
        games = []
        for _ in range(4):
            cache = model.init_cache(batch_size=batch) if variant != "full_recompute" else None
            if cache is not None:
                for index in range(context - 1):
                    decision(model, variant, history.frame(index), cache, yes if index == 0 else no)
            caches.append(cache)
            games.append(history.prefix(0, context) if variant == "full_recompute" else history.frame(context - 1))
        sync(device)
        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities) as prof:
            for game, cache in zip(games, caches):
                with record_function("matched_decision"):
                    output = decision(model, variant, game, cache, no)
                    packed = output.controller.as_packed_tensor()
                    sync(device)
                del output, packed
    tag = f"{workload}_b{batch}_h{context}_{variant}"
    path = run_dir / "profiles" / f"{tag}.json"
    path.parent.mkdir(exist_ok=True)
    prof.export_chrome_trace(str(path))
    operators = []
    for event in prof.key_averages():
        operators.append({
            "workload": workload, "batch_size": batch, "context_frames": context,
            "variant": variant, "operator": event.key, "calls": event.count,
            "self_cpu_ms": event.self_cpu_time_total / 1000,
            "cpu_total_ms": event.cpu_time_total / 1000,
            "self_device_ms": getattr(event, "self_device_time_total", 0) / 1000,
        })
    events = json.loads(path.read_text())["traceEvents"]
    spans = [e for e in events if e.get("cat") == "user_annotation" and e.get("name") == "matched_decision"]
    row = {
        "workload": workload, "batch_size": batch, "context_frames": context,
        "variant": variant, "group": group_id(ids), "profiled_calls": len(spans),
        "trace": str(path.relative_to(run_dir)),
    }
    for name, category in (("aten::item", "cpu_op"), ("cudaStreamSynchronize", "cuda_runtime"),
                           ("cudaDeviceSynchronize", "cuda_runtime")):
        inside = [e for e in events if e.get("name") == name and e.get("cat") == category
                  and any(s["ts"] <= e["ts"] < s["ts"] + s["dur"] for s in spans)]
        row[name + "_per_call"] = len(inside) / len(spans)
        row[name + "_cpu_ms_per_call"] = sum(e.get("dur", 0) for e in inside) / (1000 * len(spans))
    return row, operators

def summarize(rows, label, repeat="all"):
    elapsed = np.asarray([row["wall_ms"] for row in rows], dtype=np.float64)
    p50, p95, p99 = np.percentile(elapsed, [50, 95, 99])
    mean = float(elapsed.mean())
    batch_size = rows[0].get("batch_size", 1)
    return {
        "workload": rows[0]["workload"],
        "variant": rows[0].get("variant", rows[0].get("mode")), "repeat": repeat,
        "batch_size": batch_size, "context_band": label, "samples": len(rows),
        "mean_ms": mean, "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99),
        "estimated_decisions_per_s": batch_size * 1000 / mean,
    }


def summarize_groups(rows, repeats, *, comparison=False):
    summary = [summarize(rows, "all")]
    for repeat in range(1, repeats + 1):
        summary.append(summarize([row for row in rows if row["repeat"] == repeat], "all", repeat))
    if comparison:
        for lo, hi in BANDS:
            band = [row for row in rows if lo <= row["context_frames"] <= hi]
            summary.append(summarize(band, f"{lo}-{hi}"))
    return summary


def report_parity(run_dir, rows, batch_size):
    save_csv(run_dir / "prefix_parity.csv", rows)
    failures = [row for row in rows if not row["pass"]]
    print(f"Through batch {batch_size}: {len(rows)} prefix comparisons, {len(failures)} failures.", flush=True)
    return len(failures)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:N")
    parser.add_argument("--batch-sizes", nargs="+", type=int, choices=(1, 8), default=[1, 8])
    parser.add_argument("--workloads", nargs="+", choices=("original", "expanded"), default=["original", "expanded"])
    parser.add_argument("--profile-contexts", nargs="+", type=int, choices=(32, 256), default=[32, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--native-measured-frames", type=int, default=768)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--check-only", action="store_true", help="Run correctness checks without timing")
    parser.add_argument("--profile", action="store_true", help="Profile native sampling and all matched paths after timing")
    parser.add_argument("--output-dir", type=Path, help="New or empty run directory")
    parser.add_argument("--asset-cache", type=Path, default=Path.home() / ".cache" / "hpml-faynt")
    parser.add_argument("--model-dir", type=Path, help="Use verified model files from this directory")
    parser.add_argument("--replay-file", type=Path, help="Use a verified local copy of the pinned replay")
    args = parser.parse_args()
    if args.repeats < 1 or not 1 <= args.native_measured_frames <= 1868 - CAPACITY or args.cpu_threads < 1:
        parser.error("Use positive repeats and CPU threads, and 1–1612 native measured frames.")
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error("Specify each batch size once.")
    if len(set(args.workloads)) != len(args.workloads) or len(set(args.profile_contexts)) != len(args.profile_contexts):
        parser.error("Specify each workload and profile context once.")
    if args.check_only and args.profile:
        parser.error("--profile requires a timing run.")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise SystemExit("Use --device cpu or --device cuda:0")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable. Use --device cpu for the local check.")
        torch.cuda.set_device(device)
        hardware = torch.cuda.get_device_name(device)
    else:
        torch.set_num_threads(args.cpu_threads)
        hardware = f"{platform.machine()} CPU"
    torch.set_float32_matmul_precision("highest")
    started = datetime.now(timezone.utc)
    run_dir = args.output_dir or Path("output/c00") / started.strftime("%Y%m%dT%H%M%S_%fZ")
    if run_dir.exists() and (not run_dir.is_dir() or any(run_dir.iterdir())):
        raise SystemExit(f"Output path must be a new or empty directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} ({hardware}); output: {run_dir}", flush=True)

    scripts = Path(__file__).resolve().parent
    manifest = {
        "harness": "faynt-c00-cli-v2", "started_utc": started.isoformat(),
        "source_sha256": {name: hashlib.sha256((scripts / name).read_bytes()).hexdigest()
                          for name in ("bench_faynt.py", "faynt_fixture.py", "faynt_policy.py",
                                       "plot_faynt.py", "requirements-faynt.txt")},
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
        "device": str(device), "hardware": hardware, "torch_cpu_threads": torch.get_num_threads(),
        "nvidia_driver": driver_version() if device.type == "cuda" else None,
        "packages": {name: version(name) for name in PACKAGES},
        "ubjson_native_extension": ubjson.EXTENSION_ENABLED,
        "model_id": MODEL_ID, "model_revision": MODEL_REV, "model_files_sha256": MODEL_FILES,
        "precision": "FP32 weights, compute, and cache", "seed": SEED,
        "clip_starts": CLIP_STARTS, "capacity": CAPACITY, "batch_sizes": args.batch_sizes,
        "repeats": args.repeats, "native_measured_frames": args.native_measured_frames,
        "check_only": args.check_only, "profile_requested": args.profile,
        "logit_tolerance": {"atol": ATOL, "rtol": RTOL},
        "workloads": args.workloads, "profile_contexts": args.profile_contexts,
        "variants": MODES, "lifecycle_steps": LIFECYCLE_STEPS,
        "lane_groups": {f"{w}_batch{b}": lane_groups(w, b) for w in args.workloads for b in args.batch_sizes},
        "change": "Vectorize chronological ring gathering only; preserve other native operations.",
        "comparison_timing": "Device-resident input to completed packed greedy controller per batch",
        "native_timing": "Unpaced native sampling through host controller formatting, with stage fences",
    }
    save_json(run_dir / "manifest.json", manifest)
    model = load_model(args.asset_cache, args.model_dir, device)
    trace_length = max(CAPACITY + args.native_measured_frames, max(CLIP_STARTS) + CAPACITY, 2 * CAPACITY + 1)
    recorded, trace_cpu, manifest["replay"] = load_replay(args.asset_cache, args.replay_file, trace_length)
    save_json(run_dir / "manifest.json", manifest)
    trace = Trace(move_game(trace_cpu, device))
    save_json(run_dir / "synthetic_smoke.json", synthetic_smoke(model, device))
    save_json(run_dir / "native_examples.json", native_examples(model, trace, device))
    save_json(run_dir / "cache_checks.json", check_cache_lifecycle(model, trace, device))

    clips_cpu, fixtures = load_workloads(args.asset_cache, LIFECYCLE_STEPS, args.replay_file)
    manifest.update(fixtures)
    clips = Trace(move_game(clips_cpu.tensors, device))
    save_json(run_dir / "gather_storage_check.json", check_gather_storage(model, device))
    parity, lifecycle = [], []
    for batch_size in args.batch_sizes:
        parity.extend(check_comparison(model, clips, batch_size, device))
        report_parity(run_dir, parity, batch_size)
        lifecycle.extend(check_continuous(model, clips, batch_size, device))
        save_csv(run_dir / "lifecycle_parity.csv", lifecycle)
    resets = [check_independent_reset(model, clips, variant, device)
              for variant in ("cached_native", "cached_gather")]
    save_json(run_dir / "reset_checks.json", resets)
    manifest["checks"] = {
        "prefix_rows": len(parity), "lifecycle_rows": len(lifecycle),
        "prefix_failures": sum(not row["pass"] for row in parity),
        "lifecycle_failures": sum(not row["pass"] for row in lifecycle),
        "independent_resets_passed": all(row["pass"] for row in resets),
    }
    save_json(run_dir / "manifest.json", manifest)
    if not all(row["pass"] for row in parity + lifecycle + resets):
        raise SystemExit("Output parity failed. Inspect the saved checks before timing.")
    if args.check_only:
        manifest["status"] = "checks_passed"
        save_json(run_dir / "manifest.json", manifest)
        return
    del clips

    del trace
    native, memory = [], []
    for repeat in range(1, args.repeats + 1):
        samples, peak = measure_native_repeat(model, recorded, device, args.native_measured_frames, repeat)
        native.extend(samples)
        memory.append(peak)
        print(f"Native timing repeat {repeat}/{args.repeats} complete.", flush=True)
    save_csv(run_dir / "native_timings.csv", native)
    summary = summarize_groups(native, args.repeats)
    stages = [key for key in native[0] if key.endswith("_ms") and key != "wall_ms"]
    stage_summary = []
    for stage in stages:
        values = [row[stage] for row in native]
        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        stage_summary.append({"stage": stage, "mean_ms": float(np.mean(values)),
                              "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99)})
    save_csv(run_dir / "native_stage_summary.csv", stage_summary)
    clips = Trace(move_game(clips_cpu.tensors, device))
    comparison, matched_memory = [], []
    for workload in args.workloads:
        for batch_size in args.batch_sizes:
            by_mode = {mode: [] for mode in MODES}
            for repeat in range(1, args.repeats + 1):
                shift = (repeat - 1) % len(MODES)
                for mode in MODES[shift:] + MODES[:shift]:
                    samples, peak = measure_comparison_repeat(
                        model, clips, device, workload, batch_size, mode, repeat,
                    )
                    by_mode[mode].extend(samples)
                    comparison.extend(samples)
                    matched_memory.append(peak)
                    save_csv(run_dir / "matched_timings.csv", comparison)
                    save_csv(run_dir / "matched_memory.csv", matched_memory)
                print(f"{workload}, batch {batch_size}, repeat {repeat}/{args.repeats} complete.", flush=True)
            for rows in by_mode.values():
                summary.extend(summarize_groups(rows, args.repeats, comparison=True))
    save_csv(run_dir / "timing_summary.csv", summary)
    changes = []
    for workload in args.workloads:
        for batch_size in args.batch_sizes:
            means = {row["variant"]: row["mean_ms"] for row in summary
                     if row["workload"] == workload and row["batch_size"] == batch_size
                     and row["repeat"] == row["context_band"] == "all"}
            changes.append({
                "workload": workload, "batch_size": batch_size,
                "native_vs_full_latency_change_pct": 100 * (means["cached_native"] / means["full_recompute"] - 1),
                "gather_vs_native_latency_change_pct": 100 * (means["cached_gather"] / means["cached_native"] - 1),
            })
    save_csv(run_dir / "latency_changes.csv", changes)
    save_csv(run_dir / "memory.csv", memory)
    if args.profile:
        trace = Trace(move_game(trace_cpu, device))
        profile_native(model, trace, device, run_dir)
        del trace
        profiles, operators = [], []
        for workload in args.workloads:
            for batch_size in args.batch_sizes:
                for context in args.profile_contexts:
                    for mode in MODES:
                        row, events = profile_matched(
                            model, clips, device, run_dir, workload, batch_size, mode, context,
                        )
                        profiles.append(row)
                        operators.extend(events)
                        save_csv(run_dir / "profile_summary.csv", profiles)
                        save_csv(run_dir / "profile_operators.csv", operators)
        manifest["profile_traces"] = len(profiles)
    manifest.update({"native_timing_rows": len(native), "timed_calls": len(comparison),
                     "memory_records": len(matched_memory), "status": "complete"})
    save_json(run_dir / "manifest.json", manifest)
    for row in summary:
        if row["repeat"] == row["context_band"] == "all":
            print(f"{row['workload']} batch {row['batch_size']} {row['variant']}: "
                  f"mean {row['mean_ms']:.2f} ms, p99 {row['p99_ms']:.2f} ms, "
                  f"{row['estimated_decisions_per_s']:.1f} estimated decisions/s")


if __name__ == "__main__":
    main()
