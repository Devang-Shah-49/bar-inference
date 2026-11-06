#!/usr/bin/env python3
"""Run the Faynt C00 checks and benchmark and write per-run evidence."""

import argparse
import csv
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

from faynt_fixture import Trace, batch_game, inputs, load_replay, move_game, tensor_rows
from faynt_policy import (
    ATOL, CAPACITY, MODEL_FILES, MODEL_ID, MODEL_REV, RTOL, SEED, cached_latest,
    check_cache_lifecycle, check_comparison, full_latest, load_model, native_examples,
    synthetic_smoke,
)

CLIP_STARTS = (64, 640)
BANDS = ((1, 32), (33, 128), (129, CAPACITY))
MODES = ("full_latest", "cached_latest")
PACKAGES = ("transformers", "safetensors", "PyYAML", "melee", "py-ubjson",
            "numpy", "huggingface-hub", "pyenet-vladfi")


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
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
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
def measure_comparison_repeat(model, trace, device, clip_starts, batch_size, mode, repeat):
    clear_unused_cuda_allocations(device)
    reset = torch.ones(batch_size, dtype=torch.bool, device=device)
    keep = torch.zeros_like(reset)
    use_cache = mode == "cached_latest"
    cache = model.init_cache(batch_size=batch_size) if use_cache else None

    def request(start, index):
        game = trace.frame(index) if use_cache else trace.prefix(start, index + 1)
        return batch_game(game, batch_size)

    def decision(game, first):
        if use_cache:
            return cached_latest(model, game, cache, reset if first else keep)
        return full_latest(model, game)

    # Exercise the path before resetting the peak-memory counters and the clip history.
    warm_start = clip_starts[0]
    for index in range(warm_start, warm_start + CAPACITY):
        decision(request(warm_start, index), index == warm_start)
    sync(device)
    baseline = memory_start(device)
    rows = []
    for start in clip_starts:
        for index in range(start, start + CAPACITY):
            game = request(start, index)
            sync(device)
            started_call = clock()
            output = decision(game, index == start)
            packed = output.controller.as_packed_tensor()
            sync(device)
            ended_call = clock()
            rows.append({
                "workload": "recorded_growing_prefix", "batch_size": batch_size, "mode": mode, "repeat": repeat,
                "clip_start": start, "frame": index, "context_frames": index - start + 1,
                "wall_ms": (ended_call - started_call) / 1e6,
            })
            del output, packed, game
    memory = memory_result(device, baseline, cache, "recorded_growing_prefix", mode, repeat)
    memory["batch_size"] = batch_size
    return rows, memory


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

def summarize(rows, label, repeat="all"):
    elapsed = np.asarray([row["wall_ms"] for row in rows], dtype=np.float64)
    p50, p95, p99 = np.percentile(elapsed, [50, 95, 99])
    mean = float(elapsed.mean())
    batch_size = rows[0].get("batch_size", 1)
    return {
        "workload": rows[0]["workload"], "mode": rows[0]["mode"], "repeat": repeat,
        "batch_size": batch_size, "context_group": label, "samples": len(rows),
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
    save_csv(run_dir / f"batch{batch_size}_parity.csv", rows)
    failures = [row for row in rows if not row["pass"]]
    paired = sum(row["check"] == "full_latest_vs_cached" for row in rows)
    print(f"Batch {batch_size}: {paired} paired checks, {len(rows) - paired} stock-forward checks, "
          f"{len(failures)} failures.", flush=True)
    if failures:
        print(f"First failing row: {failures[0]}", flush=True)
    return {"paired_checks": paired, "stock_forward_checks": len(rows) - paired, "failures": len(failures)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:N")
    parser.add_argument("--batch-sizes", nargs="+", type=int, choices=(1, 8), default=[1, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--native-measured-frames", type=int, default=768)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--check-only", action="store_true", help="Run correctness checks without timing")
    parser.add_argument("--profile", action="store_true", help="Capture eight separate native steps")
    parser.add_argument("--output-dir", type=Path, help="New or empty run directory")
    parser.add_argument("--asset-cache", type=Path, default=Path.home() / ".cache" / "hpml-faynt")
    parser.add_argument("--model-dir", type=Path, help="Use verified model files from this directory")
    parser.add_argument("--replay-file", type=Path, help="Use a verified local copy of the pinned replay")
    args = parser.parse_args()
    if args.repeats < 1 or not 1 <= args.native_measured_frames <= 1868 - CAPACITY or args.cpu_threads < 1:
        parser.error("Use positive repeats and CPU threads, and 1–1612 native measured frames.")
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error("Specify each batch size once.")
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
        "harness": "faynt-c00-cli-v1", "started_utc": started.isoformat(),
        "source_sha256": {name: hashlib.sha256((scripts / name).read_bytes()).hexdigest()
                          for name in ("bench_faynt.py", "faynt_fixture.py", "faynt_policy.py")},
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
        "batch_contents": "Identical recorded history in every lane",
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

    manifest["parity"] = {}
    for batch_size in args.batch_sizes:
        rows = check_comparison(model, trace, batch_size, CLIP_STARTS, device)
        manifest["parity"][str(batch_size)] = report_parity(run_dir, rows, batch_size)
        save_json(run_dir / "manifest.json", manifest)
    if any(result["failures"] for result in manifest["parity"].values()):
        raise SystemExit("Action parity failed. Inspect the parity CSVs before timing.")
    if args.check_only:
        return

    del trace
    native, memory, comparison = [], [], []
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
    trace = Trace(move_game(trace_cpu, device))
    for batch_size in args.batch_sizes:
        by_mode = {mode: [] for mode in MODES}
        for repeat in range(1, args.repeats + 1):
            for mode in (MODES if repeat % 2 else MODES[::-1]):
                samples, peak = measure_comparison_repeat(model, trace, device, CLIP_STARTS, batch_size, mode, repeat)
                by_mode[mode].extend(samples)
                memory.append(peak)
            print(f"Batch {batch_size} timing repeat {repeat}/{args.repeats} complete.", flush=True)
        for rows in by_mode.values():
            comparison.extend(rows)
            summary.extend(summarize_groups(rows, args.repeats, comparison=True))
    save_csv(run_dir / "comparison_timings.csv", comparison)
    save_csv(run_dir / "timing_summary.csv", summary)
    save_csv(run_dir / "memory.csv", memory)
    if args.profile:
        profile_native(model, trace, device, run_dir)
    manifest.update({"native_timing_rows": len(native), "comparison_timing_rows": len(comparison)})
    save_json(run_dir / "manifest.json", manifest)
    for row in summary:
        if row["repeat"] == row["context_group"] == "all":
            print(f"Batch {row['batch_size']} {row['mode']}: mean {row['mean_ms']:.2f} ms, "
                  f"p99 {row['p99_ms']:.2f} ms, {row['estimated_decisions_per_s']:.1f} estimated decisions/s")


if __name__ == "__main__":
    main()
