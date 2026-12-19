"""C03 step 5: one-game decision latency with the history in vLLM, against the eager B04 stream.

Workload and cadence follow C01:

  - Recordings: trace_data01 (Great Divide) and trace_pinewood (Pinewood Derby).
  - Phases early / middle / late, from the recordings' C01 endpoints.
  - 254 context observations: the first 234 are fed without timing (snapshots plus the recorded
    feedback), then 20 paced warm-up decisions.
  - Then `--measured` paced steady decisions at 2 Hz, batch one, greedy, FP32.
  - Response time runs from the scheduled release to the serialized orders, so it includes
    queue wait. That is C01's boundary.

Every path goes through the same C02 backend interface (observe / commit / state, then C02's greedy
decoder), so only the history computation and its host-side preparation differ:

  eager_cuda          C02 StreamBackend (B04 HistoryStream, key/value cache) on cuda:0
  eager_cpu           the same on CPU (C01 found CPU faster at batch one)
  vllm_full           VllmBackend: whole episode re-encoded every decision (step 4)
  vllm_stream         VllmStreamBackend: each token embedded once, mask table appended
  vllm_stream_inproc  the same with vLLM's engine core inside this process
  vllm_stream_b16     vllm_stream with 16-token KV blocks (default 64), so prefix-cache hits
                      land every 16 tokens

Each path runs in its own subprocess, so startup time and GPU memory are measured in isolation.
The reported hidden-state and order differences are against eager_cuda.

    python scripts/c03/latency.py --inputs tmp/c01-inputs --output-dir tmp/c03-latency
    python scripts/c03/latency.py --inputs tmp/c01-inputs --output-dir tmp/c03-quick \\
        --clips trace_data01.json --phases early --measured 20 --no-pace
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
C02 = HERE.parent / "c02"
STRIDE = 15
PATHS = {
    "eager_cuda": {"backend": "stream", "device": "cuda:0", "env": {}},
    "eager_cpu": {"backend": "stream", "device": "cpu", "env": {}},
    "vllm_full": {"backend": "vllm", "device": "cuda:0", "env": {}},
    "vllm_stream": {"backend": "vllm_stream", "device": "cuda:0", "env": {}},
    "vllm_stream_inproc": {"backend": "vllm_stream", "device": "cuda:0", "env": {"C03_VLLM_INPROC": "1"}},
    "vllm_stream_b16": {"backend": "vllm_stream", "device": "cuda:0", "env": {"C03_VLLM_BLOCK_SIZE": "16"}},
}
STAGES = ("feedback_ms", "observe_ms", "history_ms", "decoder_ms", "payload_ms")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")


# --------------------------------------------------------------------------- worker


def worker(args):
    import psutil
    import torch

    sys.path[:0] = [str(args.inputs), str(C02), str(HERE)]
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    path = PATHS[args.path]
    device = torch.device(path["device"])
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    import parity_reference as R
    from bar_policy import history_model as HM
    from parity_study import CONFIGS, RecordedClip

    if path["backend"].startswith("vllm"):
        import vllm_backend

        vllm_backend.register(R.BACKENDS)
    backend_class = R.BACKENDS[path["backend"]]
    file, window, _ = CONFIGS[args.config]
    policy, fspec, aspec, _ = HM.load_checkpoint(args.inputs / file, str(device))
    policy.history.window = window
    fence = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)

    def used_gpu_mib():
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info(0)
        return (total - free) / 2**20

    info = {"path": args.path, "backend": path["backend"], "host_device": str(device), "config": args.config,
            "window": window, "gpu_used_before_mib": used_gpu_mib()}
    start = time.perf_counter()
    probe = backend_class(policy, fspec, aspec, None)  # starts the vLLM engine, if any
    info["backend_ready_s"] = round(time.perf_counter() - start, 2)
    engine = getattr(probe, "engine", None)
    if engine is not None:
        info["engine_startup_s"] = round(engine.startup_s, 2)
    info["gpu_used_after_start_mib"] = used_gpu_mib()

    out = Path(args.out)
    rows, hidden, orders = [], [], []
    interval = int(1e9 / args.hz)
    for clip_name in args.clips:
        clip = RecordedClip(args.inputs / clip_name)
        endpoints = clip.data["endpoints"]
        for phase in args.phases:
            first = endpoints[phase][0]
            frames = list(range(first - args.context * STRIDE, first + args.measured * STRIDE, STRIDE))
            for repeat in range(1, args.repeats + 1):
                backend = backend_class(policy, fspec, aspec, clip.map_name)
                previous = None

                def feed(frame):
                    committed = requested = 0
                    if previous is not None:
                        enc = backend.current_enc()
                        for command in clip.preceding(previous, frame):
                            requested += 1
                            targets, _ = aspec.encode(enc, command)
                            if targets is not None:
                                backend.commit(targets)
                                committed += 1
                    return requested, committed

                prefill = args.context - args.warmup
                cold = time.perf_counter()
                for frame in frames[:prefill]:
                    feed(frame)
                    backend.observe(clip.row(frame))
                    previous = frame
                fence()
                cold_ms = (time.perf_counter() - cold) * 1e3

                origin = time.perf_counter_ns() + 20_000_000
                for index, frame in enumerate(frames[prefill:]):
                    due = origin + index * interval
                    if args.pace:
                        remaining = (due - time.perf_counter_ns()) / 1e9
                        if remaining > 0:
                            time.sleep(remaining)
                    t = [time.perf_counter_ns()]
                    requested, committed = feed(frame)
                    fence()
                    t.append(time.perf_counter_ns())
                    encoded = backend.observe(clip.row(frame))
                    fence()
                    t.append(time.perf_counter_ns())
                    state = backend.state()
                    fence()
                    t.append(time.perf_counter_ns())
                    fields = R.greedy(backend)
                    order = aspec.decode(encoded, fields)
                    fence()
                    t.append(time.perf_counter_ns())
                    payload = json.dumps({"orders": [order]}, allow_nan=False).encode()
                    t.append(time.perf_counter_ns())
                    previous = frame
                    row = {
                        "path": args.path, "clip": clip_name, "phase": phase, "repeat": repeat,
                        "index": index - args.warmup, "sample_phase": "warmup" if index < args.warmup else "steady",
                        "frame": frame, "units": len(encoded.unit_ids),
                        "feedback_requested": requested, "feedback_committed": committed,
                        **{stage: (b - a) / 1e6 for stage, a, b in zip(STAGES, t, t[1:])},
                        "service_ms": (t[-1] - t[0]) / 1e6,
                        "queue_wait_ms": max(0, t[0] - due) / 1e6 if args.pace else 0.0,
                        "response_ms": (t[-1] - (due if args.pace else t[0])) / 1e6,
                        "serialized_bytes": len(payload),
                    }
                    if engine is not None:
                        row.update(engine.last)
                    rows.append(row)
                    hidden.append(state["h"][0].detach().float().cpu())
                    orders.append({"clip": clip_name, "phase": phase, "repeat": repeat, "index": row["index"],
                                   "order": order})
                info.setdefault("cold_prefill_ms", {})[f"{clip_name}/{phase}/{repeat}"] = round(cold_ms, 1)
                print(f"[{args.path}] {clip_name} {phase} r{repeat}: "
                      f"median {sorted(r['response_ms'] for r in rows[-args.measured:])[args.measured // 2]:.2f} ms",
                      flush=True)

    if device.type == "cuda":
        info["host_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    info["gpu_used_end_mib"] = used_gpu_mib()
    proc = psutil.Process()
    info["rss_mib"] = proc.memory_info().rss / 2**20
    info["rss_with_children_mib"] = (proc.memory_info().rss + sum(
        c.memory_info().rss for c in proc.children(recursive=True))) / 2**20
    if engine is not None:
        info["engine"] = engine.stats()
    with open(out / "timings.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    torch.save(torch.stack(hidden), out / "hidden.pt")
    with open(out / "orders.jsonl", "w") as handle:
        for entry in orders:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
    write_json(out / "worker.json", info)


# --------------------------------------------------------------------------- orchestration


def spawn(log_path, command, env, timeout):
    with open(log_path, "w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code = "timeout"
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return code


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summarize(run_dir, paths, deadline_ms):
    import torch

    timings, workers = {}, {}
    for path in paths:
        folder = run_dir / path
        if (folder / "timings.csv").exists():
            with open(folder / "timings.csv") as handle:
                timings[path] = [dict(r) for r in csv.DictReader(handle)]
            workers[path] = json.loads((folder / "worker.json").read_text())

    def num(row, key):
        value = row.get(key)
        return float(value) if value not in (None, "") else None

    summary = []
    for path, rows in timings.items():
        steady = [r for r in rows if r["sample_phase"] == "steady"]
        groups = {}
        for r in steady:
            groups.setdefault((r["clip"], r["phase"]), []).append(r)
        groups[("all", "all")] = steady
        for (clip, phase), group in groups.items():
            response = [num(r, "response_ms") for r in group]
            entry = {"path": path, "clip": clip, "phase": phase, "decisions": len(group),
                     "response_mean_ms": sum(response) / len(response),
                     "response_p50_ms": percentile(response, 0.5), "response_p99_ms": percentile(response, 0.99),
                     "response_max_ms": max(response), "deadline_misses": sum(v > deadline_ms for v in response)}
            for stage in STAGES + ("table_ms", "generate_ms"):
                values = [num(r, stage) for r in group if num(r, stage) is not None]
                if values:
                    entry[f"{stage[:-3]}_mean_ms"] = sum(values) / len(values)
            prompt = [num(r, "prompt_tokens") for r in group if num(r, "prompt_tokens") is not None]
            if prompt:
                cached = [num(r, "cached_tokens") for r in group]
                entry["prompt_tokens_mean"] = sum(prompt) / len(prompt)
                entry["prompt_tokens_max"] = max(prompt)
                entry["cached_fraction"] = sum(cached) / sum(prompt)
            summary.append(entry)

    # Agreement with eager_cuda, decision by decision.
    agreement = {}
    if "eager_cuda" in timings:
        base_orders = (run_dir / "eager_cuda" / "orders.jsonl").read_text().splitlines()
        base_h = torch.load(run_dir / "eager_cuda" / "hidden.pt")
        for path in timings:
            orders = (run_dir / path / "orders.jsonl").read_text().splitlines()
            h = torch.load(run_dir / path / "hidden.pt")
            if len(orders) != len(base_orders):
                agreement[path] = {"error": "different number of decisions"}
                continue
            diff = (h - base_h).abs().amax(-1)
            agreement[path] = {"decisions": len(orders),
                               "orders_equal": sum(a == b for a, b in zip(orders, base_orders)) / len(orders),
                               "max_hidden_diff": float(diff.max()), "median_hidden_diff": float(diff.median())}
    return summary, workers, agreement


def markdown(results, summary, workers, agreement):
    fmt = lambda v, p=2: "" if v is None else f"{v:.{p}f}"  # noqa: E731
    lines = ["# C03 step 5: decision latency with the history in vLLM", "",
             f"Config {results['config']}, {results['measured']} steady decisions per recording/phase/repeat, "
             f"{'paced at 2 Hz' if results['pace'] else 'not paced'}, deadline {results['deadline_ms']} ms. "
             f"{results['environment']}", "",
             "## All recordings and phases", "",
             "| Path | Decisions | Mean ms | p50 | p99 | Max | Misses | Observe | History | of which table / generate | Decoder | Cached prompt tokens | Mean / max prompt tokens |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for s in summary:
        if s["clip"] != "all":
            continue
        table = (f"{fmt(s.get('table_mean_ms'))} / {fmt(s.get('generate_mean_ms'))}"
                 if s.get("generate_mean_ms") is not None else "")
        cached = f"{100 * s['cached_fraction']:.0f}%" if "cached_fraction" in s else ""
        prompt = (f"{s['prompt_tokens_mean']:.0f} / {s['prompt_tokens_max']:.0f}" if "prompt_tokens_mean" in s else "")
        lines.append(f"| {s['path']} | {s['decisions']} | {fmt(s['response_mean_ms'])} | {fmt(s['response_p50_ms'])} | "
                     f"{fmt(s['response_p99_ms'])} | {fmt(s['response_max_ms'])} | {s['deadline_misses']} | "
                     f"{fmt(s.get('observe_mean_ms'))} | {fmt(s.get('history_mean_ms'))} | {table} | "
                     f"{fmt(s.get('decoder_mean_ms'))} | {cached} | {prompt} |")
    lines += ["", "## Mean / p99 response by recording and phase (ms)", ""]
    paths = [p for p in results["paths"] if p in workers]
    lines += ["| Recording / phase | " + " | ".join(paths) + " |", "|---|" + "---:|" * len(paths)]
    keys = sorted({(s["clip"], s["phase"]) for s in summary if s["clip"] != "all"})
    for clip, phase in keys:
        cells = []
        for path in paths:
            s = next((x for x in summary if x["path"] == path and x["clip"] == clip and x["phase"] == phase), None)
            cells.append(f"{fmt(s['response_mean_ms'])} / {fmt(s['response_p99_ms'])}" if s else "")
        lines.append(f"| {clip.replace('trace_', '').replace('.json', '')} / {phase} | " + " | ".join(cells) + " |")
    lines += ["", "## Startup, memory, agreement with eager_cuda", "",
              "| Path | Ready s | Engine startup s | GPU used after start / end MiB | RSS incl. children MiB | Orders equal | Max hidden diff |",
              "|---|---:|---:|---|---:|---:|---:|"]
    for path in paths:
        w, a = workers[path], agreement.get(path, {})
        equal = f"{100 * a['orders_equal']:.1f}%" if "orders_equal" in a else a.get("error", "")
        diff = f"{a['max_hidden_diff']:.2e}" if "max_hidden_diff" in a else ""
        lines.append(f"| {path} | {w.get('backend_ready_s')} | {w.get('engine_startup_s', '')} | "
                     f"{fmt(w.get('gpu_used_after_start_mib'), 0)} / {fmt(w.get('gpu_used_end_mib'), 0)} | "
                     f"{fmt(w.get('rss_with_children_mib'), 0)} | {equal} | {diff} |")
    failed = {p: r for p, r in results["runs"].items() if r.get("status") != "ok"}
    if failed:
        lines += ["", "## Failed paths", ""] + [f"- {p}: {r.get('status')} (see logs/{p}.log.txt)" for p, r in failed.items()]
    return "\n".join(lines) + "\n"


def main_run(args):
    run_dir = args.output_dir
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "logs").mkdir()
    env_text = f"Python {platform.python_version()}"
    try:
        import torch
        import vllm

        env_text += f", torch {torch.__version__}, vLLM {vllm.__version__}"
        if torch.cuda.is_available():
            env_text += f", {torch.cuda.get_device_name(0)}"
    except Exception as exc:  # noqa: BLE001
        env_text += f" ({type(exc).__name__})"
    results = {"config": args.config, "paths": args.paths, "clips": args.clips, "phases": args.phases,
               "measured": args.measured, "warmup": args.warmup, "context": args.context, "repeats": args.repeats,
               "pace": args.pace, "deadline_ms": args.deadline_ms, "cpu_threads": args.cpu_threads,
               "prewarm_tokens": args.prewarm_tokens,
               "environment": env_text, "runs": {}}
    for path in args.paths:
        folder = run_dir / path
        folder.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--path", path, "--out", str(folder),
                   "--inputs", str(args.inputs), "--config", args.config, "--clips", *args.clips,
                   "--phases", *args.phases, "--measured", str(args.measured), "--warmup", str(args.warmup),
                   "--context", str(args.context), "--repeats", str(args.repeats),
                   "--cpu-threads", str(args.cpu_threads)]
        if not args.pace:
            command.append("--no-pace")
        env = {**os.environ, "C03_VLLM_MAX_MODEL_LEN": str(args.max_model_len),
               "C03_VLLM_PREWARM_TOKENS": str(args.prewarm_tokens), **PATHS[path]["env"]}
        print(f"[c03] {path} ...", flush=True)
        start = time.perf_counter()
        code = spawn(run_dir / "logs" / f"{path}.log.txt", command, env, args.timeout)
        ok = code == 0 and (folder / "worker.json").exists()
        results["runs"][path] = {"status": "ok" if ok else f"failed ({code})",
                                 "wall_s": round(time.perf_counter() - start, 1)}
        print(f"[c03] {path}: {results['runs'][path]}", flush=True)

    summary, workers, agreement = summarize(run_dir, args.paths, args.deadline_ms)
    results.update(summary=summary, workers=workers, agreement=agreement)
    write_json(run_dir / "results.json", results)
    if summary:
        with open(run_dir / "summary.csv", "w", newline="") as handle:
            fields = list(dict.fromkeys(k for s in summary for k in s))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary)
    (run_dir / "summary.md").write_text(markdown(results, summary, workers, agreement))
    print((run_dir / "summary.md").read_text(), flush=True)
    raise SystemExit(0 if all(r["status"] == "ok" for r in results["runs"].values()) else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True, help="Extracted c01-inputs directory")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/c03-latency"))
    parser.add_argument("--config", default="trained_h8", choices=["random_h8", "trained_h1", "trained_h8"])
    parser.add_argument("--paths", nargs="+", default=list(PATHS), choices=list(PATHS))
    parser.add_argument("--clips", nargs="+", default=["trace_data01.json", "trace_pinewood.json"])
    parser.add_argument("--phases", nargs="+", default=["early", "middle", "late"])
    parser.add_argument("--measured", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--context", type=int, default=254, help="Observations before the first steady decision")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-pace", dest="pace", action="store_false", help="Back to back instead of 2 Hz")
    parser.add_argument("--deadline-ms", type=float, default=100.0)
    parser.add_argument("--cpu-threads", type=int, default=1, help="C01 used one CPU thread")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--prewarm-tokens", type=int, default=0,
                        help="vLLM paths: replay a synthetic episode of this many tokens at engine start")
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds per path")
    parser.add_argument("--hz", type=float, default=2.0, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--path", choices=list(PATHS), help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.inputs = args.inputs.resolve()
    if args.worker:
        try:
            worker(args)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            raise SystemExit(1)
        return
    main_run(args)


if __name__ == "__main__":
    main()
