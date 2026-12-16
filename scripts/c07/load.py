"""Check isolated histories and paced serial service for a bounded game mix."""

import argparse
import json
from pathlib import Path
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--inputs", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--mode", default="native_eager")
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--games", type=int, nargs="+", default=[1, 4, 8, 16])
parser.add_argument("--rounds", type=int, default=20)
parser.add_argument("--context", type=int, default=254)
parser.add_argument("--precision", default="fp32")
parser.add_argument("--precision-h1")
parser.add_argument("--precision-h8")
parser.add_argument("--schedule", choices=["synchronized", "staggered"], default="synchronized")
args = parser.parse_args()
from helpers.precision import helper_dir

helpers = helper_dir()
sys.path[:0] = [str(args.inputs), str(helpers / "c04"), str(helpers / "c01")]
import pandas as pd
import torch
from types import SimpleNamespace
from bench_bar import Benchmark
from bar_study import RecordedClip
from bar_reference import DecisionRunner, fence
from bar_runtime import install
from helpers.precision import configure, load, context

configure()


class Shared(Benchmark):
    def __init__(self, settings):
        super().__init__(settings)
        self.models = {}

    def load_models(self, config, device):
        key = config["model"]
        if key not in self.models:
            precision = (
                args.precision_h1 if config["history"] == 1 else args.precision_h8
            ) or args.precision
            p, f, a, _ = load(args.inputs, config["history"], precision, str(device))
            self.models[key] = (p, p.encoder, p.decoder, f, a)
        return self.models[key]


args.output.mkdir(parents=True, exist_ok=True)
study = Shared(
    SimpleNamespace(
        inputs=args.inputs,
        output_dir=args.output,
        warmup=0,
        measured=args.rounds,
        paced=True,
        reference=None,
    )
)
device = torch.device(args.device)
clips = [
    RecordedClip(study, args.inputs / name) for name in ("trace_data01.json", "trace_pinewood.json")
]


def decide(runner, frame):
    precision = (
        args.precision_h1 if runner.config["history"] == 1 else args.precision_h8
    ) or args.precision
    with context(precision):
        return runner.native(frame)


def prime(runner, first):
    for frame in range(first - args.context * 15, first, 15):
        decide(runner, frame)


rows = []
orders = []
with torch.inference_mode():
    for games in args.games:
        runners = []
        starts = []
        expected = []
        for lane in range(games):
            history = 1 if lane % 2 == 0 else 8
            clip = clips[lane % 2]
            phase = ("early", "middle", "late")[(lane // 2) % 3]
            first = clip.endpoints[phase][0] + (lane // 6) * 30
            config = {
                "model": f"trained_h{history}",
                "history": history,
                "architecture": "temporal",
            }
            runner = DecisionRunner(study, config, clip, device)
            install(runner.policy, args.mode, runner.stream)
            prime(runner, first)
            alone = [decide(runner, first + 15 * i) for i in range(args.rounds)]
            runner.stream.reset()
            runner.previous = None
            prime(runner, first)
            runners.append(runner)
            starts.append(first)
            expected.append(alone)
        fence(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        release = time.perf_counter_ns()
        for tick in range(args.rounds):
            due = release + tick * 500_000_000
            for lane, runner in enumerate(runners):
                scheduled = due + (
                    lane * 500_000_000 // games if args.schedule == "staggered" else 0
                )
                time.sleep(max(0, (scheduled - time.perf_counter_ns()) / 1e9))
                frame = starts[lane] + tick * 15
                fence(device)
                start = time.perf_counter_ns()
                value = decide(runner, frame)
                payload = json.dumps({"orders": value}).encode()
                fence(device)
                end = time.perf_counter_ns()
                rows.append(
                    {
                        "games": games,
                        "lane": lane,
                        "history": runner.config["history"],
                        "index": tick,
                        "source_frame": frame,
                        "wall_ms": (end - start) / 1e6,
                        "response_ms": (end - scheduled) / 1e6,
                        "queue_ms": (start - scheduled) / 1e6,
                        "orders_equal": value == expected[lane][tick],
                        "bytes": len(payload),
                    }
                )
                orders.append({"games": games, "lane": lane, "index": tick, "orders": value})
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        pd.DataFrame([r for r in rows if r["games"] == games]).to_csv(
            args.output / f"games_{games}.csv", index=False
        )
        (args.output / f"memory_{games}.json").write_text(json.dumps({"peak_allocated_mib": peak}))
        del runners
    table = pd.DataFrame(rows)
    table.to_csv(args.output / "timings.csv", index=False)
    summary = table.groupby("games").agg(
        calls=("wall_ms", "size"),
        mean_service_ms=("wall_ms", "mean"),
        response_p99_ms=("response_ms", lambda x: x.quantile(0.99)),
        deadline_misses=("response_ms", lambda x: int((x > 100).sum())),
        order_mismatches=("orders_equal", lambda x: int((~x).sum())),
    )
    summary.to_csv(args.output / "summary.csv")
    (args.output / "orders.json").write_text(json.dumps(orders))
    print(summary.to_string())
    if not table.orders_equal.all():
        raise SystemExit("Interleaved histories differ from isolated execution.")
