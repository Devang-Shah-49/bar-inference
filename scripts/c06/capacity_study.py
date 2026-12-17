"""Run configuration, recorded game lanes, request schedules and serving arms."""

import bisect
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TICK_NS = (
    500_000_000  # 2 decisions per second of game time, as in C01 and Team D's loop
)
STRIDE = 15
RECORDINGS = ("trace_data01.json", "trace_pinewood.json")
SCHEDULES = ("synchronized", "staggered", "burst")
MAX_BURST_ORDERS = 4
# Overload run, in ticks: a quarter of the games, then all of them, then a quarter again.
OVERLOAD_PHASES = (20, 40, 40)

# Serving arms. Serial arms take one request at a time. Batched arms run several games in one call.
ARMS = {
    "serial_eager": {"engine": "native_eager", "policy": "serial"},
    "serial_graphs": {"engine": "cuda_graph_decoder", "policy": "serial"},
    # The batched engine one request at a time: separates the engine from batching games together.
    "serial_batched": {"engine": "batched", "policy": "serial"},
    "fixed": {"engine": "batched", "policy": "fixed"},
    "dynamic": {"engine": "batched", "policy": "dynamic"},
    "vllm_serial": {"engine": "vllm", "policy": "serial"},
}


class Study:

    def __init__(self, args):
        self.source_dir = args.inputs.resolve()
        self.run_dir = args.output_dir.resolve()
        self.run_dir.mkdir(parents=True, exist_ok=args.resume)
        self.zip_path = self.run_dir.with_suffix(".zip")
        self.device = torch.device(args.device)
        self.checkpoint = args.checkpoint
        self.games = sorted(args.games)
        self.schedules = args.schedules
        self.arms = self.expand_arms(
            args.arms, args.fixed_batch, args.waits, args.max_batch
        )
        self.deadlines = sorted(args.deadlines)
        self.primary_deadline = 100.0
        self.repeats = args.repeats
        self.warmup_ticks = args.warmup_ticks
        self.measured_ticks = args.measured_ticks
        self.prime_ticks = args.prime_ticks
        self.cold_games = args.cold_games
        self.overload = args.overload
        self.overload_cap = args.overload_cap
        self.cpu_threads = args.cpu_threads
        self.resume = args.resume
        self.seed = 2026

        torch.set_num_threads(self.cpu_threads)
        sys.path.insert(0, str(self.source_dir))
        here = Path(__file__).resolve().parent
        sys.path[1:1] = [str(here.parent / name) for name in ("c04", "c03", "c02")]

    @staticmethod
    def expand_arms(names, fixed_batch, waits, max_batch):
        arms = {}
        for name in names:
            base = dict(ARMS[name])
            if base["policy"] == "fixed":
                arms[f"fixed_b{fixed_batch}"] = {**base, "batch": fixed_batch}
            elif base["policy"] == "dynamic":
                for wait in waits:
                    arms[f"dynamic_w{wait:g}"] = {
                        **base,
                        "batch": max_batch,
                        "wait_ms": wait,
                    }
            else:
                arms[name] = {**base, "batch": 1}
        return arms

    def save_json(self, name, value):
        path = self.run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, default=str) + "\n")

    def archive_results(self):
        temporary = self.zip_path.with_suffix(".partial.zip")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(self.run_dir.rglob("*")):
                if path.is_file():
                    archive.write(path, str(path.relative_to(self.run_dir)))
        temporary.replace(self.zip_path)


class Recording:
    def __init__(self, path):
        data = json.loads(path.read_text())
        self.name = path.stem.removeprefix("trace_")
        self.states = data["states"]
        self.frames = sorted(int(frame) for frame in self.states)
        self.map_name = data["map_name"]
        self.requests = sorted(
            data["requests"],
            key=lambda r: (r["frame"], r["packet_index"], r.get("command_index", 0)),
        )
        self.request_frames = [r["frame"] for r in self.requests]
        # Recordings join separate windows of a game. A lane must stay inside one continuous stretch,
        # or the orders of the missing minutes would arrive as one huge step.
        self.segments, first = [], 0
        for index in range(1, len(self.frames) + 1):
            if (
                index == len(self.frames)
                or self.frames[index] - self.frames[index - 1] != STRIDE
            ):
                self.segments.append((first, index))
                first = index

    def between(self, lo, hi):
        """Recorded orders with lo <= frame < hi."""
        a = bisect.bisect_left(self.request_frames, lo)
        b = bisect.bisect_left(self.request_frames, hi)
        return self.requests[a:b]


class Lane:
    """One simulated game: a recording and a run of consecutive recorded snapshots.

    Every fourth game starts fresh (empty history) at tick 0, the first warm-up tick; the others carry
    `prime` earlier snapshots of history, so short and long histories, and early (few units) and
    late (many units) game phases, are mixed.
    """

    def __init__(self, index, recording, start, prime):
        self.index = index
        self.name = f"g{index:03d}"
        self.recording = recording
        self.start = start
        self.prime = 0 if index % 4 == 0 else prime
        self.first = -self.prime  # first tick of this game's history

    def joining(self, tick):
        """Copy of this game that starts fresh at `tick` (overload run)."""
        lane = Lane(self.index, self.recording, self.start, 0)
        lane.prime, lane.first = 0, tick
        return lane

    def frame(self, tick):
        """Snapshot frame at tick (negative ticks are history before the measured run)."""
        return self.recording.frames[self.start + tick]

    def step(self, tick, first):
        frame = self.frame(tick)
        feedback = [] if first else self.recording.between(self.frame(tick - 1), frame)
        return {
            "frame": frame,
            "row": self.recording.states[str(frame)],
            "feedback": feedback,
        }

    def burst_orders(self, tick):
        """Orders the player issued from this snapshot until the next one, 1 to MAX_BURST_ORDERS."""
        recorded = len(self.recording.between(self.frame(tick), self.frame(tick + 1)))
        return min(MAX_BURST_ORDERS, max(1, recorded))


def make_lanes(study, count, ticks):
    """Deterministic spread of start points over the continuous stretches of both recordings."""
    need = study.prime_ticks + ticks + 2
    stretches = [
        (recording, a, b)
        for recording in study.recordings
        for a, b in recording.segments
        if b - a >= need
    ]
    lanes = []
    for index in range(count):
        recording, a, b = stretches[index % len(stretches)]
        fraction = ((index // len(stretches)) * 0.6180339887) % 1.0
        start = a + study.prime_ticks + int(fraction * (b - a - need))
        lanes.append(Lane(index, recording, start, study.prime_ticks))
    return lanes


def request(lane, tick, orders, cold, window):
    """Request for one decision. Cold requests resend the last `window` snapshots."""
    first = lane.first if not cold else max(lane.first, tick - window + 1)
    if cold:
        steps = [lane.step(t, t == first) for t in range(first, tick + 1)]
    else:
        steps = [lane.step(tick, tick == first)]
    return {
        "game": lane.name,
        "tick": tick,
        "steps": steps,
        "orders": orders,
        "cold": cold,
    }


def priming(lane):
    """History before the measured run, sent once without asking for orders."""
    if lane.first >= 0:
        return None
    steps = [lane.step(t, t == lane.first) for t in range(lane.first, 0)]
    return {"game": lane.name, "tick": -1, "steps": steps, "orders": 0, "cold": False}


def schedule(lanes, kind, ticks, cold=False, window=8, active=None):
    """Open-loop request times. Offsets are ns from the start of the run.

    synchronized: every game asks at the same instant. staggered: games are spread evenly across the
    500 ms tick. burst: synchronized, and each request asks for as many orders as the player issued
    from that snapshot (up to 4). active(lane, tick) can switch games off for the overload run.
    """
    out = []
    for tick in range(ticks):
        for lane in lanes:
            if active is not None and not active(lane, tick):
                continue
            offset = tick * TICK_NS
            if kind == "staggered":
                offset += lane.index * TICK_NS // len(lanes)
            orders = lane.burst_orders(tick) if kind == "burst" else 1
            # Games due at the same instant leave in an order that rotates every tick, so the
            # same game is not always last.
            turn = (lane.index - tick) % len(lanes)
            out.append((offset, turn, request(lane, tick, orders, cold, window)))
    out.sort(key=lambda item: item[:2])
    return [(offset, r) for offset, _, r in out]


def prepare(study):
    study.recordings = [Recording(study.source_dir / name) for name in RECORDINGS]
    total_ticks = study.warmup_ticks + study.measured_ticks
    study.max_games = max(study.games + [study.overload_cap if study.overload else 0])
    study.lanes = make_lanes(
        study, study.max_games, max(total_ticks, sum(OVERLOAD_PHASES)) + 1
    )

    from bar_policy import history_model as HM

    policy, fspec, _, meta = HM.load_checkpoint(study.source_dir / study.checkpoint)
    study.window = policy.history.window

    rows = []
    for lane in study.lanes:
        for tick in range(total_ticks):
            enc = fspec.encode(
                lane.recording.states[str(lane.frame(tick))],
                map_name=lane.recording.map_name,
            )
            rows.append(
                {
                    "game": lane.name,
                    "recording": lane.recording.name,
                    "tick": tick,
                    "source_frame": lane.frame(tick),
                    "history_before_run": lane.prime,
                    "units_total": enc.n_units_total,
                    "units_retained": len(enc.unit_ids),
                    "feedback_orders": len(lane.step(tick, False)["feedback"]),
                    "burst_orders": lane.burst_orders(tick),
                }
            )
    workload = pd.DataFrame(rows)
    workload.to_csv(study.run_dir / "workload.csv", index=False)

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    study.run_config = {
        "repo_commit": commit,
        "inputs": study.source_dir.name,
        "checkpoint": study.checkpoint,
        "history_window": study.window,
        "parameters": sum(p.numel() for p in policy.parameters()),
        "model_kwargs": meta["kwargs"],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "device": str(study.device),
        "cpu_threads": study.cpu_threads,
        "precision": "FP32, TF32 off",
        "decoding": "greedy",
        "games": study.games,
        "schedules": study.schedules,
        "arms": study.arms,
        "deadlines_ms": study.deadlines,
        "repeats": study.repeats,
        "tick_ms": TICK_NS / 1e6,
        "warmup_ticks": study.warmup_ticks,
        "measured_ticks": study.measured_ticks,
        "prime_ticks": study.prime_ticks,
        "max_burst_orders": MAX_BURST_ORDERS,
        "cold_games": study.cold_games,
        "overload": study.overload,
        "stale_rule": (
            "Requests of one game are served in order. A queued request that a newer one from the "
            "same game overtakes is replaced: it gets no order, and its observation still enters "
            "that game's history before the newer one. This is Team D's latest-cancel arm "
            "(eval05): a request already on the GPU is not cancelled. A reply that reaches the "
            "client after the deadline is counted as a miss; Team D's 90-frame (3 s) order age "
            "limit is looser than every deadline tested here."
        ),
        "cache_reset": (
            "warm: a game's history is reset only when the game starts. cold: the server resets the "
            "game before every request and rebuilds it from the last H snapshots the client resends."
        ),
    }
    path = study.run_dir / "run_config.json"
    if path.exists():
        # A resumed run keeps the machine and code details of the run that measured it.
        study.run_config = {**study.run_config, **json.loads(path.read_text())}
    study.save_json("run_config.json", study.run_config)
    print(
        f"{len(study.lanes)} game lanes, units {workload.units_retained.min()}-"
        f"{workload.units_retained.max()}, arms {list(study.arms)}",
        flush=True,
    )
