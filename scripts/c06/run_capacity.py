"""Find how many BAR games one policy server can handle within the decision deadline."""

import argparse
import json
import multiprocessing
import sys
import traceback
from pathlib import Path

import pandas as pd

from capacity_study import ARMS, OVERLOAD_PHASES, SCHEDULES, Study, prepare

TAIL_TICKS = 2  # unmeasured ticks after the measured ones, so the last measured requests see normal load


def load_conditions(folder):
    paths = [
        p
        for p in sorted(folder.glob("*.csv.gz"))
        if not p.name.endswith(".batches.csv.gz")
    ]
    frames = [pd.read_csv(p) for p in paths if not p.name.startswith("overload_")]
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, required=True, help="Extracted c01-inputs directory"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="temporal_h8.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--games", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128]
    )
    parser.add_argument(
        "--schedules", nargs="+", choices=SCHEDULES, default=list(SCHEDULES)
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=list(ARMS),
        default=["serial_eager", "serial_graphs", "serial_batched", "fixed", "dynamic"],
        help="vllm_serial needs the C03 vLLM environment",
    )
    parser.add_argument("--fixed-batch", dest="fixed_batch", type=int, default=8)
    parser.add_argument(
        "--waits",
        type=float,
        nargs="+",
        default=[2, 10],
        help="Dynamic batching wait budgets, ms",
    )
    parser.add_argument("--max-batch", dest="max_batch", type=int, default=128)
    parser.add_argument("--deadlines", type=float, nargs="+", default=[50, 100, 200])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-ticks", dest="warmup_ticks", type=int, default=4)
    parser.add_argument("--measured-ticks", dest="measured_ticks", type=int, default=40)
    parser.add_argument("--prime-ticks", dest="prime_ticks", type=int, default=24)
    parser.add_argument(
        "--cold-games",
        dest="cold_games",
        type=int,
        nargs="*",
        default=[1, 4, 16, 64],
        help="Game counts for the cold-cache runs (synchronized, one repeat)",
    )
    parser.add_argument(
        "--overload",
        type=float,
        default=2.0,
        help="Overload run peak, as a multiple of each arm's staggered capacity (0 to skip)",
    )
    parser.add_argument("--overload-cap", dest="overload_cap", type=int, default=256)
    parser.add_argument("--cpu-threads", dest="cpu_threads", type=int, default=1)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep finished conditions in an existing output dir",
    )
    args = parser.parse_args()

    study = Study(args)
    from capacity_client import check_batching, reference, run_condition
    from capacity_results import condition_summary, summarize
    from capacity_server import worker

    context = multiprocessing.get_context("spawn")
    conn, child = context.Pipe()
    server = context.Process(
        target=worker,
        args=(
            child,
            list(sys.path[:4]) + [str(Path(__file__).resolve().parent)],
            args.device,
            args.cpu_threads,
        ),
        daemon=True,
    )
    try:
        prepare(study)
        server.start()
        ticks = study.warmup_ticks + study.measured_ticks + TAIL_TICKS
        done_dir = study.run_dir / "conditions"
        done_dir.mkdir(exist_ok=True)

        # Batching must not change decisions: every game in one batch versus each game alone.
        check_path = study.run_dir / "batching_check.csv"
        batched = any(arm["engine"] == "batched" for arm in study.arms.values())
        if batched and not check_path.exists():
            checks = []
            for kind in ("synchronized", "burst"):
                print("batching check", kind, flush=True)
                rows = check_batching(
                    conn, study, study.lanes[: max(study.games)], kind, ticks
                )
                checks += [{"schedule": kind, **row} for row in rows]
            pd.DataFrame(checks).to_csv(check_path, index=False)

        references = {}

        def expected(kind, cold, lanes, count, active=None, tag="sweep"):
            key = (
                tag,
                "burst" if kind == "burst" else "single",
                cold,
                count,
                len(lanes),
            )
            if key not in references:
                path = (
                    study.run_dir / "references" / ("_".join(map(str, key)) + ".json")
                )
                if path.exists():
                    references[key] = json.loads(path.read_text())
                else:
                    print("reference", key, flush=True)
                    orders = reference(conn, study, lanes, kind, count, cold, active)
                    references[key] = {f"{g}|{t}": v for (g, t), v in orders.items()}
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(json.dumps(references[key]))
            return references[key]

        def measure(
            name,
            arm,
            lanes,
            kind,
            cold,
            repeat,
            count,
            first_measured,
            active=None,
            label=None,
        ):
            identifier = (
                label
                or f"{name}_{kind}_{'cold' if cold else 'warm'}_g{len(lanes):03d}_r{repeat}"
            )
            path = done_dir / f"{identifier}.csv.gz"
            if path.exists():
                return pd.read_csv(path)
            if label:
                truth = expected(kind, cold, lanes, count, active, "overload")
            else:
                # Each game's reference does not depend on the others, so one set covers every count.
                widest = max(study.cold_games) if cold else max(study.games)
                truth = expected(kind, cold, study.lanes[:widest], count)
            print(identifier, flush=True)
            rows, stats = run_condition(
                conn, study, arm, lanes, kind, count, cold, active
            )
            for row in rows:
                orders = row.pop("orders", None)
                if orders is not None:
                    row["orders_equal"] = orders == truth.get(
                        f"{row['game']}|{row['tick']}"
                    )
            frame = pd.DataFrame(rows)
            frame["measured"] = frame.tick.between(
                first_measured, first_measured + study.measured_ticks - 1
            )
            if label:
                frame["measured"] = frame.tick >= first_measured
            meta = {
                "condition": identifier,
                "arm": name,
                "schedule": "overload" if label else kind,
                "cache": "cold" if cold else "warm",
                "games": len(lanes),
                "repeat": repeat,
                "peak_allocated_mib": stats["peak_allocated_mib"],
                "kv_mib": stats["kv_mib"],
                "server_errors": stats["errors"],
                "server_cpu_s": stats["server_cpu_s"],
                "client_cpu_s": stats["client_cpu_s"],
            }
            for key, value in meta.items():
                frame[key] = value
            batches = pd.DataFrame(stats["batches"])
            if len(batches):
                for column in ("dispatch_ns", "done_ns"):
                    batches[column.replace("_ns", "_ms")] = (
                        batches.pop(column) - stats["start_ns"]
                    ) / 1e6
                for key, value in meta.items():
                    batches[key] = value
            batches.to_csv(done_dir / f"{identifier}.batches.csv.gz", index=False)
            frame.to_csv(path, index=False)
            return frame

        # Capacity sweep: each repeat runs every schedule, arm and game count once.
        saturated = {}
        for repeat in range(study.repeats):
            for kind in study.schedules:
                for name, arm in study.arms.items():
                    for games in study.games:
                        if games >= saturated.get((name, kind), float("inf")):
                            continue
                        frame = measure(
                            name,
                            arm,
                            study.lanes[:games],
                            kind,
                            False,
                            repeat,
                            ticks,
                            study.warmup_ticks,
                        )
                        summary = condition_summary(frame, study)
                        # Fixed batching on spread-out arrivals waits less as games grow, so it
                        # does not saturate the way the others do.
                        steady = arm["policy"] == "fixed" and kind == "staggered"
                        if (
                            summary[f"miss_rate_{max(study.deadlines):g}ms"] > 0.5
                            and not steady
                        ):
                            saturated[(name, kind)] = games
                            print(
                                f"  {name} {kind}: saturated at {games} games",
                                flush=True,
                            )

        # Cold cache: the server rebuilds every game's history for every request.
        for name, arm in study.arms.items():
            for games in study.cold_games:
                if games > max(study.games) or games >= saturated.get(
                    (name, "cold"), float("inf")
                ):
                    continue
                frame = measure(
                    name,
                    arm,
                    study.lanes[:games],
                    "synchronized",
                    True,
                    0,
                    ticks,
                    study.warmup_ticks,
                )
                if (
                    condition_summary(frame, study)[
                        f"miss_rate_{max(study.deadlines):g}ms"
                    ]
                    > 0.5
                ):
                    saturated[(name, "cold")] = games

        # Overload: each arm gets twice the games it handled (staggered, primary deadline). A quarter
        # of them play, then all, then a quarter again: half its capacity, double, half.
        if study.overload:
            from capacity_results import capacity_table, recommend

            low, high, after = OVERLOAD_PHASES
            sweep = capacity_table(load_conditions(done_dir), study)
            limits = recommend(sweep, study)
            limits = limits[
                (limits.schedule == "staggered")
                & (limits.deadline_ms == study.primary_deadline)
            ]

            def active(lane, tick):
                return lane.first <= 0 or lane.first <= tick < low + high

            for name, arm in study.arms.items():
                capacity = limits[limits.arm == name].max_games
                capacity = int(capacity.iloc[0]) if len(capacity) else 1
                games = int(
                    min(study.overload_cap, max(4, study.overload * max(1, capacity)))
                )
                games -= games % 4
                base = study.lanes[: games // 4]
                lanes = base + [
                    lane.joining(low) for lane in study.lanes[games // 4 : games]
                ]
                frame = measure(
                    name,
                    arm,
                    lanes,
                    "staggered",
                    False,
                    0,
                    low + high + after,
                    study.warmup_ticks,
                    active,
                    label=f"overload_{name}_g{games:03d}",
                )

        summarize(study)
        completion = json.loads((study.run_dir / "completion.json").read_text())
        study.archive_results()
        print(
            "Finished:",
            study.run_dir,
            "PASSED" if completion["passed"] else "FAILED",
            flush=True,
        )
        raise SystemExit(0 if completion["passed"] else 1)
    except Exception:
        (study.run_dir / "failure.txt").write_text(traceback.format_exc())
        study.archive_results()
        raise
    finally:
        if server.is_alive():
            conn.send({"op": "exit"})
            server.join(timeout=10)


if __name__ == "__main__":
    main()
