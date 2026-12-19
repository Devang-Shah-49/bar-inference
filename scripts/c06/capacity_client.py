"""Open-loop game client: sends each game's requests on the game clock and records every reply.

Requests leave at their scheduled time even when the server is behind, as game ticks would. The
observation is taken at the scheduled time, so latency is measured from it to the order's arrival
back at the client. It splits into transport in, queue wait, server work and transport out.
"""

import pickle
import resource
import threading
import time

from capacity_study import TICK_NS, priming, schedule

DRAIN_NS = (
    3_000_000_000  # after the last request, wait this long for outstanding replies
)
START_DELAY_NS = 200_000_000


def now_ns():
    return time.perf_counter_ns()


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def setup(conn, study, arm, lanes):
    conn.send(
        {
            "op": "setup",
            "checkpoint": str(study.source_dir / study.checkpoint),
            "arm": arm,
            "games": [(lane.name, lane.recording.map_name) for lane in lanes],
        }
    )
    expect(conn, "ready")


def expect(conn, op):
    message = conn.recv()
    if message["op"] == "failed":
        raise RuntimeError("server failed:\n" + message["error"])
    if message["op"] != op:
        raise RuntimeError(f"expected {op}, got {message['op']}")
    return message


def reference(conn, study, lanes, kind, ticks, cold, active=None):
    """Decisions of every game served alone, one request at a time, by B04's unchanged stream."""
    setup(conn, study, {"engine": "native_eager", "policy": "serial"}, lanes)
    requests = []
    for lane in lanes:
        prime = priming(lane)
        if prime and not cold:
            requests.append(prime)
        requests += [
            r for _, r in schedule([lane], kind, ticks, cold, study.window, active)
        ]
    conn.send({"op": "reference", "requests": requests})
    return expect(conn, "reference")["orders"]


def check_batching(conn, study, lanes, kind, ticks):
    """All games batched together every tick, compared with each game alone."""
    plan = schedule(lanes, kind, ticks, False, study.window)
    conn.send(
        {
            "op": "check",
            "checkpoint": str(study.source_dir / study.checkpoint),
            "games": [(lane.name, lane.recording.map_name) for lane in lanes],
            "primes": [p for p in map(priming, lanes) if p],
            "ticks": [
                [r for _, r in plan if r["tick"] == tick] for tick in range(ticks)
            ],
        }
    )
    return expect(conn, "checked")["rows"]


def run_condition(conn, study, arm, lanes, kind, ticks, cold, active=None):
    """One open-loop run. Returns (per-request rows, server stats)."""
    setup(conn, study, arm, lanes)
    primes = [] if cold else [p for p in map(priming, lanes) if p]
    conn.send({"op": "prime", "requests": primes})
    expect(conn, "primed")

    plan = schedule(lanes, kind, ticks, cold, study.window, active)
    # Serialize every request before the clock starts, so sending one costs about the same at 128
    # games as at 1 and the client's own work does not delay the schedule.
    payloads = [
        pickle.dumps({"op": "request", "id": i, "request": r}, pickle.HIGHEST_PROTOCOL)
        for i, (_, r) in enumerate(plan)
    ]
    replies = {}
    stats = {}
    done = threading.Event()

    def receive():
        while True:
            message = conn.recv()
            if message["op"] == "reply":
                message["recv_ns"] = now_ns()
                replies[message["id"]] = message
                if len(replies) == len(plan):
                    done.set()
            elif message["op"] == "stats":
                stats.update(message)
                return
            else:
                raise RuntimeError(f"unexpected message {message['op']}")

    conn.send({"op": "run", "arm": arm})
    receiver = threading.Thread(target=receive, daemon=True)
    receiver.start()
    cpu_start = cpu_seconds()
    start = now_ns() + START_DELAY_NS
    sent = []
    for (offset, _), payload in zip(plan, payloads):
        due = start + offset
        delay = (due - now_ns()) / 1e9
        if delay > 0:
            time.sleep(delay)
        sent_ns = now_ns()
        conn.send_bytes(payload)
        sent.append((due, sent_ns))
    done.wait(timeout=max(0.0, (start + plan[-1][0] + DRAIN_NS - now_ns()) / 1e9))
    conn.send({"op": "stop"})
    receiver.join(timeout=120)
    if receiver.is_alive():
        raise RuntimeError("server did not finish the run")
    stats["client_cpu_s"] = cpu_seconds() - cpu_start

    rows = []
    for identifier, ((offset, request), (due, sent_ns)) in enumerate(zip(plan, sent)):
        reply = replies.get(identifier, {"status": "unfinished"})
        row = {
            "game": request["game"],
            "tick": request["tick"],
            "orders_requested": request["orders"],
            "status": reply["status"],
            "offset_ms": offset / 1e6,
            "send_lag_ms": (sent_ns - due) / 1e6,
        }
        if reply["status"] == "ok":
            row.update(
                {
                    "latency_ms": (reply["recv_ns"] - due) / 1e6,
                    "transport_in_ms": (reply["server_recv_ns"] - due) / 1e6,
                    "queue_ms": (reply["dispatch_ns"] - reply["server_recv_ns"]) / 1e6,
                    "service_ms": (reply["send_ns"] - reply["dispatch_ns"]) / 1e6,
                    "prep_ms": reply["prep_ms"],
                    "model_ms": reply["model_ms"],
                    "decode_ms": reply["decode_ms"],
                    "transport_out_ms": (reply["recv_ns"] - reply["send_ns"]) / 1e6,
                    "batch_size": reply["batch_size"],
                    "batch_index": reply["batch_index"],
                    "steps": reply["steps"],
                    "tokens_computed": reply["tokens_computed"],
                    "tokens_cached": reply["tokens_cached"],
                    "orders": reply["orders"],
                }
            )
        rows.append(row)
    stats["start_ns"] = start
    stats["tick_ns"] = TICK_NS
    return rows, stats
