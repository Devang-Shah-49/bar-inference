"""Policy server process: request queue, stale-request rule and batching policies.

The server runs in its own process and talks to the client over a pipe, like Team D's policy
worker. A receiver thread timestamps each request on arrival and queues it. The serving thread picks
the next batch with the arm's policy, runs the engine and replies.

serial: the oldest queued request alone.
fixed: wait until `batch` games are queued (all games when there are fewer, or fewer when the run is
ending).
dynamic: as soon as the oldest request has waited `wait_ms`, or `batch` games are queued, take up to
`batch` of the oldest.

One game has at most one queued request. A newer request from the same game replaces it; the
replaced observation is kept as an extra step in front of the newer one, so the game's history is the
same whether or not the server kept up. A cold request resends its whole window, so it simply
supersedes the older one.
"""

import gc
import resource
import sys
import threading
import time
import traceback
from collections import OrderedDict

import torch


def now_ns():
    return time.perf_counter_ns()


class Queue:
    def __init__(self, conn):
        self.conn = conn
        self.send_lock = threading.Lock()
        self.cond = threading.Condition()
        self.pending = OrderedDict()  # game -> entry, oldest first
        self.stopped = False
        self.replaced = 0

    def send(self, message):
        with self.send_lock:
            self.conn.send(message)

    def receive(self):
        while True:
            message = self.conn.recv()
            arrived = now_ns()
            if message["op"] == "stop":
                with self.cond:
                    self.stopped = True
                    self.cond.notify()
                return
            request = message["request"]
            with self.cond:
                old = self.pending.get(request["game"])
                if old is not None:
                    self.replaced += 1
                    if not request.get("cold"):
                        # A cold request already resends its whole window.
                        request["steps"] = old["request"]["steps"] + request["steps"]
                    old["request"]["replaced_by"] = request["tick"]
                    self.send(
                        {
                            "op": "reply",
                            "id": old["id"],
                            "status": "replaced",
                            "server_recv_ns": old["recv_ns"],
                            "send_ns": now_ns(),
                        }
                    )
                    old.update(id=message["id"], request=request, recv_ns=arrived)
                else:
                    self.pending[request["game"]] = {
                        "id": message["id"],
                        "request": request,
                        "recv_ns": arrived,
                        "first_ns": arrived,
                    }
                self.cond.notify()

    def select(self, arm):
        """Next batch of entries, or the time in seconds to wait before asking again."""
        if not self.pending:
            return None, None
        if arm["policy"] == "serial":
            count = 1
        elif arm["policy"] == "fixed":
            if len(self.pending) < arm["batch"] and not self.stopped:
                return None, None
            count = arm["batch"]
        else:
            oldest = next(iter(self.pending.values()))["first_ns"]
            due = oldest + arm["wait_ms"] * 1e6
            if len(self.pending) < arm["batch"] and now_ns() < due and not self.stopped:
                return None, (due - now_ns()) / 1e9
            count = arm["batch"]
        chosen = []
        for game in list(self.pending)[:count]:
            chosen.append(self.pending.pop(game))
        return chosen, None


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def serve_run(conn, engine, arm, device, baseline):
    """One measured run: serve until the client says stop and the queue is empty.

    baseline is GPU memory still allocated before this run's model was loaded (another engine
    that lives for the whole process, such as vLLM's); it is subtracted from the peak.
    """
    arm = {**arm, "batch": min(arm["batch"], len(engine.games))}
    cpu_start = cpu_seconds()
    queue = Queue(conn)
    receiver = threading.Thread(target=queue.receive, daemon=True)
    receiver.start()
    batches = []
    errors = 0
    while True:
        with queue.cond:
            while True:
                chosen, wait = queue.select(arm)
                if chosen or (queue.stopped and not queue.pending):
                    break
                queue.cond.wait(timeout=wait)
            backlog = len(queue.pending)
        if not chosen:
            break
        dispatch = now_ns()
        requests = [entry["request"] for entry in chosen]
        try:
            results, timing = engine.run(requests)
            status = "ok"
        except Exception:
            errors += 1
            print(traceback.format_exc(), file=sys.stderr, flush=True)
            results, timing, status = [{} for _ in requests], {}, "error"
        done = now_ns()
        batches.append(
            {
                "dispatch_ns": dispatch,
                "done_ns": done,
                "size": len(chosen),
                "steps": sum(len(r["steps"]) for r in requests),
                "orders": sum(r["orders"] for r in requests),
                "backlog_after_pick": backlog,
                "oldest_wait_ms": (dispatch - chosen[0]["first_ns"]) / 1e6,
                **timing,
            }
        )
        for entry, result in zip(chosen, results):
            queue.send(
                {
                    "op": "reply",
                    "id": entry["id"],
                    "status": status,
                    "server_recv_ns": entry["recv_ns"],
                    "dispatch_ns": dispatch,
                    "batch_size": len(chosen),
                    "batch_index": len(batches) - 1,
                    "steps": len(entry["request"]["steps"]),
                    **timing,
                    **result,
                    "send_ns": now_ns(),
                }
            )
    receiver.join()
    peak = (
        (torch.cuda.max_memory_allocated(device) - baseline) / 2**20
        if device.type == "cuda"
        else None
    )
    queue.send(
        {
            "op": "stats",
            "batches": batches,
            "errors": errors,
            "replaced": queue.replaced,
            "server_cpu_s": cpu_seconds() - cpu_start,
            "peak_allocated_mib": peak,
            "kv_mib": engine.kv_mib() if hasattr(engine, "kv_mib") else kv_mib(engine),
        }
    )


def kv_mib(engine):
    total = 0
    for game in engine.games.values():
        stream = getattr(game, "stream", None)
        for entry in getattr(stream, "cache", None) or []:
            if entry is not None:
                total += sum(t.numel() * t.element_size() for t in entry[:2])
    return total / 2**20


def worker(conn, paths, device_name, cpu_threads):
    """Server process entry point. Loads models per run and serves until told to exit."""
    sys.path[:0] = paths
    torch.set_num_threads(cpu_threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    from bar_policy import history_model as HM
    from capacity_model import batching_check, make_engine

    engine = policy = fspec = aspec = None
    baseline = 0
    while True:
        message = conn.recv()
        op = message["op"]
        try:
            if op == "exit":
                return
            if op == "setup":
                engine = policy = fspec = aspec = None
                gc.collect()  # CUDA graphs and caches of the previous run hold GPU memory until collected
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    baseline = torch.cuda.memory_allocated(device)
                policy, fspec, aspec, _ = HM.load_checkpoint(
                    message["checkpoint"], device_name
                )
                engine = make_engine(
                    message["arm"], policy, fspec, aspec, device, len(message["games"])
                )
                for name, map_name in message["games"]:
                    engine.add_game(name, map_name)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                conn.send({"op": "ready"})
            elif op == "prime":
                # History before the run. Kernel and graph setup happens in the unmeasured warm-up ticks.
                for request in message["requests"]:
                    engine.run([request])
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                conn.send({"op": "primed"})
            elif op == "run":
                serve_run(conn, engine, message["arm"], device, baseline)
            elif op == "check":
                rows = batching_check(
                    lambda: HM.load_checkpoint(message["checkpoint"], device_name)[:3],
                    message["games"],
                    message["primes"],
                    message["ticks"],
                    device,
                )
                conn.send({"op": "checked", "rows": rows})
            elif op == "reference":
                # Every game alone, one request at a time: the decisions each reply must equal.
                orders = {}
                for request in message["requests"]:
                    results, _ = engine.run([request])
                    if request["orders"]:
                        orders[(request["game"], request["tick"])] = results[0][
                            "orders"
                        ]
                conn.send({"op": "reference", "orders": orders})
        except Exception:
            conn.send({"op": "failed", "error": traceback.format_exc()})
