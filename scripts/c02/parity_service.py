"""Serving loop with separate history per game, its checks, and the recorded-match replay behind
Team D's reference endpoint."""

import time
from functools import partial
import pandas as pd
import torch
from bar_policy import actions as A
import parity_reference as R

STRIDE = 15


class ReferenceService:
    """One model and a fixed pool of history slots.

    start() takes a free slot and resets it, end() frees it and reset() starts a new episode.
    decide() answers a request {match_id, decision_id, frame, row, feedback, orders}:
    an answered decision_id returns the stored answer, an older or repeated frame is rejected,
    and neither touches history. Feedback holds the orders the executor actually issued since
    the previous decision. They are committed on the previous snapshot before the new one,
    as in C01. With orders > 1 each order is committed before the next, as B04 does for
    orders in one frame.
    """

    def __init__(self, make_backend, slots, reset_on_start=True):
        self.backends = [make_backend() for _ in range(slots)]
        self.free = list(range(slots))
        self.games = {}
        self.reset_on_start = reset_on_start

    def start(self, match_id, map_name):
        if not self.free:
            raise RuntimeError("no free history slot")
        slot = self.free.pop(0)
        if self.reset_on_start:
            self.backends[slot].reset()
        self.backends[slot].set_map(map_name)
        self.games[match_id] = {
            "slot": slot,
            "last_frame": None,
            "answers": {},
            "started": False,
        }

    def end(self, match_id):
        self.free.append(self.games.pop(match_id)["slot"])

    def reset(self, match_id):
        game = self.games[match_id]
        self.backends[game["slot"]].reset()
        game.update(last_frame=None, started=False)

    def feed(self, game, backend, request):
        committed, skipped = 0, {}
        if game["started"]:
            previous = backend.current_enc()
            for action in request.get("feedback", []):
                targets, reason = backend.aspec.encode(previous, action)
                if targets is None:
                    skipped[reason] = skipped.get(reason, 0) + 1
                else:
                    backend.commit(targets)
                    committed += 1
        backend.observe(request["row"])
        game.update(started=True, last_frame=request["frame"])
        return committed, skipped

    def decide(self, request, keep_hidden=False):
        received = time.time_ns()
        game = self.games[request["match_id"]]
        backend = self.backends[game["slot"]]
        answer = {
            "match_id": request["match_id"],
            "decision_id": request["decision_id"],
            "source_frame": request["frame"],
        }
        if request["decision_id"] in game["answers"]:
            return dict(game["answers"][request["decision_id"]], status="retry")
        if game["last_frame"] is not None and request["frame"] <= game["last_frame"]:
            return dict(
                answer, status="rejected_out_of_order", last_frame=game["last_frame"]
            )

        committed, skipped = self.feed(game, backend, request)
        commands, hidden = [], []
        for index in range(request.get("orders", 1)):
            fields = R.greedy(backend)
            commands.append(backend.aspec.decode(backend.current_enc(), fields))
            if keep_hidden:
                hidden.append(backend.state()["h"].detach().cpu().clone())
            if index + 1 < request.get("orders", 1):
                backend.commit(fields)
        completed = time.time_ns()
        answer.update(
            status="ok",
            commands=commands,
            feedback_committed=committed,
            feedback_skipped=skipped,
            timestamps={
                "source_frame": request["frame"],
                "source_sim_seconds": request["frame"] / 30,
                "received_unix_ns": received,
                "completed_unix_ns": completed,
                "service_ms": (completed - received) / 1000000.0,
            },
        )
        if keep_hidden:
            answer["hidden"] = hidden
        game["answers"][request["decision_id"]] = answer
        return answer


def recorded_requests(clip, frames, match_id, first_decision=0):
    """Requests for recorded snapshots, with the recorded orders since the previous one as feedback."""
    requests, previous = [], None
    for index, frame in enumerate(frames):
        requests.append(
            {
                "match_id": match_id,
                "decision_id": first_decision + index,
                "frame": frame,
                "row": clip.row(frame),
                "orders": 1,
                "feedback": clip.preceding(previous, frame),
            }
        )
        previous = frame
    return requests


def replay_decision(make_backend, clip, decision_id, orders=1):
    """Reference answer for one recorded decision. Decision IDs index the match's snapshots in
    frame order. The snapshot's episode is replayed from its first frame with recorded feedback.
    """
    frames, runs = clip.episodes()
    if not 0 <= decision_id < len(frames):
        raise KeyError(f"decision must be in [0, {len(frames)})")
    frame = frames[decision_id]
    run = next(r for r in runs if frame in r)
    service = ReferenceService(make_backend, 1)
    service.start(clip.replay, clip.map_name)
    game = service.games[clip.replay]
    requests = recorded_requests(
        clip, run[: run.index(frame) + 1], clip.replay, frames.index(run[0])
    )
    for request in requests[:-1]:
        service.feed(game, service.backends[game["slot"]], request)
    requests[-1]["orders"] = orders
    answer = service.decide(requests[-1])
    answer["episode_first_frame"] = run[0]
    return answer


def run_service_checks(study):
    """Every game served next to others, reset, retried or reordered must answer exactly as the
    same game served alone."""
    study.service_rows = []
    gd = study.traces["trace_data01.json"]
    pw = study.traces["trace_pinewood.json"]
    span = lambda first, count: [first + STRIDE * i for i in range(count)]  # noqa: E731

    for device in study.devices:
        policy, fspec, aspec = study.load_models("trained_h8", device)
        make = partial(R.BACKENDS[study.backend], policy, fspec, aspec, None)

        def alone(clip, frames, match):
            service = ReferenceService(make, 1)
            service.start(match, clip.map_name)
            return [
                service.decide(r, True) for r in recorded_requests(clip, frames, match)
            ]

        def same(got, expected):
            if len(got) != len(expected):
                return False, float("inf")
            worst = 0.0
            for a, b in zip(got, expected):
                if a["commands"] != b["commands"]:
                    return False, float("inf")
                for x, y in zip(a["hidden"], b["hidden"]):
                    worst = max(worst, float((x - y).abs().max()))
            return worst <= study.tolerances["logit_abs"], worst

        def record(check, passed, **detail):
            study.service_rows.append(
                {
                    "device": str(device),
                    "check": check,
                    "passed": bool(passed),
                    **detail,
                }
            )
            print(
                f"Service {device} {check}: {'pass' if passed else 'FAIL'}", flush=True
            )

        # Mixed-length histories: three games interleaved, joining at different times.
        games = {
            "A": (gd, span(9000, 60), 0),
            "B": (pw, span(38070, 40), 15),
            "C": (gd, span(18000, 20), 35),
        }
        service = ReferenceService(make, 3)
        queues = {g: recorded_requests(c, f, g) for g, (c, f, _) in games.items()}
        got = {g: [] for g in games}
        for tick in range(100):
            for g, (clip, _, join) in games.items():
                if tick == join:
                    service.start(g, clip.map_name)
                if 0 <= tick - join < len(queues[g]):
                    got[g].append(service.decide(queues[g][tick - join], True))
        results = {g: same(got[g], alone(c, f, g)) for g, (c, f, _) in games.items()}
        record(
            "mixed_length_histories",
            all(ok for ok, _ in results.values()),
            decisions=sum(len(v) for v in got.values()),
            max_hidden_diff=max(w for _, w in results.values()),
        )

        # Slot reuse: game A ends and game B takes its slot. The control reuses it without reset.
        for reset_on_start in (True, False):
            service = ReferenceService(make, 1, reset_on_start)
            service.start("A", gd.map_name)
            for request in recorded_requests(gd, span(9000, 20), "A"):
                service.decide(request)
            service.end("A")
            service.start("B", gd.map_name)
            got_b = [
                service.decide(r, True)
                for r in recorded_requests(gd, span(18000, 20), "B")
            ]
            ok, worst = same(got_b, alone(gd, span(18000, 20), "B"))
            record(
                "slot_reuse" if reset_on_start else "slot_reuse_without_reset_control",
                ok == reset_on_start,
                decisions=len(got_b),
                max_hidden_diff=worst,
                note="" if reset_on_start else "expected to differ",
            )

        # Reset inside a game.
        service = ReferenceService(make, 1)
        service.start("A", gd.map_name)
        for request in recorded_requests(gd, span(4050, 20), "A"):
            service.decide(request)
        service.reset("A")
        after = [
            service.decide(r, True)
            for r in recorded_requests(gd, span(18000, 20), "A", 100)
        ]
        ok, worst = same(after, alone(gd, span(18000, 20), "A"))
        record(
            "reset_matches_fresh_game", ok, decisions=len(after), max_hidden_diff=worst
        )

        # Retries: decision 5 is sent again after decisions 5 and 6.
        frames = span(9000, 20)
        requests = recorded_requests(gd, frames, "A")
        service = ReferenceService(make, 1)
        service.start("A", gd.map_name)
        answers, retries = [], []
        for request in requests:
            answers.append(service.decide(request, True))
            if request["decision_id"] in (5, 6):
                retries.append(service.decide(requests[5], True))
        ok, worst = same(answers, alone(gd, frames, "A"))
        identical = all(
            r["status"] == "retry" and r["commands"] == answers[5]["commands"]
            for r in retries
        )
        record(
            "retries_are_idempotent",
            ok and identical,
            decisions=len(answers),
            max_hidden_diff=worst,
        )

        # Out-of-order frames: decision 11 arrives before decision 10. The late frame is rejected and
        # history equals a game that never saw it.
        service = ReferenceService(make, 1)
        service.start("A", gd.map_name)
        answers = {}
        for i in list(range(10)) + [11, 10] + list(range(12, 20)):
            request = dict(requests[i])
            if i == 11:
                request["feedback"] = gd.preceding(frames[9], frames[11])
            answers[i] = service.decide(request, True)
        rejected = answers[10]["status"] == "rejected_out_of_order"
        kept = [f for i, f in enumerate(frames) if i != 10]
        ok, worst = same(
            [answers[i] for i in range(20) if i != 10], alone(gd, kept, "A")
        )
        record(
            "out_of_order_frame_rejected",
            rejected and ok,
            decisions=19,
            max_hidden_diff=worst,
        )

        # Delayed responses: the same answers reach the executor 0 to 60 frames late.
        answers = alone(gd, span(14715, 40), "A")
        for delay in (0, 15, 30, 60):
            counts = {"issued_unchanged": 0, "corrected": 0, "rejected": 0}
            for answer in answers:
                state = gd.row(answer["source_frame"] + delay)["state"]
                for command in answer["commands"]:
                    out, log = A.check_executable(command, state, aspec.grid)
                    counts[
                        (
                            "rejected"
                            if out is None
                            else "corrected" if log else "issued_unchanged"
                        )
                    ] += 1
            record(
                f"delayed_response_{delay}_frames",
                True,
                decisions=len(answers),
                **counts,
            )

    # A target dies while the request is in flight: recorded ATTACK at frame 15002 on unit 23513.
    action = next(
        r for r in gd.requests if r["command_name"] == "ATTACK" and r["frame"] == 15002
    )
    sent, arrives = 15000, 15015
    _, fspec, aspec = study.load_models("trained_h8", torch.device("cpu"))
    encoded = fspec.encode(gd.row(sent), map_name=gd.map_name)
    order = aspec.decode(encoded, aspec.encode(encoded, action)[0])
    on_time, _ = A.check_executable(order, gd.row(sent)["state"], aspec.grid)
    late, log = A.check_executable(order, gd.row(arrives)["state"], aspec.grid)
    _, history_reason = aspec.encode(
        fspec.encode(gd.row(arrives), map_name=gd.map_name), action
    )
    alive = lambda f: any(
        int(u["id"]) == 23513 for u in gd.row(f)["state"]["units"]
    )  # noqa: E731
    study.stale_order = {
        "order": order,
        "sent_frame": sent,
        "arrival_frame": arrives,
        "target_in_view": {sent: alive(sent), arrives: alive(arrives)},
        "executor_on_time": "issued" if on_time else "rejected",
        "executor_on_arrival": [list(x) for x in log] if late is None else "issued",
        "history_if_reported_anyway": history_reason,
    }
    study.service_rows.append(
        {
            "device": "cpu",
            "check": "target_dies_in_flight",
            "passed": on_time is not None
            and late is None
            and history_reason == "target_not_in_observation",
        }
    )
    study.save_json("stale_order.json", study.stale_order)
    pd.DataFrame(study.service_rows).to_csv(
        study.run_dir / "service_checks.csv", index=False
    )
