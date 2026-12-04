"""Fixed recorded sequences, the replay loops every path runs, and the saved reference fixtures."""

import json
import time
import pandas as pd
import torch
from bar_policy import history as Hs
import parity_reference as R
from parity_study import CASES, CONFIGS, SCHEMA, STRIDE, sha256


def build_events(clip, segments, fspec, aspec):
    """An OBS for every snapshot, then the recorded orders until the next snapshot, encoded on
    it (C01's feedback rule). Orders the codec cannot encode are skipped with their reason.
    """
    events, skipped = [], {}
    for index, (first, count) in enumerate(segments):
        if index:
            events.append({"t": "reset"})
        for i in range(count):
            frame = first + STRIDE * i
            events.append({"t": "obs", "frame": frame})
            encoded = fspec.encode(clip.row(frame), map_name=clip.map_name)
            for action in clip.preceding(frame, frame + STRIDE):
                targets, reason = aspec.encode(encoded, action)
                if targets is None:
                    skipped[reason] = skipped.get(reason, 0) + 1
                else:
                    events.append(
                        {
                            "t": "cmd",
                            "frame": action["frame"],
                            "targets": targets,
                            "action": action,
                        }
                    )
    return events, skipped


def apply(backend, clip, event):
    if event["t"] == "reset":
        backend.reset()
    elif event["t"] == "obs":
        backend.observe(clip.row(event["frame"]))
    else:
        backend.commit(event["targets"])


def teacher_forced(
    study, backend, clip, events, case, conditions=None, temperature=1.0
):
    """A decision after every token. Both paths get the same conditioning action: the next
    recorded order when there is one, otherwise the reference's greedy order."""
    rows, decision = [], 0
    for index, event in enumerate(events):
        apply(backend, clip, event)
        if event["t"] == "reset":
            continue
        following = events[index + 1] if index + 1 < len(events) else None
        fields = R.greedy(backend)
        if following is not None and following["t"] == "cmd":
            conditioning, source = following["targets"], "recorded_next_order"
        else:
            conditioning = conditions[decision] if conditions is not None else fields
            source = "reference_greedy"

        state = backend.state()
        units = len(state["enc"].unit_ids)
        logits = R.head_logits(backend, conditioning)
        sampled, later = R.sample_order(
            backend, R.uniforms(study.seed, case, decision), temperature
        )
        observation = event["t"] == "obs"
        rows.append(
            {
                "decision": decision,
                "token": event["t"],
                "frame": event["frame"],
                "units": units,
                "unit_ids": [int(u) for u in state["enc"].unit_ids],
                "own": state["own"][0, :units].cpu().clone(),
                "vt": state["vt"][0, :units].cpu().clone(),
                "padding_masked": not bool(
                    state["own"][0, units:].any() or state["vt"][0, units:].any()
                ),
                "state_token": (
                    state["state_token"][0].float().cpu().clone()
                    if observation
                    else None
                ),
                "unit_repr": (
                    state["unit_repr"][0, :units].float().cpu().clone()
                    if observation
                    else None
                ),
                "conditioning": conditioning,
                "conditioning_source": source,
                "logits": R.trim(logits, conditioning, backend.aspec, units),
                "greedy": fields,
                "greedy_order": backend.aspec.decode(state["enc"], fields),
                "sampled": sampled,
                "sampled_later": R.trim(later, sampled, backend.aspec, units),
            }
        )
        decision += 1
    return rows


def closed_loop(study, backend, clip, events, case, sample, temperature=1.0):
    """Fixed-seed action feedback: one order per snapshot, and the path commits its own order."""
    orders, decision = [], 0
    for event in events:
        if event["t"] == "cmd":
            continue
        apply(backend, clip, event)
        if event["t"] == "reset":
            continue
        if sample:
            fields, _ = R.sample_order(
                backend, R.uniforms(study.seed, case + "/closed", decision), temperature
            )
        else:
            fields = R.greedy(backend)
        orders.append(backend.aspec.decode(backend.current_enc(), fields))
        backend.commit(fields)
        decision += 1
    return orders


def build_fixtures(study):
    """Run the reference path on CPU for every configuration and case and save the results."""
    torch.manual_seed(study.seed)
    study.fixture_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": SCHEMA, "seed": study.seed, "configs": {}, "cases": {}}
    case_rows = []

    for config in study.configs:
        policy, fspec, aspec = study.load_models(config, torch.device("cpu"))
        manifest["configs"][config] = study.config_versions[config]
        for case, (trace, segments) in CASES.items():
            clip = study.traces[trace]
            start = time.time()
            events, skipped = build_events(clip, segments, fspec, aspec)
            make = lambda: R.ReferenceBackend(
                policy, fspec, aspec, clip.map_name
            )  # noqa: E731
            decisions = teacher_forced(study, make(), clip, events, case)
            loops = {
                "greedy": closed_loop(study, make(), clip, events, case, False),
                "sampled": closed_loop(study, make(), clip, events, case, True),
            }
            path = study.fixture_dir / config / f"{case}.pt"
            path.parent.mkdir(exist_ok=True)
            torch.save(
                {
                    "schema": SCHEMA,
                    "config": config,
                    "history": CONFIGS[config][1],
                    "case": case,
                    "trace": trace,
                    "trace_sha256": sha256(clip.path),
                    "segments": segments,
                    "events": events,
                    "skipped_orders": skipped,
                    "decisions": decisions,
                    "closed_loop": loops,
                    "versions": study.config_versions[config],
                },
                path,
            )
            manifest["cases"].setdefault(case, {"trace": trace, "segments": segments})
            manifest["cases"][case].setdefault("fixtures", {})[config] = {
                "file": str(path.relative_to(study.fixture_dir)),
                "sha256": sha256(path),
            }
            case_rows.append(
                {
                    "config": config,
                    "case": case,
                    "replay": clip.replay,
                    "first_frames": " ".join(str(first) for first, _ in segments),
                    "snapshots": sum(count for _, count in segments),
                    "decisions": len(decisions),
                    "recorded_orders": sum(e["t"] == "cmd" for e in events),
                    "most_orders_after_one_snapshot": longest_burst(events),
                    "skipped_orders": sum(skipped.values()),
                    "skip_reasons": json.dumps(skipped),
                    "max_units": max(d["units"] for d in decisions),
                    "reference_padding_masked": all(
                        d["padding_masked"] for d in decisions
                    ),
                }
            )
            print(
                f"Built {config} {case}: {len(decisions)} decisions, {time.time() - start:.1f} s",
                flush=True,
            )

    manifest["reference_vs_training_pass"] = check_reference(study)
    (study.fixture_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n"
    )
    pd.DataFrame(case_rows).to_csv(study.run_dir / "cases.csv", index=False)


def longest_burst(events):
    best = run = 0
    for event in events:
        run = run + 1 if event["t"] == "cmd" else 0
        best = max(best, run)
    return best


@torch.no_grad()
def check_reference(study):
    """The reference path must equal Team B's own training pass (HistoryPolicy.run, then
    teacher_forced) on the B04 event-anchored validation episodes."""
    policy, fspec, aspec = study.load_models("trained_h8", torch.device("cpu"))
    items = []
    for pair in json.loads((study.source_dir / "event_pairs.json").read_text()):
        encoded = fspec.encode(pair, map_name="Great Divide V1")
        target, _ = aspec.encode(encoded, pair["action"])
        items.append((encoded, target, pair))
    episodes = Hs.build_episodes(
        items, lambda row: (row["view_team"], row["action"]["frame"] // 1800)
    )

    worst, orders = 0.0, 0
    for episode in episodes:
        dec_in, own, valid, y, _ = policy.run([episode], "cpu")
        training = policy.decoder.teacher_forced(dec_in, own, valid, y)
        reference = R.ReferenceBackend(policy, fspec, aspec, "Great Divide V1")
        n = 0
        for kind, ref in zip(episode.kind, episode.ref):
            if kind == Hs.OBS:
                reference.obs.append(episode.obs[ref])
                reference.kind.append(kind)
                reference.ref.append(len(reference.obs) - 1)
                reference.step.append(len(reference.obs) - 1)
                reference.cached = None
                continue
            target = episode.items[ref][1]
            got = R.head_logits(reference, target)
            for field in (
                "type",
                "recipients",
                "target",
                "facing",
                "radius",
                "options",
            ):
                expected = training[field][n : n + 1, ..., : got[field].shape[-1]]
                live = got[field] > R.NEG_LIMIT
                worst = max(worst, float((got[field] - expected).abs()[live].max()))
            reference.commit(target)
            n += 1
            orders += 1

    result = {
        "episodes": len(episodes),
        "orders": orders,
        "max_abs_logit_diff": worst,
        "within_tolerance": worst <= study.tolerances["logit_abs"],
    }
    print("Reference vs training pass:", result, flush=True)
    return result
