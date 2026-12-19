"""Compare native outputs, cache state and conditioned action-head logits."""

import gc
import json
import time
import numpy as np
import pandas as pd
import torch
from bar_reference import DecisionRunner, fence
from bar_policy import history as Hs, history_model as HM, action_decoder as D


@torch.inference_mode()
def compare_native(study, config, clip, phase, device, deep=False):
    timed = DecisionRunner(study, config, clip, device)
    native = DecisionRunner(study, config, clip, device)
    first = clip.endpoints[phase][0]
    frames = list(
        range(
            first - study.context_observations * 15,
            first + (200 if deep else 1) * 15,
            15,
        )
    )
    selected = set(np.linspace(0, len(frames) - 1, 4, dtype=int))
    rows, token_vectors, token_steps = ([], [], [])

    if native.stream:
        original_push = native.stream._push

        def capture(x):
            token_vectors.append(x.detach().clone())
            token_steps.append(native.stream.step)
            original_push(x)

        native.stream._push = capture

    for index, frame in enumerate(frames):
        result = timed.decide(frame)
        reference_start = time.perf_counter_ns()
        reference_orders = native.native(frame)
        payload = json.dumps({"orders": reference_orders}, allow_nan=False).encode()
        fence(device)
        native_wall_ms = (time.perf_counter_ns() - reference_start) / 1000000.0

        if index in selected:
            hidden_diff = 0.0
            if timed.stream:
                hidden_diff = float(
                    (timed.stream.last - native.stream.last).abs().max()
                )
            rows.append(
                {
                    **config,
                    "device": str(device),
                    "replay": clip.replay,
                    "phase": phase,
                    "frame": frame,
                    "check": "instrumented_vs_native",
                    "orders_match": result["orders"] == reference_orders,
                    "max_hidden_diff": hidden_diff,
                    "cache_tokens": result["cache_tokens"],
                    "history_observations": result["history_observations"],
                    "native_unpaced_wall_ms": native_wall_ms,
                    "instrumented_service_ms": result["service_ms"],
                }
            )

    if native.stream:
        x = torch.stack([v[0] for v in token_vectors])[None]
        pos = torch.arange(x.shape[1], device=device)[None]
        steps = torch.tensor([token_steps], device=device)
        valid = torch.ones_like(steps, dtype=torch.bool)
        full = native.policy.history(
            x, pos, Hs.history_mask(steps, valid, config["history"])
        )[:, -1]
        cur = native.stream.cur
        fields = native.decoder.decode(
            {"state_token": full, "unit_repr": cur[1]["unit_repr"]},
            cur[2],
            cur[3],
            sample=False,
        )[0]
        rows.append(
            {
                **config,
                "device": str(device),
                "replay": clip.replay,
                "phase": phase,
                "frame": frames[-1],
                "check": "stream_vs_masked_full",
                "orders_match": native.aspec.decode(cur[0], fields)
                == native.stream.predict(sample=False)[1],
                "max_hidden_diff": float((full - native.stream.last).abs().max()),
                "cache_tokens": native.stream.cache_size(),
                "history_observations": min(config["history"], len(frames)),
            }
        )
        native.stream._push = original_push
        native.stream.reset()
        fresh = HM.HistoryStream(
            native.policy, native.fspec, native.aspec, clip.map_name
        )
        native.stream.observe(clip.states[str(frames[0])])
        fresh.observe(clip.states[str(frames[0])])

        rows.append(
            {
                **config,
                "device": str(device),
                "replay": clip.replay,
                "phase": phase,
                "frame": frames[0],
                "check": "reset_vs_fresh",
                "orders_match": native.stream.predict()[1] == fresh.predict()[1],
                "max_hidden_diff": float((native.stream.last - fresh.last).abs().max()),
                "cache_tokens": native.stream.cache_size(),
                "history_observations": 1,
            }
        )

    del timed, native
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


@torch.inference_mode()
def check_event_replay(study, config, device):
    """Preserve B04's event-anchored episode/conditioning convention for a native check."""
    policy, _, decoder, fspec, aspec = study.load_models(config, device)
    source_pairs = json.loads((study.source_dir / "event_pairs.json").read_text())
    items = []
    for pair in source_pairs:
        encoded = fspec.encode(pair, map_name="Great Divide V1")
        target, reason = aspec.encode(encoded, pair["action"])
        items.append((encoded, target, pair))

    episodes = Hs.build_episodes(
        items, lambda row: (row["view_team"], row["action"]["frame"] // 1800)
    )

    rows = []
    for episode in episodes:
        dec_in, own, valid, y, _ = policy.run([episode], device)
        reference_logits = decoder.teacher_forced(dec_in, own, valid, y)
        native_orders = decoder.decode(dec_in, own, valid, sample=False)
        stream = HM.HistoryStream(policy, fspec, aspec, "Great Divide V1")
        item_index = 0
        for kind, reference in zip(episode.kind, episode.ref):
            if kind == Hs.OBS:
                pair = next(
                    (
                        row
                        for (enc, _, row) in episode.items
                        if enc is episode.obs[reference]
                    )
                )
                stream.observe(pair)
            else:
                encoded, target, pair = episode.items[reference]
                fields, order = stream.predict(sample=False)
                expected = aspec.decode(encoded, native_orders[item_index])

                current = stream.cur
                target_batch = {
                    key: value.to(device)
                    for (key, value) in D.collate_targets(
                        [target], len(encoded.unit_ids), policy.max_recipients
                    ).items()
                }
                logits = decoder.teacher_forced(
                    {"state_token": stream.last, "unit_repr": current[1]["unit_repr"]},
                    current[2],
                    current[3],
                    target_batch,
                )

                for field, got in logits.items():
                    ref = reference_logits[field][item_index : item_index + 1]
                    if field in ("recipients", "target"):
                        ref = ref[..., : got.shape[-1]]
                    diff = (got - ref).abs()
                    rows.append(
                        {
                            **config,
                            "device": str(device),
                            "episode": str(episode.key),
                            "frame": pair["action"]["frame"],
                            "field": field,
                            "max_abs_diff": float(diff.max()),
                            "mean_abs_diff": float(diff.mean()),
                            "top1_agreement": bool(
                                torch.equal(got.argmax(-1), ref.argmax(-1))
                            ),
                            "orders_match": order == expected,
                        }
                    )

                stream.commit(target)
                item_index += 1

    del policy
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def run_checks(study):
    study.check_rows = []
    study.event_checks = []
    for device in study.devices:
        for config in study.configs:
            for clip in study.clips:
                for phase in study.phases:
                    study.check_rows.extend(
                        compare_native(
                            study,
                            config,
                            clip,
                            phase,
                            device,
                            deep=clip is study.clips[0] and phase == "late",
                        )
                    )
            pd.DataFrame(study.check_rows).to_csv(
                study.run_dir / "native_checks.csv", index=False
            )
            print(
                f"Compared {device}: {config['model']} H={config['history']}",
                flush=True,
            )
            if config["model"].startswith("trained_temporal"):
                study.event_checks.extend(check_event_replay(study, config, device))
                pd.DataFrame(study.event_checks).to_csv(
                    study.run_dir / "event_replay_checks.csv", index=False
                )
