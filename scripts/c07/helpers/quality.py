"""Evaluate the fixed validation orders, head distributions and action feedback."""

import json
import sys

import numpy as np
import pandas as pd
import torch

from helpers.precision import load, context, helper_dir
from helpers.heads import nll, head_difference


def encode_validation(inputs, fspec, aspec):
    """Encode recorded commands and group their histories into episodes."""
    from bar_policy import history as Hs

    raw = json.loads((inputs / "event_pairs.json").read_text())
    map_name = json.loads((inputs / "trace_data01.json").read_text())["map_name"]
    items, skipped = [], {}
    for order in raw:
        enc = fspec.encode(order["state"], map_name=map_name)
        target, reason = aspec.encode(enc, order["action"])
        if target is None:
            skipped[reason] = skipped.get(reason, 0) + 1
        else:
            items.append((enc, target, order))
    episodes = Hs.build_episodes(items, lambda o: (o["view_team"], int(o["state_frame"] // 1800)))
    return episodes, skipped, map_name


def evaluate_decision(backend, enc, target, order, aspec, decision):
    """Measure one prediction against its recorded command label."""
    import parity_reference as R
    from bar_policy import actions as A, training as T

    state = backend.state()
    logits = R.head_logits(backend, target)
    losses = nll(logits, target, state["own"], aspec)
    fields = R.greedy(backend)
    decoded = aspec.decode(backend.current_enc(), fields)
    checked, changes = A.check_executable(decoded, order["state"], aspec.grid)
    predicted_type = fields["type"]
    target_required = bool(aspec.mask[predicted_type, A.FIELDS.index("target")])
    invalid_target = target_required and not bool(state["vt"][0, fields["target"]])
    count = len(enc.unit_ids)
    trimmed = R.trim(logits, target, aspec, count)
    row = {
        "decision": decision,
        "frame": order["action"]["frame"],
        "view_team": order["view_team"],
        **T.slice_labels(enc, order, aspec.types[target["type"]].split("@")[0]),
        "units_retained": count,
        "nll_total": sum(losses.values()),
        "type_correct": fields["type"] == target["type"],
        "recipients_correct": set(fields["recipients"]) == set(target["recipients"]),
        "rejected": checked is None,
        "modified": bool(changes),
        "target_required": target_required,
        "invalid_target": invalid_target,
        **{f"nll_{k}": v for k, v in losses.items()},
    }
    record = {
        "heads": trimmed,
        "own": state["own"][0, :count].cpu().clone(),
        "valid": state["vt"][0, :count].cpu().clone(),
        "unit_ids": [int(i) for i in enc.unit_ids],
        "order": decoded,
        "fields": fields,
        "frame": row["frame"],
    }
    return row, record, losses


def compare_decision(row, record, reference, losses):
    """Compare decoded actions and conditional heads with FP32."""
    heads = []
    trimmed = record["heads"]
    fields = record["fields"]
    decoded = record["order"]
    target_required = row["target_required"]
    if reference is not None:
        ref = reference
        mapping = (
            ref["unit_ids"] == record["unit_ids"]
            and torch.equal(ref["own"], record["own"])
            and torch.equal(ref["valid"], record["valid"])
        )
        if not mapping:
            raise ValueError("Unit mapping or allowed-target masks changed.")
        row["order_agreement"] = decoded == ref["order"]
        row["type_changed"] = fields["type"] != ref["fields"]["type"]
        row["recipients_changed"] = decoded["unit_ids"] != ref["order"]["unit_ids"]
        row["options_changed"] = decoded["options"] != ref["order"]["options"]
        row["parameters_changed"] = decoded["params"] != ref["order"][
            "params"
        ] or decoded.get("params_per_unit") != ref["order"].get("params_per_unit")
        row["target_changed"] = (
            not row["type_changed"]
            and target_required
            and fields["target"] != ref["fields"]["target"]
        )
        for field in losses:
            diff = head_difference(
                ref["heads"][field],
                trimmed[field],
                field,
                record["own"],
                record["valid"],
            )
            heads.append({"decision": row["decision"], "field": field, **diff})
    else:
        row["order_agreement"] = True
        for field in losses:
            head_difference(
                trimmed[field], trimmed[field], field, record["own"], record["valid"]
            )
    return heads


def save_quality(output, rows, records, heads, expected, skipped, backend):
    """Save predictions, losses and representative disagreements."""
    output.mkdir(parents=True, exist_ok=True)
    torch.save(records, output / "heads.pt")
    pd.DataFrame(rows).to_csv(output / "orders.csv", index=False)
    if expected is not None:
        examples = []
        for row, record, ref in zip(rows, records, expected):
            if not row["order_agreement"]:
                examples.append(
                    {"metrics": row, "reference": ref["order"], "candidate": record["order"]}
                )
        (output / "disagreements.json").write_text(json.dumps(examples, indent=2))
    pd.DataFrame(heads, columns=["decision", "field", "max_abs", "kl", "top1_agreement"]).to_csv(
        output / "head_errors.csv", index=False
    )
    (output / "skipped.json").write_text(json.dumps(skipped, indent=2))
    (output / "summary.json").write_text(
        json.dumps(
            {
                "orders": len(rows),
                "mean_nll": float(np.mean([r["nll_total"] for r in rows])),
                "type_accuracy": float(np.mean([r["type_correct"] for r in rows])),
                "order_agreement": float(np.mean([r["order_agreement"] for r in rows])),
                "reject_rate": float(np.mean([r["rejected"] for r in rows])),
                "invalid_targets": sum(r["invalid_target"] for r in rows),
                "target_orders": sum(r["target_required"] for r in rows),
                "cache_key_dtypes": sorted(
                    set(str(k.dtype) for k, v, steps in backend.stream.cache)
                ),
                "cache_value_dtypes": sorted(
                    set(str(v.dtype) for k, v, steps in backend.stream.cache)
                ),
            },
            indent=2,
        )
    )



def evaluate(inputs, history, mode, device, output, reference=None, graph=False):
    """Evaluate a checkpoint with recorded-command history feedback."""
    sys.path[:0] = [str(inputs), str(helper_dir() / "c02")]
    import parity_reference as R

    policy, fspec, aspec, meta = load(inputs, history, mode, device)
    episodes, skipped, map_name = encode_validation(inputs, fspec, aspec)
    expected = torch.load(reference, map_location="cpu", weights_only=False) if reference else None
    records, rows, heads = [], [], []

    with context(mode), torch.inference_mode():
        for episode in episodes:
            backend = make_backend(R, policy, fspec, aspec, map_name, graph)
            previous = None
            for enc, target, order in episode.items:
                if order["state_frame"] != previous:
                    backend.observe(order["state"])
                    previous = order["state_frame"]

                row, record, losses = evaluate_decision(backend, enc, target, order, aspec, len(rows))
                reference_record = expected[len(records)] if expected is not None else None
                heads.extend(compare_decision(row, record, reference_record, losses))
                records.append(record)
                rows.append(row)
                backend.commit(target)

    save_quality(output, rows, records, heads, expected, skipped, backend)


def feedback(inputs, history, mode, device, output, graph=False):
    sys.path[:0] = [str(inputs), str(helper_dir() / "c02")]
    import parity_reference as R
    from parity_fixtures import build_events, closed_loop
    from parity_study import RecordedClip, CASES
    from types import SimpleNamespace

    policy, fspec, aspec, _ = load(inputs, history, mode, device)
    clips = {
        name: RecordedClip(inputs / name) for name in ("trace_data01.json", "trace_pinewood.json")
    }
    result = {}
    with context(mode), torch.inference_mode():
        for case, (trace, segments) in CASES.items():
            clip = clips[trace]
            events, skipped = build_events(clip, segments, fspec, aspec)
            for sampled in (False, True):
                backend = make_backend(R, policy, fspec, aspec, clip.map_name, graph)
                result[case + ("/sampled" if sampled else "/greedy")] = closed_loop(
                    SimpleNamespace(seed=2026), backend, clip, events, case, sampled
                )
    output.mkdir(parents=True, exist_ok=True)
    (output / "orders.json").write_text(json.dumps(result))


def make_backend(reference, policy, fspec, aspec, map_name, graph):
    backend = reference.StreamBackend(policy, fspec, aspec, map_name)
    if graph:
        from bar_runtime import install

        install(policy, "cuda_graph_decoder", backend.stream)
    return backend
