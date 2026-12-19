"""Evaluate the fixed validation orders, head distributions and action feedback."""

import json
import math
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from helpers.precision import load, context, helper_dir




def summarize_feedback(output, inputs):
    """Check the saved own-action orders against the exact recorded observation."""
    sys.path.insert(0, str(inputs))
    from bar_policy import actions as A, features as F

    # Reuse the same fixed C02 windows without importing its model runner.
    sys.path.insert(0, str(helper_dir() / "c02"))
    from parity_study import CASES

    specs = {
        h: A.ActionSpec.from_json(
            torch.load(inputs / f"temporal_h{h}.pt", map_location="cpu", weights_only=False)[
                "action_spec"
            ]
        )
        for h in (1, 8)
    }
    traces = {
        name: json.loads((inputs / name).read_text())
        for name in ("trace_data01.json", "trace_pinewood.json")
    }
    details = []
    examples = {}
    for group, backend in (("feedback", "eager"), ("graph_feedback", "graph")):
        for path in sorted((output / group).glob("*/h*/orders.json")):
            history = int(path.parent.name[1:])
            mode = path.parent.parent.name
            orders = json.loads(path.read_text())
            reference = json.loads(
                (output / group / "fp32" / path.parent.name / "orders.json").read_text()
            )
            for key, values in orders.items():
                case, decoding = key.split("/")
                trace, segments = CASES[case]
                frames = [first + i * 15 for first, count in segments for i in range(count)]
                for index, (frame, order, ref) in enumerate(zip(frames, values, reference[key])):
                    state = traces[trace]["states"][str(frame)]["state"]
                    units = {int(u["id"]): u for u in state["units"]}
                    checked, changes = A.check_executable(order, state, specs[history].grid)
                    target_required = (
                        order["command_id"] in F.UNIT_TARGET_COMMANDS and len(order["params"]) == 1
                    )
                    target = units.get(int(order["params"][0])) if target_required else None
                    invalid = target_required and (
                        target is None or (target.get("health") or 0) <= 0
                    )
                    same_command = order["command_id"] == ref["command_id"]
                    recipient_change = order["unit_ids"] != ref["unit_ids"]
                    parameter_change = order["params"] != ref["params"] or order.get(
                        "params_per_unit"
                    ) != ref.get("params_per_unit")
                    option_change = order["options"] != ref["options"]
                    target_switch = (
                        same_command
                        and target_required
                        and len(ref["params"]) == 1
                        and order["params"] != ref["params"]
                    )
                    options_only = (
                        same_command
                        and option_change
                        and not recipient_change
                        and not parameter_change
                    )
                    if backend == "eager" and history == 8:
                        for category, changed in [
                            ("target_switch", target_switch),
                            ("options_only", options_only),
                        ]:
                            if changed and category not in examples:
                                examples[category] = {
                                    "precision": mode,
                                    "history": history,
                                    "case": case,
                                    "decoding": decoding,
                                    "index": index,
                                    "frame": frame,
                                    "reference": ref,
                                    "candidate": order,
                                }
                    details.append(
                        {
                            "backend": backend,
                            "precision": mode,
                            "history": history,
                            "case": case,
                            "decoding": decoding,
                            "index": index,
                            "frame": frame,
                            "order_agreement": order == ref,
                            "target_required": target_required,
                            "invalid_target": invalid,
                            "rejected": checked is None,
                            "modified": bool(changes),
                            "command_changed": not same_command,
                            "recipients_changed": recipient_change,
                            "parameters_changed": parameter_change,
                            "options_changed": option_change,
                            "target_switch": target_switch,
                            "options_only": options_only,
                        }
                    )
    table = pd.DataFrame(details)
    table.to_csv(output / "feedback_orders.csv.gz", index=False)
    rows = []
    keys = ["backend", "precision", "history", "case", "decoding"]
    for key, group in table.groupby(keys):
        changed = group[~group.order_agreement]
        rows.append(
            dict(
                zip(keys, key),
                decisions=len(group),
                order_agreement=group.order_agreement.mean(),
                first_divergence=int(changed.iloc[0]["index"]) if len(changed) else None,
                target_orders=int(group.target_required.sum()),
                invalid_targets=int(group.invalid_target.sum()),
                rejected=int(group.rejected.sum()),
                modified=int(group.modified.sum()),
                command_changes=int(group.command_changed.sum()),
                recipient_changes=int(group.recipients_changed.sum()),
                parameter_changes=int(group.parameters_changed.sum()),
                option_changes=int(group.options_changed.sum()),
                target_switches=int(group.target_switch.sum()),
                options_only=int(group.options_only.sum()),
            )
        )
    pd.DataFrame(rows).to_csv(output / "feedback_checks.csv", index=False)
    validation = []
    for path in sorted((output / "quality").glob("*/h*/disagreements.json")):
        for value in json.loads(path.read_text()):
            validation.append(
                {
                    "precision": path.parent.parent.name,
                    "history": int(path.parent.name[1:]),
                    **value,
                }
            )
    (output / "disagreements.json").write_text(
        json.dumps({"validation": validation, "own_feedback_examples": examples}, indent=2)
    )


def saved_head_checks(output):
    rows = []
    for folder, backend in (("quality", "eager"), ("graph_quality", "graph")):
        for path in sorted((output / folder).glob("*/h*/heads.pt")):
            values = torch.load(path, map_location="cpu", weights_only=False)
            reference = torch.load(
                output / "quality/fp32" / path.parent.name / "heads.pt",
                map_location="cpu",
                weights_only=False,
            )
            mappings, masks, nonfinite, equal = 0, 0, 0, 0
            for value, ref in zip(values, reference):
                mappings += value["unit_ids"] != ref["unit_ids"]
                masks += not (
                    torch.equal(value["own"], ref["own"])
                    and torch.equal(value["valid"], ref["valid"])
                )
                equal += value["order"] == ref["order"]
                for field, logits in value["heads"].items():
                    allowed = (
                        value["own"]
                        if field == "recipients"
                        else (
                            value["valid"]
                            if field == "target"
                            else torch.ones_like(logits, dtype=torch.bool)
                        )
                    )
                    nonfinite += not bool(torch.isfinite(logits[allowed]).all())
            rows.append(
                {
                    "backend": backend,
                    "precision": path.parent.parent.name,
                    "history": int(path.parent.name[1:]),
                    "orders": len(values),
                    "mapping_failures": mappings,
                    "mask_failures": masks,
                    "nonfinite_heads": nonfinite,
                    "reference_action_matches": equal,
                }
            )
    pd.DataFrame(rows).to_csv(output / "head_checks.csv", index=False)
