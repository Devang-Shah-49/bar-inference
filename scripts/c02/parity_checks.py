"""Compare a decision path with the saved reference fixtures, and the negative controls."""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
import parity_reference as R
from parity_fixtures import closed_loop, teacher_forced
from parity_study import CONTROLS, sha256

BERNOULLI = ("recipients", "options")


def compare_head(study, reference, got, field):
    """Error, KL divergence and top-choice agreement for one head."""
    reference, got = reference.double(), got.double()
    if reference.shape != got.shape:
        return {"mask_ok": False}
    masked = reference <= R.NEG_LIMIT
    mask_ok = bool(torch.equal(masked, got <= R.NEG_LIMIT))
    live = ~masked & (got > R.NEG_LIMIT)
    diff = (reference - got).abs()[live]
    tolerance = (
        study.tolerances["logit_abs"]
        + study.tolerances["logit_rel"] * reference.abs()[live]
    )
    result = {
        "mask_ok": mask_ok,
        "max_abs": float(diff.max()) if diff.numel() else 0.0,
        "mean_abs": float(diff.mean()) if diff.numel() else 0.0,
        "within_tol": bool((diff <= tolerance).all()),
    }

    rows_ref = reference.reshape(-1, reference.shape[-1])
    rows_got = got.reshape(-1, got.shape[-1])
    margin = study.tolerances["tie_margin"]
    if field in BERNOULLI:
        a, b = rows_ref.clamp(min=-50), rows_got.clamp(min=-50)
        p = torch.sigmoid(a)
        kl = p * (Fn.logsigmoid(a) - Fn.logsigmoid(b)) + (1 - p) * (
            Fn.logsigmoid(-a) - Fn.logsigmoid(-b)
        )
        kl = float(kl[~masked.reshape(rows_ref.shape)].sum())
        flipped = (rows_ref > 0) != (rows_got > 0)
        agree = not bool(flipped.any())
        tie = not agree and bool((rows_ref[flipped].abs() < margin).all())
    else:
        a, b = torch.log_softmax(rows_ref, -1), torch.log_softmax(rows_got, -1)
        kl = float((a.exp() * (a - b)).nan_to_num(0.0).sum(-1).max())
        agree = bool(torch.equal(rows_ref.argmax(-1), rows_got.argmax(-1)))
        top = rows_ref.topk(min(2, rows_ref.shape[-1]), -1).values
        gap = (
            top[:, 0] - top[:, -1]
            if top.shape[-1] > 1
            else torch.full_like(top[:, 0], 1e9)
        )
        tie = not agree and bool((gap < margin).any())
    result.update({"kl": kl, "top1_agree": agree, "top1_tie": tie})
    return result


def classify(study, same_inputs, heads):
    """Changed observations or masks are kept apart from rounding differences."""
    if not same_inputs or not all(h["mask_ok"] for h in heads.values()):
        return "inputs_changed"
    if all(h["max_abs"] == 0.0 for h in heads.values()):
        return "exact"
    within = all(
        h["within_tol"]
        and h["kl"] <= study.tolerances["kl_max"]
        and (h["top1_agree"] or h["top1_tie"])
        for h in heads.values()
    )
    return "rounding" if within else "mismatch"


def first_divergence(reference, got):
    for index, (a, b) in enumerate(zip(reference, got)):
        if a != b:
            return index
    return None if len(reference) == len(got) else min(len(reference), len(got))


def check_case(study, fixture, backend_class, policy, fspec, aspec, temperature=1.0):
    clip = study.traces[fixture["trace"]]
    if sha256(clip.path) != fixture["trace_sha256"]:
        raise RuntimeError(
            "recorded trace differs from the one the fixture was built on"
        )
    make = lambda: backend_class(policy, fspec, aspec, clip.map_name)  # noqa: E731
    case, events = fixture["case"], fixture["events"]
    expected = fixture["decisions"]
    got = teacher_forced(
        study,
        make(),
        clip,
        events,
        case,
        conditions=[d["conditioning"] for d in expected],
        temperature=temperature,
    )

    rows = []
    for ref, new in zip(expected, got):
        mapping = ref["unit_ids"] == new["unit_ids"]
        same_inputs = (
            mapping
            and torch.equal(ref["own"], new["own"])
            and torch.equal(ref["vt"], new["vt"])
            and new["padding_masked"]
        )
        heads = {
            f: compare_head(study, ref["logits"][f], new["logits"][f], f)
            for f in R.HEADS
        }
        row = {
            "case": case,
            "decision": ref["decision"],
            "token": ref["token"],
            "frame": ref["frame"],
            "units": ref["units"],
            "conditioning_source": ref["conditioning_source"],
            "unit_mapping_equal": mapping,
            "inputs_equal": same_inputs,
            "class": classify(study, same_inputs, heads),
            "greedy_order_equal": ref["greedy_order"] == new["greedy_order"],
            "sampled_type_equal": ref["sampled"]["type"] == new["sampled"]["type"],
            "sampled_recipients_equal": ref["sampled"]["recipients"]
            == new["sampled"]["recipients"],
            "sampled_order_equal": ref["sampled"] == new["sampled"],
            "any_tie": any(h["top1_tie"] for h in heads.values()),
        }
        if ref["state_token"] is not None and mapping:
            row["encoder_max_abs"] = max(
                float((ref["state_token"] - new["state_token"]).abs().max()),
                float((ref["unit_repr"] - new["unit_repr"]).abs().max()),
            )
        if row["sampled_type_equal"] and row["sampled_recipients_equal"]:
            later = [
                compare_head(study, ref["sampled_later"][f], new["sampled_later"][f], f)
                for f in ("target", "facing", "radius", "options", "location")
            ]
            row["own_sampled_later_max_abs"] = max(
                h.get("max_abs", np.inf) for h in later
            )
        for field, h in heads.items():
            for key in (
                "max_abs",
                "mean_abs",
                "kl",
                "top1_agree",
                "top1_tie",
                "mask_ok",
            ):
                row[f"{field}_{key}"] = h[key] if key in h else None
        rows.append(row)

    loops = {
        mode: first_divergence(
            fixture["closed_loop"][mode],
            closed_loop(
                study, make(), clip, events, case, mode == "sampled", temperature
            ),
        )
        for mode in ("greedy", "sampled")
    }
    return rows, loops


def problems(study, frame, loops):
    found = []
    if (frame["class"] == "inputs_changed").any():
        found.append("unit mapping or masks changed")
    if (frame["class"] == "mismatch").any():
        found.append("logits beyond tolerance")
    if (
        "encoder_max_abs" in frame
        and (frame["encoder_max_abs"] > study.tolerances["encoder_abs"]).any()
    ):
        found.append("encoder output beyond tolerance")
    if (~frame["greedy_order_equal"] & ~frame["any_tie"]).any():
        found.append("greedy decoded order differs")
    if (~frame["sampled_order_equal"] & ~frame["any_tie"]).any():
        found.append("same-seed sampled order differs")
    for mode, first in loops.items():
        if first is not None:
            found.append(f"{mode} closed loop diverges at decision {first}")
    return found


def compare_path(study, label, backend_class, device, configs, temperature=1.0):
    """Every fixture through one path on one device. Returns (decision rows, case summaries)."""
    manifest = json.loads((study.fixture_dir / "manifest.json").read_text())
    rows, summary = [], []
    for config in configs:
        policy, fspec, aspec = study.load_models(config, device)
        for case, entry in manifest["cases"].items():
            path = study.fixture_dir / entry["fixtures"][config]["file"]
            if sha256(path) != entry["fixtures"][config]["sha256"]:
                raise RuntimeError(f"{path} changed after the manifest was written")
            fixture = torch.load(path, weights_only=False)
            for key in ("checkpoint", "feature_codec", "action_codec"):
                if fixture["versions"][key] != study.config_versions[config][key]:
                    raise RuntimeError(f"{key} differs from the one in {path}")
            base = {
                "path": label,
                "device": str(device),
                "config": config,
                "case": case,
            }
            try:
                case_rows, loops = check_case(
                    study, fixture, backend_class, policy, fspec, aspec, temperature
                )
            except Exception as error:
                summary.append(
                    {
                        **base,
                        "passed": False,
                        "problems": f"crashed: {type(error).__name__}: {error}",
                    }
                )
                print(
                    f"{label} {device} {config} {case}: FAIL crashed ({error})",
                    flush=True,
                )
                continue
            frame = pd.DataFrame(case_rows)
            found = problems(study, frame, loops)
            columns = [f"{f}_max_abs" for f in R.HEADS]
            summary.append(
                {
                    **base,
                    "decisions": len(frame),
                    "exact": int((frame["class"] == "exact").sum()),
                    "rounding": int((frame["class"] == "rounding").sum()),
                    "inputs_changed": int((frame["class"] == "inputs_changed").sum()),
                    "mismatch": int((frame["class"] == "mismatch").sum()),
                    "max_logit_abs": float(np.nanmax(frame[columns].to_numpy(float))),
                    "median_logit_abs": float(
                        np.nanmedian(frame[columns].max(axis=1).to_numpy(float))
                    ),
                    "max_kl": float(
                        np.nanmax(frame[[f"{f}_kl" for f in R.HEADS]].to_numpy(float))
                    ),
                    "top1_agreement": float(
                        frame[[f"{f}_top1_agree" for f in R.HEADS]].all(axis=1).mean()
                    ),
                    "greedy_order_agreement": float(frame["greedy_order_equal"].mean()),
                    "sampled_order_agreement": float(
                        frame["sampled_order_equal"].mean()
                    ),
                    "max_encoder_abs": (
                        float(frame["encoder_max_abs"].max())
                        if "encoder_max_abs" in frame
                        else None
                    ),
                    "max_own_sampled_later_abs": (
                        float(frame["own_sampled_later_max_abs"].max())
                        if "own_sampled_later_max_abs" in frame
                        else None
                    ),
                    "greedy_loop_divergence": loops["greedy"],
                    "sampled_loop_divergence": loops["sampled"],
                    "passed": not found,
                    "problems": "; ".join(found),
                }
            )
            rows += [{**base, **row} for row in case_rows]
            print(
                f"{label} {device} {config} {case}: {'pass' if not found else 'FAIL ' + '; '.join(found)}",
                flush=True,
            )
    return rows, summary


def run_parity(study):
    backend_class = R.BACKENDS[study.backend]
    study.parity_rows, study.parity_summary = [], []
    for device in study.devices:
        rows, summary = compare_path(
            study, study.backend, backend_class, device, study.configs
        )
        study.parity_rows += rows
        study.parity_summary += summary
        pd.DataFrame(study.parity_rows).to_csv(
            study.run_dir / "parity_decisions.csv.gz", index=False
        )
        pd.DataFrame(study.parity_summary).to_csv(
            study.run_dir / "parity_summary.csv", index=False
        )


def control_backend(name, base):
    """Serving paths broken on purpose, one per change the checks must catch."""

    class UnitReorder(base):
        def observe(self, row):
            encoded = self.stream.fspec.encode(row, map_name=self.stream.map_name)
            for key in (
                "unit_ids",
                "def_ids",
                "relation",
                "queue_cmd",
                "unit_values",
                "unit_observed",
                "unit_hidden",
            ):
                setattr(encoded, key, getattr(encoded, key)[::-1].copy())
            original = self.stream.fspec.encode
            self.stream.fspec.encode = lambda *args, **kwargs: encoded
            try:
                return self.stream.observe(row)
            finally:
                self.stream.fspec.encode = original

    class PaddingUnmasked(base):
        def state(self):
            state = dict(super().state())
            pad = 128 - state["unit_repr"].shape[1]
            state["unit_repr"] = Fn.pad(state["unit_repr"], (0, 0, 0, pad))
            state["own"] = Fn.pad(state["own"], (0, pad), value=False)
            state["vt"] = Fn.pad(state["vt"], (0, pad), value=True)
            return state

    class TargetMaskOwnOnly(base):
        def state(self):
            state = dict(super().state())
            state["vt"] = state["own"]
            return state

    class StaleHistory(base):
        def reset(self):
            pass

    return {
        "unit_reorder": UnitReorder,
        "padding_unmasked": PaddingUnmasked,
        "target_mask_own_only": TargetMaskOwnOnly,
        "sampling_temperature": base,
        "stale_history": StaleHistory,
    }[name]


def run_controls(study):
    """Each control must fail at least one case. A control that passes means a check lost its power."""
    rows = []
    for name in CONTROLS:
        temperature = 1.25 if name == "sampling_temperature" else 1.0
        _, summary = compare_path(
            study,
            "control_" + name,
            control_backend(name, R.StreamBackend),
            torch.device("cpu"),
            ["trained_h8"],
            temperature,
        )
        failed = [s for s in summary if not s["passed"]]
        rows.append(
            {
                "control": name,
                "cases_failed": len(failed),
                "cases": len(summary),
                "caught": bool(failed),
                "first_failure": (
                    f"{failed[0]['case']}: {failed[0]['problems']}" if failed else ""
                ),
            }
        )
    study.controls = pd.DataFrame(rows)
    study.controls.to_csv(study.run_dir / "controls.csv", index=False)
