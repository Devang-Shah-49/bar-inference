"""Recorded-game agreement: C02 ReferenceBackend vs HistoryStream."""

from __future__ import annotations

from types import SimpleNamespace

from bar_policy import history_model as HM

from c05 import common
from c05.common import C02_STUDY
from parity_checks import compare_head
import parity_reference as C02R
from parity_fixtures import build_events as c02_build_events, teacher_forced as c02_teacher_forced
from parity_study import CASES as C02_CASES, RecordedClip


def run_recorded_games(policy: HM.HistoryPolicy, fspec, aspec, window):
    """Compare C02's reference and HistoryStream paths on its six recorded cases.

    Returns per-decision rows with per-head metrics.
    """
    policy.history.window = window
    study = SimpleNamespace(seed=2026, tolerances=C02_STUDY.tolerances)
    traces = {
        name: RecordedClip(common.ROOT / "tmp" / "c01-inputs" / name)
        for name in ("trace_data01.json", "trace_pinewood.json")
    }
    rows = []
    for case, (trace_name, segments) in C02_CASES.items():
        clip = traces[trace_name]
        events, _ = c02_build_events(clip, segments, fspec, aspec)
        reference = C02R.ReferenceBackend(policy, fspec, aspec, clip.map_name)
        expected = c02_teacher_forced(study, reference, clip, events, case)
        stream = C02R.StreamBackend(policy, fspec, aspec, clip.map_name)
        actual = c02_teacher_forced(
            study,
            stream,
            clip,
            events,
            case,
            conditions=[decision["conditioning"] for decision in expected],
        )
        for ref, got in zip(expected, actual):
            heads = {
                head: compare_head(
                    C02_STUDY, ref["logits"][head], got["logits"][head], head
                )
                for head in C02R.HEADS
            }
            for head, metrics in heads.items():
                rows.append(
                    {
                        "case": case,
                        "decision": ref["decision"],
                        "head": head,
                        "max_abs": metrics.get("max_abs"),
                        "mean_abs": metrics.get("mean_abs"),
                        "kl": metrics.get("kl"),
                        "top1_agree": metrics.get("top1_agree"),
                        "mask_agree": metrics.get("mask_ok"),
                        "action_disagreement": float(
                            ref["greedy_order"] != got["greedy_order"]
                        ),
                    }
                )
    return rows
