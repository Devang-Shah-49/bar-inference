"""Per-head metrics: decode B02 decoder logits and compare two paths."""

from __future__ import annotations

import torch

from bar_policy import history as Hs
from bar_policy import history_model as HM

from c05.common import C02_STUDY, HEADS_WIRED, NEG_LIMIT
from parity_checks import compare_head

PAIRS = [("stream", "full"), ("recomp", "full"), ("stream", "recomp")]


def decode_heads(policy: HM.HistoryPolicy, h, ctx=None):
    """Map history outputs [N, d] to the B02 ActionDecoder's per-head logits."""
    if ctx is None:
        raise ValueError("decoder context is required for per-head logits")
    dec_in = {"state_token": h, "unit_repr": ctx["unit_repr"]}
    return policy.decoder.teacher_forced(
        dec_in, ctx["own"], ctx["valid_target"], ctx["y"]
    )


def head_metrics(ref, got):
    """ref, got: [N, C] logits. Returns max_abs, mean_abs, kl (ref||got), tv, disagree."""
    ref, got = ref.detach().double(), got.detach().double()
    compared = compare_head(C02_STUDY, ref, got, "hidden")
    lp, lq = torch.log_softmax(ref, -1), torch.log_softmax(got, -1)
    p = lp.exp()
    tv = float(0.5 * (p - lq.exp()).abs().sum(-1).max())
    disagree = float(not compared["top1_agree"])
    return compared["max_abs"], compared["mean_abs"], compared["kl"], tv, disagree


def summarize(rows):
    """Aggregate per-row results into per-(phase, pair, head) worst-case summary."""
    out = {}
    for r in rows:
        k = (r["phase"], r["pair"], r["head"])
        s = out.setdefault(
            k,
            {"max_abs": 0.0, "kl_max": 0.0, "tv_max": 0.0,
             "disagree_sum": 0.0, "n": 0},
        )
        s["max_abs"] = max(s["max_abs"], r["max_abs"])
        s["kl_max"] = max(s["kl_max"], r["kl_max"])
        s["tv_max"] = max(s["tv_max"], r["tv_max"])
        s["disagree_sum"] += r["action_disagreement"]
        s["n"] += 1
    for s in out.values():
        s["action_disagreement"] = s.pop("disagree_sum") / s["n"]
    return out
