"""Conditional-head losses and distribution comparisons."""

import math

import torch
import torch.nn.functional as F


def nll(logits, targets, own, aspec):
    from bar_policy import actions as A

    kind = targets["type"]
    y = torch.tensor([kind], device=logits["type"].device)
    values = {"type": float(F.cross_entropy(logits["type"].float(), y))}
    recipients = torch.zeros_like(logits["recipients"], dtype=torch.float32)
    recipients[0, targets["recipients"]] = 1
    loss = F.binary_cross_entropy_with_logits(
        logits["recipients"].float(), recipients, reduction="none"
    )
    values["recipients"] = float((loss * own).sum() / own.sum().clamp(min=1))
    for field in ("target", "facing", "radius"):
        if aspec.mask[kind, A.FIELDS.index(field)]:
            target = torch.tensor([targets[field]], device=y.device)
            values[field] = float(F.cross_entropy(logits[field].float(), target))
    if targets["location"]:
        count = len(targets["location"])
        target = torch.tensor(targets["location"], device=y.device)
        values["location"] = float(F.cross_entropy(logits["location"][0, :count].float(), target))
    target = torch.tensor([targets["options"]], device=y.device, dtype=torch.float32)
    values["options"] = float(
        F.binary_cross_entropy_with_logits(logits["options"].float(), target, reduction="sum")
    )
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite validation loss; candidate cannot be accepted.")
    return values


def head_difference(reference, candidate, field, own, valid):
    a, b = reference.double(), candidate.double()
    if a.shape != b.shape:
        raise ValueError("Head shapes changed.")
    allowed = (
        (own if field == "recipients" else valid)
        if field in ("recipients", "target")
        else torch.ones_like(a, dtype=torch.bool)
    )
    if allowed.shape != a.shape:
        allowed = allowed.reshape(a.shape)
    if not torch.isfinite(b[allowed]).all():
        raise ValueError("Nonfinite unmasked head logits.")
    error = (a - b).abs()[allowed]
    if not error.numel():
        return {"max_abs": 0.0, "kl": 0.0, "top1_agreement": 1.0}
    if field in ("recipients", "options"):
        a, b = a[allowed], b[allowed]
        p = a.sigmoid()
        kl = (
            p * (F.logsigmoid(a) - F.logsigmoid(b))
            + (1 - p) * (F.logsigmoid(-a) - F.logsigmoid(-b))
        ).sum()
        agreement = float(((a > 0) == (b > 0)).double().mean())
    else:
        a, b = a.masked_fill(~allowed, -torch.inf), b.masked_fill(~allowed, -torch.inf)
        pa, pb = a.log_softmax(-1), b.log_softmax(-1)
        terms = torch.where(allowed, pa.exp() * (pa - pb), torch.zeros_like(pa))
        kl = terms.sum(-1).mean()
        agreement = float((a.argmax(-1) == b.argmax(-1)).double().mean())
    return {"max_abs": float(error.max()), "kl": max(0.0, float(kl)), "top1_agreement": agreement}
