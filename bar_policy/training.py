"""B03 helpers: per-order losses, slices, checkpoints. Model = B01 encoder + B02 decoder, H=1."""

from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as Fn

from bar_policy import action_decoder as D
from bar_policy import actions as A
from bar_policy import features as F
from bar_policy.state_encoder import StateEncoder, collate

CHECKPOINT_FORMAT = "b03-h1-checkpoint-v1"
FRAMES_PER_MINUTE = 1800  # 30 sim frames per second


def per_order_nll(dec: D.ActionDecoder, enc_out, own, valid_target, y) -> dict[str, torch.Tensor]:
    """ActionDecoder.loss but one value per order, NaN where the field doesn't apply. Set recipients only."""
    assert dec.recipients == "set", "per-order losses are written for set recipients"
    lg = dec.teacher_forced(enc_out, own, valid_target, y)
    app = dec.mask[y["type"]]
    nan = torch.full_like(y["type"], float("nan"), dtype=torch.float32)
    out = {"type": Fn.cross_entropy(lg["type"], y["type"], reduction="none")}
    bce = Fn.binary_cross_entropy_with_logits(lg["recipients"], y["recipient_set"].float(), reduction="none")
    out["recipients"] = (bce * own).sum(1) / own.sum(1).clamp(min=1)
    for f in D.ARG_FIELDS:
        ce = Fn.cross_entropy(lg[f], y[f].clamp(min=0), reduction="none")
        out[f] = torch.where(app[:, A.FIELDS.index(f)], ce, nan)
    ce = Fn.cross_entropy(lg["location"].transpose(1, 2), y["location_seq"], ignore_index=-1, reduction="none")
    n_loc = (y["location_seq"] >= 0).sum(1)
    loc = ce.sum(1) / n_loc.clamp(min=1)
    out["location"] = torch.where(app[:, A.FIELDS.index("location")] & (n_loc > 0), loc, nan)
    out["options"] = Fn.binary_cross_entropy_with_logits(lg["options"], y["options"], reduction="none").sum(1)
    return out


def order_total(nll: dict) -> float:
    """Sum of the fields that apply to one order (skips NaN)."""
    return float(sum(v for v in nll.values() if v == v))


def slice_labels(enc: F.EncodedObservation, order: dict, family: str) -> dict[str, str]:
    """Slice buckets for one order. DATA-01 only exports enemies in LOS, so visibility = enemies in view."""
    minute = order["action"]["frame"] / FRAMES_PER_MINUTE
    phase = "early (<4 min)" if minute < 4 else "mid (4-8 min)" if minute < 8 else "late (8+ min)"
    n = enc.n_units_total
    units = "<=64" if n <= 64 else "65-96" if n <= 96 else ">96"
    enemies = int((enc.relation == F.RELATION_ENEMY).sum())
    vis = "no enemy visible" if enemies == 0 else "1-10 enemies visible" if enemies <= 10 else ">10 enemies visible"
    return {"phase": phase, "units": units, "visibility": vis, "family": family}


def file_sha256(path) -> str:
    """sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model(fspec: F.FeatureSpec, aspec: A.ActionSpec, encoder_kwargs: dict, decoder_kwargs: dict):
    """Fresh encoder + decoder sized to the specs."""
    enc = StateEncoder.from_spec(fspec, **encoder_kwargs)
    dec = D.ActionDecoder(aspec, encoder_kwargs["d_model"], **decoder_kwargs)
    return enc, dec


def save_checkpoint(path, enc, dec, fspec, aspec, encoder_kwargs, decoder_kwargs, data_version, config, extra=None):
    """Weights, constructor args, both specs as JSON, data version and config."""
    torch.save({
        "format": CHECKPOINT_FORMAT,
        "encoder_state": enc.state_dict(),
        "decoder_state": dec.state_dict(),
        "encoder_kwargs": encoder_kwargs,
        "decoder_kwargs": decoder_kwargs,
        "feature_spec": fspec.to_json(),
        "action_spec": aspec.to_json(),
        "data_version": data_version,
        "config": config,
        "extra": extra or {},
    }, path)


def load_checkpoint(path, device="cpu"):
    """Returns (encoder, decoder, feature_spec, action_spec, meta), both models in eval mode."""
    ck = torch.load(path, map_location=device, weights_only=False)
    assert ck.get("format") == CHECKPOINT_FORMAT, f"not a B03 checkpoint: {ck.get('format')}"
    fspec = F.FeatureSpec.from_json(ck["feature_spec"])
    aspec = A.ActionSpec.from_json(ck["action_spec"])
    enc, dec = build_model(fspec, aspec, ck["encoder_kwargs"], ck["decoder_kwargs"])
    enc.load_state_dict(ck["encoder_state"])
    dec.load_state_dict(ck["decoder_state"])
    meta = {k: ck[k] for k in ("encoder_kwargs", "decoder_kwargs", "data_version", "config", "extra")}
    return enc.to(device).eval(), dec.to(device).eval(), fspec, aspec, meta


@torch.no_grad()
def predict_orders(enc, dec, fspec, aspec, rows, map_name=None, sample=False):
    """Rows -> one decoded order each (for Team C). None for a row with no own units."""
    device = next(enc.parameters()).device
    encs = [fspec.encode(r, map_name=map_name) for r in rows]
    live = [i for i, e in enumerate(encs) if (e.relation == F.RELATION_OWN).any()]
    out_orders = [None] * len(rows)
    if not live:
        return out_orders
    b = {k: v.to(device) for k, v in collate([encs[i] for i in live]).items()}
    out = enc(b)
    own, vt = D.candidate_masks(b)
    for i, p in zip(live, dec.decode(out, own, vt, sample=sample)):
        out_orders[i] = aspec.decode(encs[i], p)
    return out_orders
