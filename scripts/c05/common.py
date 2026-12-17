"""Shared constants and setup for the C05 cache-memory study."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "scripts" / "c02")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HEADS_WIRED = True
NEG_LIMIT = -1e8

C02_STUDY = SimpleNamespace(
    tolerances=json.loads((ROOT / "scripts" / "c02" / "tolerances.json").read_text())
)


def phase_of(cur_step: int, H: int) -> str:
    """Phase label for a timestep: warm-up, first eviction, or repeated eviction."""
    if cur_step < H:
        return "warm-up"
    if cur_step == H:
        return "first_eviction"
    return "repeated_eviction"
