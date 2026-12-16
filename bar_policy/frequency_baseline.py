"""B03 frequency baseline: per-type counts from the train split, scored like the B02 decoder's loss.

Fields after the type are conditioned on the recorded type. Add-one smoothing everywhere,
locations back off to the global cell counts, targets are uniform within their relation.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from bar_policy import actions as A
from bar_policy import features as F

LOC_BACKOFF = 10.0  # pseudo-counts for the global cells in each type
RATE_CLIP = 1e-3  # keeps the BCE finite
RELATIONS = (F.RELATION_OWN, F.RELATION_ALLY, F.RELATION_ENEMY)


def _bce(rate, p):
    """BCE of a Bernoulli(p) against an observed rate."""
    return -(rate * math.log(p) + (1 - rate) * math.log(1 - p))


class FrequencyBaseline:
    """Per-type frequency tables."""

    def __init__(self, spec: A.ActionSpec):
        self.spec = spec
        self.n_types = len(spec.types)
        self.n_cells = len(spec.grid)

    def fit(self, items):
        """items are (enc, targets, order) tuples from train."""
        types = Counter()
        picked, own = defaultdict(int), defaultdict(int)
        rel = defaultdict(Counter)
        cells, cells_all = defaultdict(Counter), Counter()
        facing, radius = defaultdict(Counter), defaultdict(Counter)
        bits_on, bits_n = defaultdict(lambda: np.zeros(len(A.OPTION_BITS))), Counter()
        for enc, t, _ in items:
            k = t["type"]
            types[k] += 1
            picked[k] += len(t["recipients"])
            own[k] += int((enc.relation == F.RELATION_OWN).sum())
            if t["target"] >= 0:
                rel[k][int(enc.relation[t["target"]])] += 1
            for c in t["location"]:
                cells[k][c] += 1
                cells_all[c] += 1
            if t["facing"] >= 0:
                facing[k][t["facing"]] += 1
            if t["radius"] >= 0:
                radius[k][t["radius"]] += 1
            bits_on[k] += np.array(t["options"], float)
            bits_n[k] += 1
        n = sum(types.values())
        self.type_p = np.array([(types[k] + 1) / (n + self.n_types) for k in range(self.n_types)])
        overall = sum(picked.values()) / max(sum(own.values()), 1)
        self.recip_q = np.array([np.clip(picked[k] / own[k] if own[k] else overall, RATE_CLIP, 1 - RATE_CLIP)
                                 for k in range(self.n_types)])
        self.rel_p = {k: {r: (rel[k][r] + 1) / (sum(rel[k].values()) + len(RELATIONS)) for r in RELATIONS}
                      for k in range(self.n_types)}
        n_loc = sum(cells_all.values())
        glob = np.array([(cells_all[c] + 1) / (n_loc + self.n_cells) for c in range(self.n_cells)])
        self.loc_p = {}
        for k in range(self.n_types):
            counts = np.array([cells[k][c] for c in range(self.n_cells)], float)
            self.loc_p[k] = (counts + LOC_BACKOFF * glob) / (counts.sum() + LOC_BACKOFF)
        self.facing_p = {k: np.array([(facing[k][i] + 1) / (sum(facing[k].values()) + 4) for i in range(4)])
                         for k in range(self.n_types)}
        n_rad = len(A.RADIUS_CENTERS)
        self.radius_p = {k: np.array([(radius[k][i] + 1) / (sum(radius[k].values()) + n_rad) for i in range(n_rad)])
                         for k in range(self.n_types)}
        self.option_p = {k: (bits_on[k] + 1) / (bits_n[k] + 2) for k in range(self.n_types)}
        self.majority_type = int(np.argmax(self.type_p))
        return self

    def nll(self, enc, t) -> dict:
        """Per-field NLL for one order, only the fields its type uses."""
        k = t["type"]
        app = A.applicable(self.spec.types[k])
        n_own = int((enc.relation == F.RELATION_OWN).sum())
        out = {"type": -math.log(self.type_p[k]),
               "recipients": _bce(len(t["recipients"]) / max(n_own, 1), self.recip_q[k])}
        if app["target"]:
            r = int(enc.relation[t["target"]])
            same = int((enc.relation == r).sum())
            out["target"] = -math.log(self.rel_p[k][r] / same)
        if app["location"]:
            out["location"] = float(np.mean([-math.log(self.loc_p[k][c]) for c in t["location"]]))
        if app["facing"]:
            out["facing"] = -math.log(self.facing_p[k][t["facing"]])
        if app["radius"]:
            out["radius"] = -math.log(self.radius_p[k][t["radius"]])
        out["options"] = float(sum(_bce(on, p) for on, p in zip(t["options"], self.option_p[k])))
        return out

    def predict(self, enc, forced_type=None) -> dict:
        """Most likely value of each field. Recipients = all own units if the rate is >= 0.5, else the first one."""
        k = self.majority_type if forced_type is None else int(forced_type)
        own = [i for i, r in enumerate(enc.relation) if r == F.RELATION_OWN]
        recips = own if self.recip_q[k] >= 0.5 else own[:1]
        best_rel = max(RELATIONS, key=lambda r: self.rel_p[k][r])
        tokens = [i for i, r in enumerate(enc.relation) if r == best_rel] or [0]
        cell = int(np.argmax(self.loc_p[k]))
        formation = self.spec.types[k].endswith("+formation")
        return {"type": k, "recipients": recips, "location": [cell] * (len(recips) if formation else 1),
                "target": tokens[0], "facing": int(np.argmax(self.facing_p[k])),
                "radius": int(np.argmax(self.radius_p[k])),
                "options": [int(p > 0.5) for p in self.option_p[k]]}
