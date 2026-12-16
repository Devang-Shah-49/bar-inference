"""B02 action targets: one order packet <-> typed fields. The type token fixes which fields apply."""

from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np

from bar_policy import features as F

FEATURE_BASE = 32000  # engine MAX_UNITS: a unit-target param at or above this is a map feature
# option bits the player controls. 8 (internal) is engine-generated
OPTION_BITS = (("meta", 4), ("right", 16), ("shift", 32), ("ctrl", 64), ("alt", 128))
OPTION_MASK = sum(b for _, b in OPTION_BITS)
AREA_COMMANDS = frozenset({20, 21, 40, 75, 80, 90, 125, 130})  # 4 params = x, y, z, radius
QUEUE_EDIT_COMMANDS = frozenset({1, 2})  # INSERT, REMOVE name queue tags, not covered yet
POSITION_COMMANDS = frozenset({10, 15, 16, 20, 21, 25, 40, 75, 80, 81, 90, 105, 125, 130})
FIELDS = ("recipients", "target", "location", "facing", "radius", "options")


def arg_form(action: dict):
    """(form, value) for one order. form is none/value/unit/pos/area/build/factory/feature, or None if unsupported."""
    cmd, params = action["command_id"], action.get("params") or []
    n = len(params)
    if cmd < 0:
        if n == 0:
            return "factory", None  # factory queue, quantity comes from the shift/ctrl options
        return ("build", None) if n == 4 and int(params[3]) in range(4) else (None, None)
    if cmd in QUEUE_EDIT_COMMANDS:
        return None, None
    if n == 0:
        return "none", None
    if n == 1 and cmd in F.UNIT_TARGET_COMMANDS:
        return ("feature" if params[0] >= FEATURE_BASE else "unit"), None
    if n == 1:
        v = params[0]
        return ("value", int(v)) if v == int(v) and abs(v) < 1000 else (None, None)
    if n == 3 and cmd in POSITION_COMMANDS:
        return "pos", None
    if n == 4 and cmd in AREA_COMMANDS:
        return "area", None
    return None, None


def type_key(action: dict):
    """Type token string, e.g. MOVE@pos, BUILD_UNITDEF_405@build, FIRE_STATE=2. None if unsupported."""
    form, value = arg_form(action)
    if form is None or form == "feature":
        return None  # map features are not in the observation (B01), so nothing can point at them
    name = action["command_name"]
    if form == "none":
        return name
    if form == "value":
        return f"{name}={value}"
    return f"{name}@{form}" + ("+formation" if is_formation(action) else "")


def is_formation(action: dict):
    return action.get("pairwise") and len(action["unit_ids"]) > 1


def applicable(key: str) -> dict:
    """Which fields a type uses. Recipients and options always apply."""
    form = key.split("@", 1)[1].split("+")[0] if "@" in key else "value"
    return {
        "recipients": True,
        "target": form == "unit",
        "location": form in ("pos", "area", "build"),
        "facing": form == "build",
        "radius": form == "area",
        "options": True,
    }


def group_orders(pairs):
    """Merge the rows of a pairwise packet into one order, keeping the recorded unit order."""
    current = None
    for pair in pairs:
        a = pair["action"]
        if current and a.get("pairwise") and current["action"].get("pairwise") \
                and a["packet_index"] == current["action"]["packet_index"]:
            current["rows"].append(a)
            current["action"]["unit_ids"] = current["action"]["unit_ids"] + a["unit_ids"]
            current["action"]["params_per_unit"].append(a["params"])
            continue
        if current:
            yield current
        current = {"state": pair["state"], "view_team": pair.get("view_team"), "state_frame": pair.get("state_frame"),
                   "action": dict(a, params_per_unit=[a["params"]]), "rows": [a]}
    if current:
        yield current


class LocationGrid:
    """Square cells over the map's x/z plane. Index = row * nx + col, decoded to the cell center."""

    def __init__(self, extent_x: float, extent_z: float, cell: float):
        self.extent_x, self.extent_z, self.cell = extent_x, extent_z, cell
        self.nx, self.nz = math.ceil(extent_x / cell), math.ceil(extent_z / cell)

    def __len__(self):
        return self.nx * self.nz

    def index(self, x: float, z: float) -> int:
        col = min(max(int(x // self.cell), 0), self.nx - 1)
        row = min(max(int(z // self.cell), 0), self.nz - 1)
        return row * self.nx + col

    def center(self, idx: int):
        row, col = divmod(int(idx), self.nx)
        return (col + 0.5) * self.cell, (row + 0.5) * self.cell


# area radius classes in elmos, log spaced. decoded to the class center
RADIUS_EDGES = (0, 64, 128, 256, 512, 1024, 2048, math.inf)
RADIUS_CENTERS = (32, 96, 192, 384, 768, 1536, 2048)


def radius_bin(r: float) -> int:
    return next(i for i in range(len(RADIUS_CENTERS)) if r < RADIUS_EDGES[i + 1])


class ActionSpec:
    """Type vocab and location grid. Fit on the training split, then reuse."""

    def __init__(self, types, extent_x, extent_z, cell):
        self.types = list(types)
        self.type_index = {k: i for i, k in enumerate(self.types)}
        self.grid = LocationGrid(extent_x, extent_z, cell)
        # [n_types, n_fields] applicability mask
        self.mask = np.array([[applicable(k)[f] for f in FIELDS] for k in self.types], bool)
        # one record per type: what decode() needs to rebuild the order
        self.decode_info = {}

    @classmethod
    def fit(cls, pairs, cell=128.0):
        """Types seen in training. Extent is the largest coordinate seen, rounded up to 512."""
        counts, info, ext = Counter(), {}, [512.0, 512.0]
        for pair in pairs:
            a = pair["action"]
            key = type_key(a)
            if key is None:
                continue
            counts[key] += 1
            form, value = arg_form(a)
            info[key] = (a["command_id"], a["command_name"], form, value)
            if form in ("pos", "area", "build"):
                ext[0] = max(ext[0], a["params"][0])
                ext[1] = max(ext[1], a["params"][2])
            for u in pair["state"].get("units") or []:
                p = u.get("position")
                if isinstance(p, list) and len(p) == 3:
                    ext[0], ext[1] = max(ext[0], p[0]), max(ext[1], p[2])
        types = sorted(counts)
        spec = cls(types, *(math.ceil(e / 512) * 512 for e in ext), cell)
        spec.decode_info = {k: info[k] for k in types}
        return spec

    def to_json(self):
        g = self.grid
        return json.dumps({"version": 1, "types": self.types, "extent": [g.extent_x, g.extent_z], "cell": g.cell,
                           "decode_info": self.decode_info}, indent=1)

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        spec = cls(d["types"], *d["extent"], d["cell"])
        spec.decode_info = {k: tuple(v) for k, v in d["decode_info"].items()}
        return spec

    def encode(self, enc: F.EncodedObservation, action: dict):
        """(targets, None) or (None, reason). Missing recipients are dropped, a missing target is fatal."""
        key = type_key(action)
        if key is None:
            return None, "unsupported_form" if arg_form(action)[0] != "feature" else "feature_target"
        if key not in self.type_index:
            return None, "type_not_in_vocab"
        token = {int(u): i for i, u in enumerate(enc.unit_ids)}
        own = enc.relation == F.RELATION_OWN
        recips = [token.get(int(u)) for u in action["unit_ids"]]
        kept = [t for t in recips if t is not None and own[t]]
        if not kept:
            return None, "no_recipient_in_observation"
        t = {"type": self.type_index[key], "recipients": kept, "recipients_dropped": len(recips) - len(kept),
             "target": -1, "location": [], "facing": -1, "radius": -1,
             "options": [int(bool(action["options"] & b)) for _, b in OPTION_BITS]}
        p = action["params"]
        app = applicable(key)
        if app["target"]:
            if int(p[0]) not in token:
                return None, "target_not_in_observation"
            t["target"] = token[int(p[0])]
        if app["location"] and is_formation(action):
            # one cell per kept recipient, same order as t["recipients"]
            per = [q for u, q in zip(action["unit_ids"], action["params_per_unit"]) if token.get(int(u)) in kept]
            t["location"] = [self.grid.index(q[0], q[2]) for q in per]
        elif app["location"]:
            t["location"] = [self.grid.index(p[0], p[2])]
        if app["facing"]:
            t["facing"] = int(p[3])
        if app["radius"]:
            t["radius"] = radius_bin(p[3])
        return t, None

    def decode(self, enc: F.EncodedObservation, t: dict) -> dict:
        """Fields back to an order. y is left to the executor."""
        key = self.types[t["type"]]
        cmd, name, form, value = self.decode_info[key]
        per_unit = []
        for cell in t["location"] or [None]:
            params = []
            if form == "value":
                params = [float(value)]
            elif form == "unit":
                params = [float(enc.unit_ids[t["target"]])]
            elif form in ("pos", "area", "build"):
                x, z = self.grid.center(cell)
                params = [x, None, z]
                if form == "build":
                    params.append(float(t["facing"]))
                if form == "area":
                    params.append(float(RADIUS_CENTERS[t["radius"]]))
            per_unit.append(params)
        options = sum(b for (_, b), on in zip(OPTION_BITS, t["options"]) if on)
        order = {"command_id": cmd, "command_name": name, "unit_ids": [int(enc.unit_ids[i]) for i in t["recipients"]],
                 "params": per_unit[0], "options": options, "pairwise": key.endswith("+formation")}
        if order["pairwise"]:
            order["params_per_unit"] = per_unit
        return order


def check_executable(order: dict, state: dict, grid: LocationGrid):
    """Drop gone, foreign or dead recipients, reject if none left or the target is gone, clamp positions.

    Returns (order or None, log of every change).
    """
    units = {int(u["id"]): u for u in state.get("units") or []}
    team = state.get("teamID")
    per_unit = order.get("params_per_unit") or [order["params"]] * len(order["unit_ids"])
    log, kept = [], []
    for uid, p in zip(order["unit_ids"], per_unit):
        u = units.get(uid)
        if u is None:
            log.append(("drop_recipient", uid, "gone"))
        elif u.get("teamID") != team:
            log.append(("drop_recipient", uid, "not_own"))
        elif (u.get("health") or 0) <= 0:
            log.append(("drop_recipient", uid, "dead"))
        else:
            kept.append((uid, list(p)))
    if not kept:
        return None, log + [("reject", "no_recipients")]
    if len(order["params"]) == 1 and order["command_id"] in F.UNIT_TARGET_COMMANDS:
        u = units.get(int(order["params"][0]))
        if u is None or (u.get("health") or 0) <= 0:
            return None, log + [("reject", "target_gone")]
    for _, p in kept:
        if len(p) >= 3:
            x, z = min(max(p[0], 0.0), grid.extent_x), min(max(p[2], 0.0), grid.extent_z)
            if (x, z) != (p[0], p[2]):
                log.append(("clamp_location", (p[0], p[2]), (x, z)))
            p[0], p[2] = x, z
    out = dict(order, unit_ids=[u for u, _ in kept], params=kept[0][1])
    if order.get("pairwise"):
        out["params_per_unit"] = [p for _, p in kept]
    return out, log
