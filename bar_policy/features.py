"""Featurizer for B01: turns one DATA-01 player observation into fixed-shape numpy arrays.

Works on a `state` row from bar_state_frames.jsonl or on a joined pair (same `state` field).
For every continuous feature we keep the value plus two flags, observed and hidden, so the
model can tell a missing value apart from a real zero. hidden is always False for the
DATA-01 spectator export; it's there for when we switch to DATA-03 player observations.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections import Counter
from typing import Iterable, Sequence

import numpy as np

QUEUE_CAP = 16  # exporter only returns the first 16 queue entries
SHIFT_BIT = 32  # bit in options.coded that means the order was shift-queued

# reserved vocab slots
PAD, UNK, NONE = 0, 1, 2

RELATION_PAD, RELATION_OWN, RELATION_ALLY, RELATION_ENEMY = 0, 1, 2, 3
N_RELATIONS = 4

# commands where the single param is a unit id (attack, guard, repair, load, reclaim,
# manual fire, resurrect, capture). other 1-param commands like FIRE_STATE or most
# CUSTOM_* ones carry a setting value, not a unit.
UNIT_TARGET_COMMANDS = frozenset({20, 25, 40, 75, 76, 90, 105, 125, 130})

# (feature name, transform)
#   std     -> standardize with train-split mean/std
#   log_std -> log1p first, then standardize (for big skewed values)
#   raw     -> already in a sensible range, leave it
UNIT_FEATURES: tuple[tuple[str, str], ...] = (
    ("pos_x", "std"),
    ("pos_y", "std"),
    ("pos_z", "std"),
    ("health_frac", "raw"),
    ("max_health", "log_std"),
    ("build_progress", "raw"),
    ("paralyze", "log_std"),
    ("capture", "raw"),
    ("los", "raw"),
    ("radar", "raw"),
    ("typed", "raw"),
    ("health_nonpositive", "raw"),
    ("under_construction", "raw"),
    ("queue_len", "raw"),
    ("queue_maybe_truncated", "raw"),
    ("queue_head_shift", "raw"),
    ("queue_head_x", "std"),
    ("queue_head_z", "std"),
)
UNIT_FEATURE_INDEX = {name: i for i, (name, _) in enumerate(UNIT_FEATURES)}

_RESOURCE_FIELDS = ("current", "storage", "income", "expense", "pull", "sent", "received", "excess")
RESOURCE_FEATURES: tuple[tuple[str, str], ...] = tuple(
    [(f"{res}_{field}", "log_std") for res in ("metal", "energy") for field in _RESOURCE_FIELDS]
    + [(f"{res}_share", "raw") for res in ("metal", "energy")]
    + [(f"{res}_fill", "raw") for res in ("metal", "energy")]
    + [("game_minutes", "std")]
)
RESOURCE_FEATURE_INDEX = {name: i for i, (name, _) in enumerate(RESOURCE_FEATURES)}


def _num(value):
    """Return a finite float, or None if the value is missing / null / NaN."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _flag(value):
    """Booleans -> 1.0 / 0.0, anything else counts as missing."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    return None


def normalize_queue(queue):
    """The Lua JSON writer outputs an empty queue as {} instead of [], so fix that."""
    return queue if isinstance(queue, list) else []


def map_name_from_startscript(text: str):
    """Map name from a replay startscript (the `mapname=...;` line), or None."""
    m = re.search(r"mapname\s*=\s*([^;\n]+);", text, re.I)
    return m.group(1).strip() if m else None


def unit_target(action: dict):
    """Unit id that an order targets, or None if it's a positional or setting order."""
    params = action.get("params") or []
    cmd = action.get("command_id")
    if cmd in UNIT_TARGET_COMMANDS and len(params) == 1 and _num(params[0]) is not None:
        return int(params[0])
    return None


def _key(value):
    # numeric ids come out of the JSON as floats (303.0), map names are strings
    return value if isinstance(value, str) else int(value)


class Vocab:
    """Maps raw categorical values (unit defIDs, command ids, map names) to embedding indices."""

    def __init__(self, values: Iterable = ()):
        # real values start at 3 since 0/1/2 are PAD/UNK/NONE
        self.index = {v: i + 3 for i, v in enumerate(sorted({_key(v) for v in values}))}

    def __len__(self):
        return len(self.index) + 3

    def encode(self, value) -> int:
        # None -> NONE (e.g. empty queue, no map given), unseen value -> UNK
        if value is None:
            return NONE
        return self.index.get(_key(value), UNK)

    def to_json(self):
        return sorted(self.index)


@dataclasses.dataclass
class EncodedObservation:
    """Everything the encoder needs for one observation. K = units kept after the cap."""

    unit_ids: np.ndarray  # [K] engine unit ids, row k is token k
    def_ids: np.ndarray  # [K] unit type vocab index
    relation: np.ndarray  # [K] own / ally / enemy
    queue_cmd: np.ndarray  # [K] vocab index of first queued command (NONE if empty or not ours)
    unit_values: np.ndarray  # [K, F_unit] float32, 0 where not observed
    unit_observed: np.ndarray  # [K, F_unit] bool
    unit_hidden: np.ndarray  # [K, F_unit] bool, only used with DATA-03
    resource_values: np.ndarray  # [F_res]
    resource_observed: np.ndarray  # [F_res]
    n_units_total: int  # units before the cap
    n_own_total: int
    n_omitted_own: int
    n_omitted_other: int
    frame: int | None
    view_team: int | None
    map_id: int = NONE  # map vocab index; NONE if no map name was passed in


def _relation(unit_team, view_team, ally_teams):
    """Is this unit ours, an ally's, or an enemy's (from the viewing team's side)."""
    if unit_team is not None and unit_team == view_team:
        return RELATION_OWN
    if unit_team is not None and unit_team in ally_teams:
        return RELATION_ALLY
    return RELATION_ENEMY


def _unit_raw(unit: dict, is_own: bool):
    """Pull the raw (not yet normalized) features for one unit.

    Returns a list lined up with UNIT_FEATURES (None = not observed) and the id of
    the unit's first queued command.
    """
    vals = [None] * len(UNIT_FEATURES)

    def put(name, value):
        vals[UNIT_FEATURE_INDEX[name]] = value

    pos = unit.get("position")
    if isinstance(pos, (list, tuple)) and len(pos) == 3:
        put("pos_x", _num(pos[0]))
        put("pos_y", _num(pos[1]))
        put("pos_z", _num(pos[2]))
    health, max_health = _num(unit.get("health")), _num(unit.get("maxHealth"))
    if health is not None and max_health is not None and max_health > 0:
        put("health_frac", health / max_health)
    if health is not None:
        # dead units can hang around in the export for a bit with negative health
        put("health_nonpositive", 1.0 if health <= 0 else 0.0)
    put("max_health", max_health)
    build = _num(unit.get("buildProgress"))
    put("build_progress", build)
    if build is not None:
        put("under_construction", 1.0 if build < 1.0 else 0.0)
    put("paralyze", _num(unit.get("paralyze")))
    put("capture", _num(unit.get("capture")))
    los = unit.get("los") if isinstance(unit.get("los"), dict) else {}
    put("los", _flag(los.get("los")))
    put("radar", _flag(los.get("radar")))
    put("typed", _flag(los.get("typed")))

    # queues are only exported for our own units
    head_cmd = None
    if is_own:
        queue = normalize_queue(unit.get("queue"))
        put("queue_len", min(len(queue), QUEUE_CAP) / QUEUE_CAP)
        put("queue_maybe_truncated", 1.0 if len(queue) >= QUEUE_CAP else 0.0)
        if queue and isinstance(queue[0], dict):
            head = queue[0]
            head_cmd = _num(head.get("id"))
            opts = head.get("options") if isinstance(head.get("options"), dict) else {}
            coded = _num(opts.get("coded"))
            if coded is not None:
                put("queue_head_shift", 1.0 if int(coded) & SHIFT_BIT else 0.0)
            params = head.get("params") if isinstance(head.get("params"), list) else []
            if len(params) >= 3:  # positional orders start with x, y, z
                put("queue_head_x", _num(params[0]))
                put("queue_head_z", _num(params[2]))
    return vals, head_cmd


def _resource_raw(state: dict, frame):
    """Raw economy features (metal/energy) plus game time in minutes."""
    vals = [None] * len(RESOURCE_FEATURES)
    resources = state.get("resources") if isinstance(state.get("resources"), dict) else {}
    for res in ("metal", "energy"):
        block = resources.get(res) if isinstance(resources.get(res), dict) else {}
        for field in _RESOURCE_FIELDS:
            vals[RESOURCE_FEATURE_INDEX[f"{res}_{field}"]] = _num(block.get(field))
        vals[RESOURCE_FEATURE_INDEX[f"{res}_share"]] = _num(block.get("share"))
        cur, cap = _num(block.get("current")), _num(block.get("storage"))
        if cur is not None and cap is not None and cap > 0:
            vals[RESOURCE_FEATURE_INDEX[f"{res}_fill"]] = cur / cap
    if frame is not None:
        vals[RESOURCE_FEATURE_INDEX["game_minutes"]] = frame / 30.0 / 60.0  # 30 frames/sec
    return vals


def _unpack(row: dict):
    """Get (state, viewing team, frame) from a state row, a joined pair, or a bare state."""
    if isinstance(row.get("state"), dict):
        state = row["state"]
        view = _num(row.get("viewTeam", row.get("view_team", state.get("teamID"))))
        frame = _num(row.get("frame", row.get("state_frame")))
        return state, view, frame
    return row, _num(row.get("teamID")), None


def order_units(units: Sequence[dict], view_team, ally_teams=frozenset()):
    """Split units into own / ally / enemy lists in the order the cap should keep them.

    Own units go first since order recipients always come from them (sorted by id).
    Enemies are sorted by distance to the middle of our units, so the cap drops the
    farthest ones first. Pooling doesn't care about order; this only matters for the cap.
    """
    own, ally, enemy = [], [], []
    for u in units:
        if not isinstance(u, dict) or _num(u.get("id")) is None:
            continue
        rel = _relation(_num(u.get("teamID")), view_team, ally_teams)
        (own if rel == RELATION_OWN else ally if rel == RELATION_ALLY else enemy).append(u)

    def by_id(u):
        return _num(u["id"])

    own.sort(key=by_id)
    ally.sort(key=by_id)
    pts = [u["position"] for u in own if isinstance(u.get("position"), list) and len(u["position"]) == 3]
    if pts:
        # centroid of our units on the ground plane (x, z)
        cx = sum(p[0] for p in pts) / len(pts)
        cz = sum(p[2] for p in pts) / len(pts)

        def by_distance(u):
            p = u.get("position")
            if isinstance(p, list) and len(p) == 3:
                return (math.hypot(p[0] - cx, p[2] - cz), by_id(u))
            return (math.inf, by_id(u))

        enemy.sort(key=by_distance)
    else:
        enemy.sort(key=by_id)
    return own, ally, enemy


def _transformed(v, transform):
    """Apply log1p for log_std features (negatives clipped to 0 first)."""
    return math.log1p(max(v, 0.0)) if transform == "log_std" else v


def _moments(values, transform):
    """Mean and std of a feature after its transform. std falls back to 1 if it's ~0."""
    if not values:
        return (0.0, 1.0)
    x = np.asarray([_transformed(v, transform) for v in values], np.float64)
    std = float(x.std())
    return (float(x.mean()), std if std > 1e-6 else 1.0)


def _apply(v, transform, stats):
    """Normalize one value using the fitted (mean, std)."""
    if transform == "raw":
        return v
    mean, std = stats if stats else (0.0, 1.0)
    return (_transformed(v, transform) - mean) / std


class FeatureSpec:
    """Vocabs + normalization stats + unit cap. Fit this on the training split only."""

    def __init__(self, def_vocab: Vocab, queue_vocab: Vocab, unit_stats, resource_stats, unit_cap: int,
                 map_vocab: Vocab | None = None):
        self.def_vocab = def_vocab
        self.queue_vocab = queue_vocab
        self.map_vocab = map_vocab if map_vocab is not None else Vocab()
        self.unit_stats = unit_stats  # feature -> (mean, std), after the transform
        self.resource_stats = resource_stats
        self.unit_cap = unit_cap

    @classmethod
    def fit(cls, rows: Iterable[dict], unit_cap: int = 128, map_names: Iterable[str] = ()):
        """Build vocabs and stats from training rows. Only observed values count toward the stats.

        State rows don't say which map they're on, so pass the training maps in separately.
        """
        defs, cmds = set(), set()
        unit_acc = {n: [] for n, t in UNIT_FEATURES if t != "raw"}
        res_acc = {n: [] for n, t in RESOURCE_FEATURES if t != "raw"}
        for row in rows:
            state, view_team, frame = _unpack(row)
            for u in state.get("units") or []:
                if not isinstance(u, dict):
                    continue
                d = _num(u.get("defID"))
                if d is not None:
                    defs.add(int(d))
                vals, head = _unit_raw(u, _num(u.get("teamID")) == view_team)
                if head is not None:
                    cmds.add(int(head))
                for name, acc in unit_acc.items():
                    v = vals[UNIT_FEATURE_INDEX[name]]
                    if v is not None:
                        acc.append(v)
            rvals = _resource_raw(state, frame)
            for name, acc in res_acc.items():
                v = rvals[RESOURCE_FEATURE_INDEX[name]]
                if v is not None:
                    acc.append(v)
        transforms = dict(UNIT_FEATURES) | dict(RESOURCE_FEATURES)
        return cls(
            Vocab(defs),
            Vocab(cmds),
            {n: _moments(v, transforms[n]) for n, v in unit_acc.items()},
            {n: _moments(v, transforms[n]) for n, v in res_acc.items()},
            unit_cap,
            Vocab(map_names),
        )

    def to_json(self) -> str:
        """Save the spec so later runs (and eval) reuse exactly the same vocab/stats."""
        return json.dumps(
            {
                "version": 2,
                "unit_cap": self.unit_cap,
                "unit_features": UNIT_FEATURES,
                "resource_features": RESOURCE_FEATURES,
                "def_vocab": self.def_vocab.to_json(),
                "queue_vocab": self.queue_vocab.to_json(),
                "map_vocab": self.map_vocab.to_json(),
                "unit_stats": self.unit_stats,
                "resource_stats": self.resource_stats,
            },
            indent=1,
        )

    @classmethod
    def from_json(cls, text: str):
        """Load a saved spec. Fails loudly if the feature list changed since it was saved.

        Version 1 specs had no map vocab; they load with an empty one.
        """
        d = json.loads(text)
        assert [tuple(x) for x in d["unit_features"]] == list(UNIT_FEATURES), "unit feature list changed"
        assert [tuple(x) for x in d["resource_features"]] == list(RESOURCE_FEATURES), "resource feature list changed"
        return cls(
            Vocab(d["def_vocab"]),
            Vocab(d["queue_vocab"]),
            {k: tuple(v) for k, v in d["unit_stats"].items()},
            {k: tuple(v) for k, v in d["resource_stats"].items()},
            d["unit_cap"],
            Vocab(d.get("map_vocab", [])),
        )

    def encode(self, row: dict, ally_teams=frozenset(), unit_cap: int | None = None,
               map_name: str | None = None) -> EncodedObservation:
        """Turn one observation into an EncodedObservation (applies ordering, cap, normalization)."""
        cap = self.unit_cap if unit_cap is None else unit_cap
        state, view_team, frame = _unpack(row)
        own, ally, enemy = order_units(state.get("units") or [], view_team, ally_teams)
        # keep own units first, then fill whatever room is left with allies/enemies
        kept_own = own[:cap]
        kept_other = (ally + enemy)[: cap - len(kept_own)]
        kept = kept_own + kept_other
        k, f = len(kept), len(UNIT_FEATURES)
        enc = EncodedObservation(
            unit_ids=np.zeros(k, np.int64),
            def_ids=np.zeros(k, np.int64),
            relation=np.zeros(k, np.int64),
            queue_cmd=np.full(k, NONE, np.int64),
            unit_values=np.zeros((k, f), np.float32),
            unit_observed=np.zeros((k, f), bool),
            unit_hidden=np.zeros((k, f), bool),
            resource_values=np.zeros(len(RESOURCE_FEATURES), np.float32),
            resource_observed=np.zeros(len(RESOURCE_FEATURES), bool),
            n_units_total=len(own) + len(ally) + len(enemy),
            n_own_total=len(own),
            n_omitted_own=len(own) - len(kept_own),
            n_omitted_other=len(ally) + len(enemy) - len(kept_other),
            frame=None if frame is None else int(frame),
            view_team=None if view_team is None else int(view_team),
            map_id=self.map_vocab.encode(map_name),
        )
        for i, u in enumerate(kept):
            rel = _relation(_num(u.get("teamID")), view_team, ally_teams)
            vals, head = _unit_raw(u, rel == RELATION_OWN)
            enc.unit_ids[i] = int(_num(u["id"]))
            enc.def_ids[i] = self.def_vocab.encode(_num(u.get("defID")))
            enc.relation[i] = rel
            if head is not None:
                enc.queue_cmd[i] = self.queue_vocab.encode(head)
            for j, ((name, transform), v) in enumerate(zip(UNIT_FEATURES, vals)):
                if v is not None:
                    enc.unit_values[i, j] = _apply(v, transform, self.unit_stats.get(name))
                    enc.unit_observed[i, j] = True
        for j, ((name, transform), v) in enumerate(zip(RESOURCE_FEATURES, _resource_raw(state, frame))):
            if v is not None:
                enc.resource_values[j] = _apply(v, transform, self.resource_stats.get(name))
                enc.resource_observed[j] = True
        return enc


def retained_targets(enc: EncodedObservation, action: dict):
    """How much of a recorded order is still pointable after encoding (i.e. after the cap).

    Also counts kept enemies and kept units with health > 0, which are the candidates a
    target pointer could choose from.
    """
    kept = set(enc.unit_ids.tolist())
    recips = [int(x) for x in action.get("unit_ids") or []]
    target = unit_target(action)
    alive = enc.unit_observed[:, UNIT_FEATURE_INDEX["health_nonpositive"]] & (
        enc.unit_values[:, UNIT_FEATURE_INDEX["health_nonpositive"]] == 0
    )
    return {
        "recipients": len(recips),
        "recipients_retained": sum(r in kept for r in recips),
        "unit_target": target,
        "unit_target_retained": None if target is None else target in kept,
        "units_kept": len(kept),
        "enemies_kept": int((enc.relation == RELATION_ENEMY).sum()),
        "alive_units_kept": int(alive.sum()),
    }


def omission_stats(pairs: Iterable[dict], caps: Sequence[int], ally_teams=frozenset()):
    """Check what different unit caps would throw away, using the joined state/command pairs.

    For each cap: how many units get dropped, and how often a dropped unit was actually
    the recipient or target of the order that was issued. Used to pick the cap.
    """
    caps = sorted(caps)
    totals = Counter()
    per_cap = {c: Counter() for c in caps}
    unit_counts = []
    for pair in pairs:
        state, view_team, _ = _unpack(pair)
        own, ally, enemy = order_units(state.get("units") or [], view_team, ally_teams)
        ordered = own + ally + enemy
        unit_counts.append(len(ordered))
        rank = {int(_num(u["id"])): i for i, u in enumerate(ordered)}  # unit id -> position
        action = pair.get("action") or {}
        recips = [int(x) for x in action.get("unit_ids") or []]
        target = unit_target(action)
        totals["pairs"] += 1
        totals["recipients"] += len(recips)
        totals["recipients_not_in_observation"] += sum(r not in rank for r in recips)
        if target is not None:
            totals["unit_targets"] += 1
            totals["unit_targets_not_in_observation"] += target not in rank
        for c in caps:
            pc = per_cap[c]
            pc["pairs_over_cap"] += len(ordered) > c
            pc["units_dropped"] += max(len(ordered) - c, 0)
            # anything ranked at position >= cap gets cut
            dropped = sum(r in rank and rank[r] >= c for r in recips)
            pc["recipients_dropped"] += dropped
            pc["pairs_with_dropped_recipient"] += dropped > 0
            if target is not None and target in rank:
                pc["unit_targets_dropped"] += rank[target] >= c
    arr = np.asarray(unit_counts or [0])
    return {
        "pairs": totals["pairs"],
        "units_per_observation": {
            "mean": float(arr.mean()),
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "p99": float(np.percentile(arr, 99)),
            "max": int(arr.max()),
        },
        "recipients": totals["recipients"],
        "recipients_not_in_observation": totals["recipients_not_in_observation"],
        "unit_targets": totals["unit_targets"],
        "unit_targets_not_in_observation": totals["unit_targets_not_in_observation"],
        "by_cap": {str(c): dict(per_cap[c]) for c in caps},
    }
