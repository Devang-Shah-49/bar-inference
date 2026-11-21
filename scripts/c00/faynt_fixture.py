#!/usr/bin/env python3
"""Verify and convert pinned Slippi replays to Faynt tensors."""

import hashlib
import shutil
import time
from pathlib import Path
from urllib.request import Request, urlopen

import melee
import torch

REPLAY_NAME = "itemExport.slp"
REPLAY_REV = "ff815345e641836a331191320c0f6eae21542a5f"
REPLAY_SHA256 = "db92955b1155f17420d46c71494709ee8a5e475d6a1eb3d28671cc0a3f2eedfa"
REPLAY_URL = f"https://raw.githubusercontent.com/project-slippi/slippi-js/{REPLAY_REV}/slp/{REPLAY_NAME}"
REPLAYS = {
    "itemExport.slp": (REPLAY_SHA256, melee.Stage.BATTLEFIELD),
    "techTester.slp": ("05f02093dcbe2314ca0aa9547f596ac2295f3d831c72ee9b52fa70a215060351", melee.Stage.FINAL_DESTINATION),
    "facingDirection.slp": ("84940c4bcd52ff139030d798e7e2262d4c37104b3e6bad7eae285b183972a34f", melee.Stage.POKEMON_STADIUM),
}
CLIPS = (
    ("itemExport.slp", 64), ("itemExport.slp", 640),
    ("techTester.slp", 64), ("techTester.slp", 640), ("techTester.slp", 1280),
    ("facingDirection.slp", 64), ("facingDirection.slp", 640), ("facingDirection.slp", 1280),
)
PORTS = (1, 2)  # Controlled port first, opponent second.


def verified_file(path, expected, url=None):
    """Use a matching local file or fetch and verify the pinned public asset."""
    path = Path(path)
    if not path.exists():
        if url is None:
            raise FileNotFoundError(f"Local override is missing {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        try:
            with urlopen(Request(url, headers={"User-Agent": "faynt-c00"}), timeout=120) as source:
                with temp.open("wb") as target:
                    shutil.copyfileobj(source, target)
            verified_file(temp, expected)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected {expected}, got {actual}.")
    return path


# Field conventions follow the published Faynt-Benchmarks libmelee adapter.
BUTTONS = ("A", "B", "X", "Y", "Z", "L", "R", "D_UP")
BUTTON_ENUMS = {name: melee.Button(name) for name in BUTTONS}
MAX_ITEMS = 15

def player_row(player):
    controller = player.controller_state
    row = {
        "percent": int(player.percent),
        "facing": bool(player.facing),
        "x": float(player.position.x),
        "y": float(player.position.y),
        "action": int(player.action.value),
        "invulnerable": bool(player.invulnerable),
        "character": int(player.character.value),
        "jumps_left": int(player.jumps_left),
        "shield_strength": float(player.shield_strength),
        "on_ground": bool(player.on_ground),
    }
    row["nana"] = {"exists": False, **{key: type(value)() for key, value in row.items()}}
    row["controller"] = {
        "main_stick": dict(zip(("x", "y"), map(float, controller.main_stick), strict=True)),
        "c_stick": dict(zip(("x", "y"), map(float, controller.c_stick), strict=True)),
        "shoulder": float(controller.l_shoulder),
        "buttons": {name: bool(controller.processed_button[button]) for name, button in BUTTON_ENUMS.items()},
    }
    return row

def read_recorded_rows(path, trace_length, expected_stage):
    console = melee.Console(path=str(path), is_dolphin=False, skip_rollback_frames=False)
    if not console.connect():
        raise RuntimeError(f"libmelee could not open {path}")
    rows = []
    next_frame = -123
    assigned = {}
    free = list(reversed(range(MAX_ITEMS)))
    while (state := console.step()) is not None:
        if state.frame != next_frame:
            raise ValueError(f"Replay gap or rollback: expected {next_frame}, got {state.frame}")
        next_frame += 1
        if state.frame >= trace_length:
            break
        if set(state.players) != set(PORTS) or state.stage != expected_stage:
            raise ValueError(f"Unexpected ports or stage at replay frame {state.frame}")
        if any(player.nana is not None for player in state.players.values()):
            raise ValueError("This fixture adapter expects two solo fighters.")

        active = {int(item.spawn_id): item for item in state.projectiles}
        if len(active) != len(state.projectiles) or len(active) > MAX_ITEMS:
            raise ValueError(f"Unexpected projectile IDs or count at frame {state.frame}")
        for spawn_id in list(assigned):
            if spawn_id not in active:
                free.append(assigned.pop(spawn_id))
        for spawn_id in active:
            if spawn_id not in assigned:
                assigned[spawn_id] = free.pop()
        if state.frame < 0:
            continue

        items = {"exists": [False] * MAX_ITEMS, "type": [0] * MAX_ITEMS, "state": [0] * MAX_ITEMS,
                 "x": [0.0] * MAX_ITEMS, "y": [0.0] * MAX_ITEMS}
        for spawn_id, item in active.items():
            slot = assigned[spawn_id]
            items["exists"][slot] = True
            items["type"][slot] = int(item.type.value)
            items["state"][slot] = int(item.subtype)
            items["x"][slot] = float(item.position.x)
            items["y"][slot] = float(item.position.y)
        rows.append({
            "p0": player_row(state.players[PORTS[0]]),
            "p1": player_row(state.players[PORTS[1]]),
            "stage": int(state.stage.value),
            "randall": {"x": 0.0, "y": 0.0},  # Absent on these three stages.
            "fod_platforms": {"left": 0.0, "right": 0.0},  # Absent on these three stages.
            "items": items,
        })
    if len(rows) != trace_length:
        raise ValueError(f"Expected {trace_length} playable frames, got {len(rows)}.")
    return rows, console.slp_version

def tensor_rows(rows):
    """Add a leading row axis. Scalar leaves are [N]; item leaves are [N, 15]."""
    if isinstance(rows[0], dict):
        return {name: tensor_rows([row[name] for row in rows]) for name in rows[0]}
    first = rows[0][0] if isinstance(rows[0], list) else rows[0]
    dtype = {float: torch.float32, int: torch.long, bool: torch.bool}[type(first)]
    return torch.tensor(rows, dtype=dtype)

def tree_map(fn, tree):
    return {key: tree_map(fn, value) if isinstance(value, dict) else fn(value) for key, value in tree.items()}

def move_game(game, device):
    return tree_map(lambda tensor: tensor.to(device, non_blocking=True), game)

def inputs(game):
    return {"game_state_t": game, "controller_t": game["p0"]["controller"]}


class Trace:
    """Index device-resident replay tensors by frame or causal prefix."""

    def __init__(self, tensors):
        self.tensors = tensors

    def frame(self, index):
        return tree_map(lambda tensor: tensor[:, index], self.tensors)

    def prefix(self, start, end):
        return tree_map(lambda tensor: tensor[:, start:end], self.tensors)

    def select(self, lane_ids):
        ids = torch.tensor(lane_ids, device=self.tensors["stage"].device)
        return Trace(tree_map(lambda tensor: tensor.index_select(0, ids), self.tensors))

    def pair_frames(self, first, second):
        return tree_map(lambda tensor: tensor[0, [first, second]], self.tensors)


def load_replay(assets, replay_file, trace_length, name=REPLAY_NAME):
    sha256, stage = REPLAYS[name]
    url = f"https://raw.githubusercontent.com/project-slippi/slippi-js/{REPLAY_REV}/slp/{name}"
    replay_path = replay_file or assets / name
    verified_file(replay_path, sha256, None if replay_file else url)
    started_parse = time.perf_counter()
    recorded, replay_version = read_recorded_rows(replay_path, trace_length, stage)
    parse_ms = (time.perf_counter() - started_parse) * 1000
    trace_cpu = tree_map(lambda tensor: tensor.unsqueeze(0), tensor_rows(recorded))
    replay_record = {
        "file": name, "source": url, "source_revision": REPLAY_REV, "sha256": sha256,
        "slippi_version": replay_version, "verified_playable_prefix": [0, len(recorded) - 1],
        "controlled_port": PORTS[0], "opponent_port": PORTS[1],
        "fighters": [melee.Character(recorded[0][key]["character"]).name for key in ("p0", "p1")],
        "stage": stage.name,
        "distinct_p0_action_states": len({row["p0"]["action"] for row in recorded}),
        "max_active_projectiles": max(sum(row["items"]["exists"]) for row in recorded),
        "parse_and_field_conversion_ms": parse_ms,
    }
    return recorded, trace_cpu, replay_record


def tree_stack(trees):
    if isinstance(trees[0], dict):
        return {key: tree_stack([tree[key] for tree in trees]) for key in trees[0]}
    return torch.stack(trees)


def history_digest(tree):
    if isinstance(tree, dict):
        payload = "".join(history_digest(value) for value in tree.values()).encode()
    else:
        payload = tree.contiguous().numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def lane_groups(workload, batch_size):
    if workload == "original":
        return [(0,) * batch_size, (1,) * batch_size]
    if batch_size == 1:
        return [(index,) for index in range(len(CLIPS))]
    return [tuple(range(len(CLIPS)))]


def group_id(ids):
    return "-".join(map(str, ids))


def load_workloads(assets, lifecycle_steps, replay_file=None):
    tensors, replays = {}, []
    for name in REPLAYS:
        starts = [start for replay, start in CLIPS if replay == name]
        length = max(starts) + lifecycle_steps
        override = replay_file if name == REPLAY_NAME else None
        _, trace_cpu, info = load_replay(assets, override, length, name)
        tensors[name] = tree_map(lambda tensor: tensor[0], trace_cpu)
        replays.append(info)
    clips = [tree_map(lambda tensor: tensor[start:start + lifecycle_steps], tensors[name])
             for name, start in CLIPS]
    trace = Trace(tree_stack(clips))
    records = [
        {"clip": i, "file": name, "start_frame": start, "end_frame": start + 255,
         "input_sha256": history_digest(tree_map(lambda tensor: tensor[i, :256], trace.tensors))}
        for i, (name, start) in enumerate(CLIPS)
    ]
    assert len({record["input_sha256"] for record in records}) == len(CLIPS)
    return trace, {"replays": replays, "clips": records}
