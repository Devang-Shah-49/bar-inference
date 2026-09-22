#!/usr/bin/env python3
"""Join actual replay-exported state frames to decoded original unit commands.

Uses snapshot frame F-1 for command frame F, deliberately preserving a strictly
earlier frame. A GameFrame snapshot precedes that frame's simulation update.
This proves an observation/action extraction path, not precise human visual
latency or complete observation/action coverage.
"""

import argparse
import collections
import json
import pathlib
import re


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def run(states_path, commands_path, script_path, out):
    script = script_path.read_text()
    player_teams = {}
    for num, body in re.findall(r"\[player(\d+)\]\s*\{([^{}]*)\}", script, re.I):
        team = re.search(r"\bteam\s*=\s*(\d+)\s*;", body, re.I)
        spec = re.search(r"\bspectator\s*=\s*(\d+)\s*;", body, re.I)
        if team and (not spec or spec[1] == "0"):
            player_teams[int(num)] = int(team[1])
    assert player_teams, "No active players in startscript"
    states = {}
    by_team = collections.defaultdict(list)
    for x in read_jsonl(states_path):
        if x.get("kind") != "state":
            continue
        key = (x["viewTeam"], x["frame"])
        assert key not in states, ("Duplicate state", key)
        assert isinstance(x.get("state"), dict), ("Missing state", key)
        states[key] = x
        by_team[x["viewTeam"]].append(x["frame"])
    assert states, "No actual state rows found"
    out.mkdir(parents=True, exist_ok=True)
    pairs = []
    unmatched = []
    max_frame = max(x["frame"] for x in states.values())
    for cmd in read_jsonl(commands_path):
        if not 0 < cmd["frame"] <= max_frame:
            continue
        team = player_teams.get(cmd["player_id"])
        before = states.get((team, cmd["frame"] - 1))
        if before is None:
            unmatched.append(cmd)
            continue
        pairs.append(
            {
                "state_frame": before["frame"],
                "state_phase": before["phase"],
                "action_frame": cmd["frame"],
                "player_id": cmd["player_id"],
                "view_team": team,
                "state": before["state"],
                "action": cmd,
                "alignment": "GameFrame snapshot at F-1 paired with original network unit-command request at F",
            }
        )
    with (out / "state_command_pairs.jsonl").open("w") as f:
        for x in pairs:
            f.write(json.dumps(x, separators=(",", ":")) + "\n")
    groups = {}
    for p in pairs:
        key = (p["player_id"], p["action_frame"])
        if key not in groups:
            groups[key] = {k: v for k, v in p.items() if k != "action"}
            groups[key]["actions"] = []
        groups[key]["actions"].append(p["action"])
    with (out / "state_action_groups.jsonl").open("w") as f:
        for x in groups.values():
            f.write(json.dumps(x, separators=(",", ":")) + "\n")
    cadence = {}
    for team, frames in by_team.items():
        frames.sort()
        cadence[team] = {
            "count": len(frames),
            "first_frame": frames[0],
            "last_frame": frames[-1],
            "nonconsecutive_gaps": sum(b != a + 1 for a, b in zip(frames, frames[1:])),
            "unique_frame_steps": sorted(
                set(b - a for a, b in zip(frames, frames[1:]))
            ),
        }
    summary = {
        "player_to_team": player_teams,
        "state_rows_all_teams": len(states),
        "state_rows_human_teams": sum(
            len(by_team[t]) for t in set(player_teams.values())
        ),
        "state_cadence_by_team": cadence,
        "paired_command_records": len(pairs),
        "paired_original_order_packets": len(
            {p["action"]["packet_index"] for p in pairs}
        ),
        "distinct_player_frame_action_groups": len(groups),
        "paired_records_by_player": dict(
            collections.Counter(p["player_id"] for p in pairs)
        ),
        "unmatched_commands_in_exported_frame_range": len(unmatched),
        "pair_action_first_frame": min(
            (p["action_frame"] for p in pairs), default=None
        ),
        "pair_action_last_frame": max((p["action_frame"] for p in pairs), default=None),
        "all_states_strictly_before_actions": all(
            p["state_frame"] < p["action_frame"] for p in pairs
        ),
        "visibility": "Current LOS plus allied units; radar-only contacts and last-seen memory omitted.",
        "limits": [
            "States are exported feature subsets, not serialized full engine state.",
            "F-1 GameFrame snapshots precede the F-1 physics update, so are conservative earlier inputs, not exact decision-time views.",
            "Actions are requested original network unit orders, not proofs of engine acceptance or distinct human decisions.",
            "Same-frame order history, unsupported Lua/game actions, terrain features and observation memory need further work for a complete policy.",
        ],
    }
    (out / "pairing_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--states", type=pathlib.Path, required=True)
    p.add_argument("--commands", type=pathlib.Path, required=True)
    p.add_argument("--startscript", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args()
    run(a.states, a.commands, a.startscript, a.out)
