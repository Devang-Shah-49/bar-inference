#!/usr/bin/env python3
"""Decode BAR/Recoil 2026.07.04 demo command packets. Python 3 stdlib only.

Schema verified against that engine tag's demofile.h, BaseNetProtocol.cpp,
SelectedUnitsHandler.cpp and ClientReadNet.cpp. This is a packet decoder,
not a game-state simulator. Unit lists are requested recipients; runtime may
reject invalid/dead/unauthorized units. Lua order packets can be UI automation.
"""

import argparse
import collections
import gzip
import hashlib
import json
import pathlib
import statistics
import struct

NAMES = {
    0: "STOP",
    1: "INSERT",
    2: "REMOVE",
    5: "WAIT",
    10: "MOVE",
    15: "PATROL",
    16: "FIGHT",
    20: "ATTACK",
    21: "AREA_ATTACK",
    25: "GUARD",
    40: "REPAIR",
    45: "FIRE_STATE",
    50: "MOVE_STATE",
    65: "SELF_DESTRUCT",
    75: "LOAD_UNITS",
    76: "LOAD_ONTO",
    80: "UNLOAD_UNITS",
    81: "UNLOAD_UNIT",
    85: "ON_OFF",
    90: "RECLAIM",
    95: "CLOAK",
    100: "STOCKPILE",
    105: "MANUAL_FIRE",
    110: "RESTORE",
    115: "REPEAT",
    120: "TRAJECTORY",
    125: "RESURRECT",
    130: "CAPTURE",
    135: "AUTO_REPAIR",
    145: "IDLE_MODE",
}
TYPES = {
    1: "KEYFRAME",
    2: "NEWFRAME",
    11: "COMMAND",
    12: "SELECT",
    14: "AICOMMAND",
    15: "AICOMMANDS",
    30: "GAMEOVER",
    50: "LUAMSG",
    76: "AICOMMAND_TRACKED",
}


class Reader:
    def __init__(self, data, offset=0):
        self.data, self.pos = data, offset

    def get(self, fmt):
        fmt = "<" + fmt
        v = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v

    def vector(self, fmt, n):
        assert n >= 0
        return list(
            struct.unpack_from(
                "<" + str(n) + fmt, self.data, self._advance(struct.calcsize(fmt) * n)
            )
        )

    def _advance(self, n):
        p = self.pos
        self.pos += n
        return p

    def done(self):
        assert self.pos == len(self.data), (self.pos, len(self.data))


def parse(path, out):
    raw = path.read_bytes()
    b = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    assert b[:16] == b"spring demofile\0"
    version, hsize = struct.unpack_from("<ii", b, 16)
    assert version == 5 and hsize == 352, (version, hsize)
    engine = b[24:280].split(b"\0")[0].decode()
    assert (
        engine == "2026.07.04"
    ), f"Unvalidated engine version {engine}; audit protocol before reuse"
    fields = [
        "script_size",
        "stream_size",
        "game_time_seconds",
        "wallclock_seconds",
        "num_players",
        "player_stats_size",
        "player_stats_element_size",
        "num_teams",
        "team_stats_size",
        "team_stats_element_size",
        "team_stats_period",
        "winning_ally_teams_size",
    ]
    header = dict(zip(fields, struct.unpack_from("<12i", b, 304)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "startscript.txt").write_bytes(b[hsize : hsize + header["script_size"]])
    pos = hsize + header["script_size"]
    end = pos + header["stream_size"]
    assert header["stream_size"] > 0 and end <= len(b), "Incomplete replay"
    frame = -1
    selections = {}
    packets = collections.Counter()
    rows = []
    batches = []
    gameovers = []
    luatypes = collections.Counter()
    checkpoints = []
    chunk_index = 0
    while pos < end:
        recorded_time, length = struct.unpack_from("<fI", b, pos)
        pos += 8
        assert length > 0 and pos + length <= end
        data = b[pos : pos + length]
        pos += length
        chunk_index += 1
        typ = data[0]
        packets[typ] += 1
        if typ in (1, 2):
            frame += 1
            if typ == 1:
                assert length == 5
                checkpoint = struct.unpack_from("<i", data, 1)[0]
                assert checkpoint == frame, (checkpoint, frame)
                checkpoints.append(frame)
            else:
                assert length == 1
            continue
        if typ == 30:
            gameovers.append(
                {"frame": frame, "sim_seconds": frame / 30, "raw_hex": data.hex()}
            )
        if typ == 50:
            # Includes camera/UI/custom Lua messages. Preserve separately;
            # do not silently call undecoded Lua messages idle/no-op actions.
            luatypes[(data[3], struct.unpack_from("<H", data, 4)[0], data[6])] += 1
        if typ not in (11, 12, 14, 15, 76):
            continue
        r = Reader(data, 1)
        assert r.get("H") == length
        player = r.get("B")
        if typ == 12:
            assert (length - r.pos) % 2 == 0
            selections[player] = r.vector("h", (length - r.pos) // 2)
            r.done()
            continue
        base = {
            "packet_index": chunk_index,
            "frame": frame,
            "sim_seconds": frame / 30,
            "replay_clock_seconds": recorded_time,
            "player_id": player,
            "network_type": TYPES[typ],
        }
        commands = []
        if typ == 11:
            cmd, timeout, options, n = r.get("iiBI")
            params = r.vector("f", n)
            commands = [(cmd, timeout, options, params)]
            units = list(selections.get(player, []))
            pairwise = False
        elif typ in (14, 76):
            ai, team, unit = r.get("BBh")
            cmd, timeout, options, n = r.get("iiBI")
            base.update(ai_instance_id=ai, ai_team_id=team)
            if typ == 76:
                base["ai_command_id"] = r.get("i")
            params = r.vector("f", n)
            commands = [(cmd, timeout, options, params)]
            units = [unit]
            pairwise = False
        else:
            ai, pairwise, refid, refopts, refsize = r.get("BBiBH")
            base["ai_instance_id"] = ai
            units = r.vector("h", r.get("H"))
            ncmd = r.get("H")
            for _ in range(ncmd):
                cmd = r.get("i") if refid == 0 else refid
                options = r.get("B") if refopts == 255 else refopts
                n = r.get("H") if refsize == 65535 else refsize
                commands.append((cmd, None, options, r.vector("f", n)))
        r.done()
        batch = dict(
            base,
            pairwise=bool(pairwise),
            unit_ids=units,
            command_count=len(commands),
            commands=[
                {"command_id": a, "timeout": t, "options": o, "params": p}
                for a, t, o, p in commands
            ],
        )
        batches.append(batch)
        # Receiver applies only min(unitCount, commandCount) in pairwise mode.
        applied_commands = commands[: len(units)] if pairwise else commands
        for ci, (cmd, timeout, options, params) in enumerate(applied_commands):
            recipients = units[ci : ci + 1] if pairwise else units
            row = dict(
                base,
                command_index=ci,
                command_id=cmd,
                command_name=(
                    ("BUILD_UNITDEF_" + str(-cmd))
                    if cmd < 0
                    else NAMES.get(cmd, "CUSTOM_" + str(cmd))
                ),
                unit_ids=recipients,
                options=options,
                params=params,
                pairwise=bool(pairwise),
                timeout=timeout,
            )
            rows.append(row)
    assert pos == end
    for name, items in [("command_packets.jsonl", batches), ("commands.jsonl", rows)]:
        with (out / name).open("w") as f:
            for row in items:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
    first_gameover = gameovers[0]["frame"] if gameovers else frame
    playing = [r for r in rows if 0 <= r["frame"] <= first_gameover]
    byplayer = {}
    for player in sorted({r["player_id"] for r in playing}):
        rr = [r for r in playing if r["player_id"] == player]
        pp = [
            p
            for p in batches
            if p["player_id"] == player and 0 <= p["frame"] <= first_gameover
        ]
        times = sorted({r["frame"] for r in rr})
        gaps = [(b - a) / 30 for a, b in zip(times, times[1:])]
        byplayer[player] = {
            "command_records": len(rr),
            "network_order_packets": len(pp),
            "distinct_command_frames": len(times),
            "first_frame": min(times),
            "last_frame": max(times),
            "records_per_sim_second": (
                len(rr) / (first_gameover / 30) if first_gameover > 0 else None
            ),
            "records_per_sim_minute": (
                len(rr) / (first_gameover / 30 / 60) if first_gameover > 0 else None
            ),
            "median_gap_between_distinct_command_frames_seconds": (
                statistics.median(gaps) if gaps else None
            ),
            "type_counts": dict(collections.Counter(r["command_name"] for r in rr)),
        }
    summary = {
        "input": str(path),
        "compressed_bytes": len(raw),
        "uncompressed_bytes": len(b),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "engine": engine,
        "header": header,
        "packet_count": chunk_index,
        "packet_type_counts": {TYPES.get(k, str(k)): v for k, v in packets.items()},
        "verified_keyframe_checkpoints": len(checkpoints),
        "first_keyframe": checkpoints[0] if checkpoints else None,
        "last_keyframe": checkpoints[-1] if checkpoints else None,
        "last_sim_frame": frame,
        "simulation_frame_packets": packets[1] + packets[2],
        "simulation_frame_rate_from_engine_source_hz": 30,
        "gameover_messages": gameovers,
        "decoded_order_packets": len(batches),
        "decoded_command_records": len(rows),
        "records_through_first_gameover": len(playing),
        "requested_per_unit_applications_through_first_gameover": sum(
            len(r["unit_ids"]) for r in playing
        ),
        "by_player_through_first_gameover": byplayer,
        "ai_instance_ids": dict(
            collections.Counter(
                r.get("ai_instance_id") for r in rows if "ai_instance_id" in r
            )
        ),
        "undecoded_lua_packet_count": packets[50],
        "limits": [
            "No game state reconstructed by this parser.",
            "Recipient IDs reflect requested recipients; runtime validation/formation transformations are not applied.",
            "COMMAND vs AI-named packet is a network path, not a reliable raw-human vs automation label.",
            "LUAMSG, CCOMMAND, share/team actions and other packets are not parsed as unit commands here.",
            "Command records are expanded within a packet, not per requested recipient; preserve packet_index for grouping.",
            "Simulation frame identifies state interval; multiple orders in a frame need their recorded sequence.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("demo", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    parse(args.demo, args.out)
