"""Check actual frozen examples and prevent same-frame observation leakage."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "joiner", ROOT / "scripts/join_state_commands.py"
)
JOINER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(JOINER)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class JoinTests(unittest.TestCase):
    def test_real_example_matches_frozen_result(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                JOINER.run(
                    ROOT / "examples/state_frames.jsonl",
                    ROOT / "examples/commands.jsonl",
                    ROOT / "examples/player_teams.txt",
                    output,
                )
            self.assertEqual(
                read_jsonl(output / "state_command_pairs.jsonl"),
                read_jsonl(ROOT / "examples/state_command_pairs.jsonl"),
            )
            summary = json.loads((output / "pairing_summary.json").read_text())
            self.assertEqual(summary["paired_command_records"], 3)
            self.assertEqual(summary["unmatched_commands_in_exported_frame_range"], 0)

    def test_current_frame_cannot_replace_missing_earlier_state(self):
        pair = read_jsonl(ROOT / "examples/state_command_pairs.jsonl")[0]
        current = {
            "kind": "state",
            "phase": "GameFrame",
            "viewTeam": pair["view_team"],
            "frame": pair["action_frame"],
            "state": pair["state"],
        }
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            (tmp / "states.jsonl").write_text(json.dumps(current) + "\n")
            (tmp / "commands.jsonl").write_text(json.dumps(pair["action"]) + "\n")
            with contextlib.redirect_stdout(io.StringIO()):
                JOINER.run(
                    tmp / "states.jsonl",
                    tmp / "commands.jsonl",
                    ROOT / "examples/player_teams.txt",
                    tmp / "out",
                )
            summary = json.loads((tmp / "out/pairing_summary.json").read_text())
            self.assertEqual(summary["paired_command_records"], 0)
            self.assertEqual(summary["unmatched_commands_in_exported_frame_range"], 1)


if __name__ == "__main__":
    unittest.main()
