"""Run configuration, fixed cases, external inputs and checkpoint loading."""

import bisect
import hashlib
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

SCHEMA = "c02-parity-fixture-v1"
STRIDE = 15

CONFIGS = {
    "random_h8": ("random_temporal.pt", 8, "random"),
    "trained_h1": ("temporal_h1.pt", 1, "trained"),
    "trained_h8": ("temporal_h8.pt", 8, "trained"),
}

# Recorded windows of 40 snapshots (20 s). Two segments have a game reset between them.
CASES = {
    "quiet_opening": ("trace_data01.json", [(240, 40)]),
    "construction": ("trace_data01.json", [(2700, 40)]),
    "several_orders_one_frame": ("trace_data01.json", [(9000, 40)]),
    "combat": ("trace_pinewood.json", [(38070, 40)]),
    "disappearing_target": ("trace_data01.json", [(14715, 40)]),
    "game_reset": ("trace_data01.json", [(4050, 20), (18000, 20)]),
}

CONTROLS = (
    "unit_reorder",
    "padding_unmasked",
    "target_mask_own_only",
    "sampling_temperature",
    "stale_history",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Study:

    def __init__(self, args):
        self.source_dir = args.inputs.resolve()
        self.run_dir = args.output_dir.resolve()
        self.run_dir.mkdir(parents=True)
        self.zip_path = self.run_dir.with_suffix(".zip")
        self.fixture_dir = (
            args.fixtures.resolve() if args.fixtures else self.run_dir / "fixtures"
        )
        self.build = args.fixtures is None
        self.backend = args.backend
        self.devices = [torch.device(name) for name in args.devices]
        self.cpu_threads = args.cpu_threads
        self.run_controls = args.controls
        self.seed = 2026
        self.tolerances = json.loads(
            (Path(__file__).with_name("tolerances.json")).read_text()
        )

        torch.set_default_dtype(torch.float32)
        torch.set_num_threads(self.cpu_threads)
        torch.set_float32_matmul_precision("highest")
        if any((d.type == "cuda" for d in self.devices)):
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        sys.path.insert(0, str(self.source_dir))

    def save_json(self, name, value):
        path = self.run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, default=str) + "\n")

    def archive_results(self):
        temporary = self.zip_path.with_suffix(".partial.zip")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(self.run_dir.rglob("*")):
                if path.is_file():
                    archive.write(path, str(path.relative_to(self.run_dir)))
        temporary.replace(self.zip_path)

    def load_models(self, config, device):
        from bar_policy import history_model as HM

        file, history, _ = CONFIGS[config]
        policy, fspec, aspec, meta = HM.load_checkpoint(
            self.source_dir / file, str(device)
        )
        policy.history.window = history
        return policy, fspec, aspec

    def versions(self, config):
        """Schema, checkpoint and codec versions recorded with every result."""
        from bar_policy import history_model as HM

        file = CONFIGS[config][0]
        _, fspec, aspec = self.load_models(config, torch.device("cpu"))
        codec = lambda text: {  # noqa: E731
            "version": json.loads(text)["version"],
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        return {
            "fixture_schema": SCHEMA,
            "checkpoint": {
                "file": file,
                "sha256": sha256(self.source_dir / file),
                "format": HM.CHECKPOINT_FORMAT,
            },
            "feature_codec": codec(fspec.to_json()),
            "action_codec": codec(aspec.to_json()),
        }


def prepare(study):
    study.traces = {
        name: RecordedClip(study.source_dir / name)
        for name in ("trace_data01.json", "trace_pinewood.json")
    }
    study.configs = list(CONFIGS)
    study.cases = CASES
    study.config_versions = {config: study.versions(config) for config in study.configs}

    try:
        commit = subprocess.check_output(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        commit = None
    notes = study.source_dir / "training_notes.json"

    study.run_config = {
        "repo_commit": commit,
        "team_b_sources": json.loads(notes.read_text()) if notes.exists() else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "devices": [str(device) for device in study.devices],
        "backend": study.backend,
        "precision": "FP32",
        "cpu_threads": study.cpu_threads,
        "seed": study.seed,
        "fixtures": study.fixture_dir.name,
        "tolerances": study.tolerances,
        "versions": study.config_versions,
        "traces": {name: sha256(clip.path) for name, clip in study.traces.items()},
    }
    study.save_json("run_config.json", study.run_config)


class RecordedClip:

    def __init__(self, path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text())
        self.states = self.data["states"]
        self.requests = sorted(
            self.data["requests"],
            key=lambda r: (r["frame"], r["packet_index"], r.get("command_index", 0)),
        )
        self.request_frames = [r["frame"] for r in self.requests]
        self.map_name = self.data["map_name"]
        self.replay = self.data["replay_id"]

    def row(self, frame):
        return self.states[str(frame)]

    def preceding(self, previous, frame):
        if previous is None:
            return []
        lo = bisect.bisect_left(self.request_frames, previous)
        hi = bisect.bisect_left(self.request_frames, frame)
        return self.requests[lo:hi]

    def episodes(self):
        """Recorded snapshots in contiguous runs. A gap starts a new episode."""
        frames = sorted(int(f) for f in self.states)
        runs = [[frames[0]]]
        for frame in frames[1:]:
            if frame != runs[-1][-1] + STRIDE:
                runs.append([])
            runs[-1].append(frame)
        return frames, runs
