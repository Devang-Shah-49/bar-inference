"""Run configuration, external inputs and checkpoint loading."""

import json
import bisect
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch


class Study:

    def __init__(self, args):
        self.repeats = args.repeats
        self.warmup = args.warmup
        self.measured = args.measured
        self.cpu_threads = args.cpu_threads
        self.run_profiler = args.run_profiler
        self.deadline_ms = args.deadline_ms
        self.source_dir = args.inputs.resolve()
        self.run_dir = args.output_dir.resolve()
        self.run_dir.mkdir(parents=True)
        self.zip_path = self.run_dir.with_suffix(".zip")

        self.devices = [torch.device(name) for name in args.devices]
        self.seed = 2026
        self.histories = (1, 8, 32, 128)
        self.context_observations = 254
        self.phases = ("early", "middle", "late")
        self.hz = 2.0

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
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

    def archive_results(self):
        temporary = self.zip_path.with_suffix(".partial.zip")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(self.run_dir.rglob("*")):
                if path.is_file():
                    archive.write(path, str(path.relative_to(self.run_dir)))
        temporary.replace(self.zip_path)

    def load_models(self, config, device):
        from bar_policy import training as T, history_model as HM

        if config["architecture"] == "snapshot":
            encoder, decoder, fspec, aspec, meta = T.load_checkpoint(
                self.checkpoint_files[config["model"]], str(device)
            )
            return (None, encoder, decoder, fspec, aspec)
        policy, fspec, aspec, meta = HM.load_checkpoint(
            self.checkpoint_files[config["model"]], str(device)
        )
        policy.history.window = config["history"]
        return (policy, policy.encoder, policy.decoder, fspec, aspec)


def prepare(study):
    from bar_policy import features as F

    study.clips = [
        RecordedClip(study, study.source_dir / "trace_data01.json"),
        RecordedClip(study, study.source_dir / "trace_pinewood.json"),
    ]
    study.checkpoint_files = {
        "random_temporal": study.source_dir / "random_temporal.pt",
        "trained_temporal_h1": study.source_dir / "temporal_h1.pt",
        "trained_temporal_h8": study.source_dir / "temporal_h8.pt",
        "trained_snapshot": study.source_dir / "snapshot_h1.pt",
    }

    study.configs = [
        {
            "model": "random_temporal",
            "history": h,
            "weight_status": "random",
            "architecture": "temporal",
        }
        for h in study.histories
    ]
    study.configs += [
        {
            "model": f"trained_temporal_h{h}",
            "history": h,
            "weight_status": "trained",
            "architecture": "temporal",
        }
        for h in (1, 8)
    ]
    study.configs += [
        {
            "model": "trained_snapshot",
            "history": 1,
            "weight_status": "trained",
            "architecture": "snapshot",
        }
    ]

    _, _, _, fspec, aspec = study.load_models(study.configs[0], torch.device("cpu"))

    workload = []
    for clip in study.clips:
        for phase in study.phases:
            frames = clip.frames(phase)
            for index, frame in enumerate(frames):
                row = clip.states[str(frame)]
                encoded = fspec.encode(row, map_name=clip.map_name)
                if index >= study.context_observations:
                    workload.append(
                        {
                            "replay": clip.replay,
                            "map": clip.map_name,
                            "phase": phase,
                            "source_frame": frame,
                            "source_seconds": frame / 30,
                            "units_total": encoded.n_units_total,
                            "units_retained": len(encoded.unit_ids),
                            "own_retained": int(
                                (encoded.relation == F.RELATION_OWN).sum()
                            ),
                            "enemy_retained": int(
                                (encoded.relation == F.RELATION_ENEMY).sum()
                            ),
                            "requested_orders_previous_tick": len(
                                clip.preceding(frame - 15, frame)
                            ),
                        }
                    )

    pd.DataFrame(workload).to_csv(study.run_dir / "workload.csv", index=False)

    model_sizes = []
    for config in study.configs:
        policy, encoder, decoder, _, _ = study.load_models(config, torch.device("cpu"))
        counts = {
            "encoder": sum((p.numel() for p in encoder.parameters())),
            "decoder": sum((p.numel() for p in decoder.parameters())),
            "history_parameters": (
                sum((p.numel() for p in policy.history.parameters())) if policy else 0
            ),
        }
        model_sizes.append(
            {
                **config,
                **counts,
                "total_parameters": sum(counts.values()),
                "action_types": len(aspec.types),
                "location_classes": len(aspec.grid),
                "unit_cap": fspec.unit_cap,
            }
        )
        del policy, encoder, decoder
    pd.DataFrame(model_sizes).to_csv(study.run_dir / "model_sizes.csv", index=False)

    cpu_name = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu_name = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            )
        )

    study.run_config = {
        "source_commit": "1cca97da573ca25f4579d8147f0a4d547f1fbadf",
        "data_commit": "bfb6bb82b0b0e99f3906a2551fff0bcdd55fdc5c",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "cpu": cpu_name,
        "cpu_threads": study.cpu_threads,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "devices": [str(device) for device in study.devices],
        "precision": "FP32",
        "backend": "eager",
        "batch_size": 1,
        "seed": study.seed,
        "warmup_per_repeat": study.warmup,
        "measured_per_recording_phase_repeat": study.measured,
        "repeats": study.repeats,
        "observation_hz": 2.0,
        "offered_decision_hz": study.hz,
        "deadline_ms": study.deadline_ms,
        "initial_observation_age_ms": 0.0,
        "configs": study.configs,
    }

    if torch.cuda.is_available():
        study.run_config["gpu_memory_mib"] = (
            torch.cuda.get_device_properties(0).total_memory / 2**20
        )
        study.run_config["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        study.run_config["nvidia_smi"] = subprocess.run(
            ["nvidia-smi"], text=True, capture_output=True
        ).stdout

    study.save_json("run_config.json", study.run_config)
    print(
        pd.DataFrame(workload)
        .groupby(["replay", "phase"])[
            ["units_total", "units_retained", "requested_orders_previous_tick"]
        ]
        .agg(["mean", "max"])
        .round(2)
        .to_string()
    )
    study.archive_results()


class RecordedClip:

    def __init__(self, study, path):
        self.study = study
        self.data = json.loads(path.read_text())
        self.states = self.data["states"]
        self.requests = sorted(
            self.data["requests"],
            key=lambda r: (r["frame"], r["packet_index"], r.get("command_index", 0)),
        )
        self.request_frames = [r["frame"] for r in self.requests]
        self.map_name = self.data["map_name"]
        self.replay = self.data.get("replay_id", "d2b6b16a453a0b1db4c263d5aa0bc683")
        self.endpoints = self.data["endpoints"]

    def frames(self, phase):
        first = self.endpoints[phase][0]
        return list(
            range(
                first - self.study.context_observations * 15,
                first + self.study.measured * 15,
                15,
            )
        )

    def preceding(self, previous, frame):
        if previous is None:
            return []
        lo = bisect.bisect_left(self.request_frames, previous)
        hi = bisect.bisect_left(self.request_frames, frame)
        return self.requests[lo:hi]
