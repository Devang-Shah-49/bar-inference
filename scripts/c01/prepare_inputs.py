#!/usr/bin/env python3
"""Reconstruct the pinned C01 models and recorded fixtures without a shared bundle."""

import argparse
import gzip
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import shutil
import tarfile
from pathlib import Path

DATA_REVISION = "bfb6bb82b0b0e99f3906a2551fff0bcdd55fdc5c"
SNAPSHOT_REVISION = "81cfdac33b116d1b2d611da0d71110f8fcb9fa2f"
TEMPORAL_REVISION = "1cca97da573ca25f4579d8147f0a4d547f1fbadf"
PINEWOOD = "4693b26ab0bf32c982b0cb1598f8aaa6"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def ensure_revision(repo, revision):
    present = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", revision + "^{commit}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if present.returncode:
        subprocess.run(
            ["git", "-C", str(repo), "fetch", "--no-tags", "origin", revision],
            check=True,
        )


def blob(repo, revision, path):
    return git(repo, "show", revision + ":" + path)


def export(repo, revision, destination, *paths):
    data = git(repo, "archive", revision, *paths)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(destination, filter="data")


def export_source(repo, revision, destination):
    paths = [
        "bar_policy",
        "LICENSE",
        "scripts/b01_report.py",
        "scripts/b02_report.py",
        "scripts/b03_report.py",
    ]
    if revision == TEMPORAL_REVISION:
        paths += ["scripts/b04_report.py", "docs/b04/README.md"]
    export(repo, revision, destination, *paths)


def restore_pinewood(repo, work):
    source = work / "data_source"
    export(
        repo,
        DATA_REVISION,
        source,
        "scripts/restore_data05.py",
        "scripts/run_data01.py",
    )
    sys.path.insert(0, str(source / "scripts"))
    from restore_data05 import restore_file

    manifest_path = "output/data-05/release/manifests/" + PINEWOOD + ".json"
    manifest = json.loads(blob(repo, DATA_REVISION, manifest_path))
    release = source / "output/data-05/release"
    restored = work / "pinewood"

    for name in (
        "data/bar_state_frames.jsonl",
        "decoded/commands.jsonl",
        "player_teams.txt",
    ):
        record = manifest["files"][name]
        parts = ["output/data-05/release/" + part["path"] for part in record["parts"]]
        export(repo, DATA_REVISION, source, *parts)
        restore_file(release, restored / name, record)

    return restored, manifest


def selected_states(lines, starts):
    needed = {
        frame
        for first in starts.values()
        for frame in range(first - 254 * 15, first + 200 * 15, 15)
    }
    states = {}
    for line in lines:
        # The pinned exporter writes frame at the beginning. Parse only selected frames.
        match = re.search(rb'"frame"\s*:\s*([0-9.]+)', line[:150])
        if match and int(float(match[1])) in needed:
            row = json.loads(line)
            if int(row.get("viewTeam", -1)) == 0:
                states[str(int(row["frame"]))] = row
    return states


def trace(states, starts, requests, map_name, replay):
    requests.sort(
        key=lambda row: (row["frame"], row["packet_index"], row.get("command_index", 0))
    )
    return {
        "states": states,
        "endpoints": {
            phase: [first + 15 * i for i in range(200)]
            for phase, first in starts.items()
        },
        "requests": requests,
        "view_team": 0,
        "stride_frames": 15,
        "sim_hz": 30,
        "map_name": map_name,
        "replay_id": replay,
        "split": "train",
    }


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def prepare_data(repo, output, pairs, work):
    from bar_policy.actions import group_orders

    starts = {"early": 135 * 30, "middle": 300 * 30, "late": 600 * 30}
    compressed = blob(
        repo, DATA_REVISION, "output/data-01/full-a/data/bar_state_frames.jsonl.gz"
    )
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        states = selected_states(stream, starts)
    with pairs.open() as stream:
        orders = list(group_orders(json.loads(line) for line in stream if line.strip()))
    requests = [order["action"] for order in orders if order["view_team"] == 0]
    write_json(
        output / "trace_data01.json",
        trace(
            states,
            starts,
            requests,
            "Great Divide V1",
            "d2b6b16a453a0b1db4c263d5aa0bc683",
        ),
    )
    print("Prepared Great Divide windows.", flush=True)

    restored, manifest = restore_pinewood(repo, work)
    end = int(manifest["metadata"]["frames"]) - 30
    starts = {
        phase: int(end * fraction) // 15 * 15
        for phase, fraction in [("early", 0.12), ("middle", 0.45), ("late", 0.80)]
    }
    with (restored / "data/bar_state_frames.jsonl").open("rb") as stream:
        states = selected_states(stream, starts)

    mapping = {
        int(player): int(team)
        for player, team in re.findall(
            r"\[player(\d+)\]\s*\{\s*team=(\d+);",
            (restored / "player_teams.txt").read_text(),
        )
    }
    with (restored / "decoded/commands.jsonl").open() as stream:
        requests = [json.loads(line) for line in stream if line.strip()]
    requests = [row for row in requests if mapping.get(row["player_id"]) == 0]
    write_json(
        output / "trace_pinewood.json",
        trace(states, starts, requests, manifest["metadata"]["map_name"], PINEWOOD),
    )
    print("Prepared Pinewood windows.", flush=True)


def train(script, pairs, output, checkpoint, history=None):
    command = [sys.executable, str(script), "train", str(pairs)]
    command += ["--seeds", "0", "--out", str(output), "--ckpt", str(checkpoint)]

    if history is not None:
        command.extend(["--windows", str(history)])

    environment = os.environ.copy()
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        environment[name] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(command, check=True, env=environment)


def prepare_weights(output, pairs):
    import torch
    import b04_report
    from bar_policy import history_model as HM

    torch.set_num_threads(1)
    policy, fspec, aspec, meta = HM.load_checkpoint(output / "temporal_h8.pt")
    torch.manual_seed(2026)
    random_policy = HM.HistoryPolicy(fspec, aspec, **meta["kwargs"]).eval()
    HM.save_checkpoint(
        output / "random_temporal.pt",
        random_policy,
        meta["kwargs"],
        fspec,
        aspec,
        meta["data_version"],
        {"seed": 2026, "weights": "random", "history_windows": [1, 8, 32, 128]},
    )
    args = argparse.Namespace(pairs=str(pairs), cap=128, cell=128)
    _, _, episodes, _, _ = b04_report.episodes_for(args, specs=(fspec, aspec))
    event_pairs = [
        item[2]
        for episode in episodes["val"]
        if episode.key[0] == 0
        for item in episode.items
    ]
    write_json(output / "event_pairs.json", event_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--zip", action="store_true", help="Also package the directory for Kaggle"
    )
    args = parser.parse_args()

    sys.dont_write_bytecode = True
    repo, output = args.repo.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True)
    for revision in [DATA_REVISION, SNAPSHOT_REVISION, TEMPORAL_REVISION]:
        ensure_revision(repo, revision)
    export_source(repo, TEMPORAL_REVISION, output)

    with tempfile.TemporaryDirectory(prefix="c01-prepare-", dir=output.parent) as work:
        work = Path(work)
        snapshot_source = work / "snapshot"
        export_source(repo, SNAPSHOT_REVISION, snapshot_source)
        pairs = work / "state_command_pairs.jsonl"
        compressed = blob(
            repo,
            DATA_REVISION,
            "output/data-01/full-a/paired/state_command_pairs.jsonl.gz",
        )
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as source, pairs.open(
            "wb"
        ) as target:
            shutil.copyfileobj(source, target)

        recipes = [
            (
                snapshot_source / "scripts/b03_report.py",
                "snapshot_h1.pt",
                "training_snapshot.json",
                None,
            ),
            (output / "scripts/b04_report.py", "temporal_h1.pt", "training_h1.json", 1),
            (output / "scripts/b04_report.py", "temporal_h8.pt", "training_h8.json", 8),
        ]
        for script, checkpoint, report, history in recipes:
            print("Reconstructing:", checkpoint, flush=True)
            train(script, pairs, output / report, output / checkpoint, history)

        sys.path[:0] = [str(output), str(output / "scripts")]
        prepare_weights(output, pairs)
        prepare_data(repo, output, pairs, work)

    write_json(
        output / "training_notes.json",
        {
            "snapshot_source": SNAPSHOT_REVISION,
            "temporal_source": TEMPORAL_REVISION,
            "data_source": DATA_REVISION,
            "seed": 0,
            "training_device": "cpu",
            "threads": 1,
        },
    )

    if args.zip:
        archive_path = shutil.make_archive(str(output), "zip", root_dir=output)
        print("Archive:", archive_path, flush=True)
    print("Ready:", output, flush=True)


if __name__ == "__main__":
    main()
