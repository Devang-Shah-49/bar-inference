# Reproduce the first-minute extraction

The completed run used Linux x86-64, Recoil **2026.07.04**, **Beyond All Reason test-31368-8379d65**, and **Great Divide V1**. All input hashes are recorded in [provenance.json](../evidence/provenance.json).

Run these commands from the repository root. You need Python 3.10+, Bash, curl, and a 7-Zip build that supports BCJ2. Python tools need no third-party packages. A few GB of disk space are required for game assets.

## 1. Obtain the exact assets

```bash
mkdir -p runtime/engine
curl -fL 'https://github.com/beyond-all-reason/RecoilEngine/releases/download/2026.07.04/recoil_2026.07.04_amd64-linux.7z' \
  -o runtime/engine.7z
7z x runtime/engine.7z -oruntime/engine

python3 scripts/prepare_runtime.py runtime/engine runtime/data

curl -fL 'https://zero-k.info/content/games/great_divide_v1.sd7' \
  -o runtime/data/maps/great_divide_v1.sd7

curl -fL 'https://storage.uk.cloud.ovh.net/v1/AUTH_10286efc0d334efd917d476d7183232e/BAR/demos/2026-09-21_22-59-30-616_Great%20Divide%20V1_2026.07.04.sdfz' \
  -o runtime/data/demos/bar_sample.sdfz
```

Public replay metadata: [d2b6b16a453a0b1db4c263d5aa0bc683](https://api.bar-rts.com/replays/d2b6b16a453a0b1db4c263d5aa0bc683). Availability of historical downloads is outside this repository's control.

Download the pinned game package with the engine's downloader:

```bash
PRD_RAPID_USE_STREAMER=false \
PRD_RAPID_REPO_MASTER=https://repos.beyondallreason.dev/repos.gz \
  runtime/engine/pr-downloader \
  --filesystem-writepath "$PWD/runtime/data" \
  --download-game 'Beyond All Reason test-31368-8379d65'

python3 scripts/verify_pool.py \
  runtime/data/packages/94e5ffea31d0f07f69e196472aeba83a.sdp \
  runtime/data/pool --output runtime/pool_validation.json
```

The completed download contained 18,518 pooled entries, totaling 3,386,675,972 decompressed bytes. The downloader reported success while two files were truncated, so the pool check is part of the reproduction. If it lists failures, refetch each affected digest from `https://repos.beyondallreason.dev/byar/pool/<first-two-hex>/<remaining-hex>.gz` and repeat verification.

## 2. Decode the original commands

```bash
python3 scripts/parse_bar_demo.py runtime/data/demos/bar_sample.sdfz \
  --out output/decoded
```

The parser checks the demo header, pinned engine version, packet sizes and frame checkpoints. The four covered order families are decoded without running the engine. State reconstruction is the separate step below.

## 3. Export observations during playback

```bash
bash scripts/run_replay.sh runtime/engine runtime/data \
  runtime/data/demos/bar_sample.sdfz > runtime/run.log 2>&1
```

The widget defaults to frames 0 through 1800, inclusive. Loading and the recorded pregame precede frame zero. In the verified run, frame zero arrived about 102 wall-clock seconds after launch; the first-minute capture finished around 162 seconds.

When `runtime/data/bar_state_command_widget.jsonl` contains a `kind: "cadence"` row with `lastFrame: 1800` and `gapCount: 0`, stop the process with Ctrl-C. The widget stops capturing at its configured limit but does not quit the engine. Save the output before another run, which overwrites it.

The engine log must report matching replay/server and client map and game checksums. Successful output alone does not establish compatible replay simulation.

Outputs:

- `runtime/data/bar_state_frames.jsonl`: observations for every team at every sampled simulation frame, including Gaia.
- `runtime/data/bar_state_command_widget.jsonl`: metadata, diagnostic per-unit command callbacks and cadence.
- `runtime/data/infolog.txt`: engine log.

For longer captures, edit `runtime/data/springsettings.cfg` and set `BarProofMaxFrame` and `BarProofMaxEvents` to suitable limits. `BarProofPlaybackSpeed = 20` requests faster replay playback; simulation time remains 30 Hz. Longer capture and speed controls are provided for further validation. The completed paired proof used the default 60-second limit.

## 4. Pair states and commands

```bash
python3 scripts/join_state_commands.py \
  --states runtime/data/bar_state_frames.jsonl \
  --commands output/decoded/commands.jsonl \
  --startscript output/decoded/startscript.txt \
  --out output/paired
```

Expected counts for the identified replay and the default capture:

| Measurement | Result |
|---|---:|
| Frames per team, 0 through 1800 | 1,801 |
| Human-player observation rows | 3,602 |
| Observation rows including Gaia | 5,403 |
| Paired original command records | 36 |
| Original order packets in those pairs | 36 |
| Player/frame action groups | 19 |
| Unmatched commands within the capture | 0 |

Compare against [the frozen summary](../evidence/first_minute_pairing_summary.json). This repository has small packaging changes after the original run, including CLI setup and author metadata; it does not claim a second complete runtime execution.
