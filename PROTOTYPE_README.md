# BAR replay tools

Tools for extracting player observations and recorded game commands from **Beyond All Reason** replays.

I built this to check whether BAR can support imitation learning from human games. The pipeline decodes the original order packets, runs the replay with a read-only state exporter, and joins each command to an earlier observation for its issuing player.

The first completed test replayed **60 simulation seconds** with the exact engine, game and map. It produced **3,602 human-player observation rows at 30 Hz** and **36 state → command pairs**, with no missing joins. Command decoding also succeeded on four complete replays, yielding **24,986 command records** across approximately 58 match-minutes. Full-match state export and archive-wide compatibility still need validation.

Author: **Ali Janati**.

## Try the included example

Python 3.10+ is sufficient; the Python tools use only the standard library.

```bash
python3 scripts/join_state_commands.py \
  --states examples/state_frames.jsonl \
  --commands examples/commands.jsonl \
  --startscript examples/player_teams.txt \
  --out output/example

python3 -m unittest discover -s tests -v
```

The example contains three real command records and the state snapshots needed to reproduce their joins. Player names and account information are absent. The expected joined records are in `examples/state_command_pairs.jsonl`.

## Extract a replay

The decoder is pinned to **Recoil 2026.07.04**. It rejects other engine versions until their protocol has been audited.

```bash
python3 scripts/parse_bar_demo.py path/to/replay.sdfz --out output/decoded
```

This writes the original startscript, decoded command packets, expanded command records and a summary. The startscript can contain player or server identifiers; keep generated output local unless you have reviewed it.

State reconstruction also requires the matching engine, game package and map. Follow [the reproducible setup](docs/reproduce.md), then run:

```bash
bash scripts/run_replay.sh runtime/engine runtime/data path/to/replay.sdfz
```

After the capture completes, join the outputs:

```bash
python3 scripts/join_state_commands.py \
  --states runtime/data/bar_state_frames.jsonl \
  --commands output/decoded/commands.jsonl \
  --startscript output/decoded/startscript.txt \
  --out output/paired
```

## What the records mean

- **Observations:** the team's metal and energy, allied and currently visible units, positions, health, construction progress, and its own units' command queues, capped at 16 entries.
- **Actions:** issuing player, requested recipient units, command ID, parameters, options and replay packet order. A negative command ID requests construction of that unit-definition ID.
- **Time:** one simulation frame is 1/30 second. Commands are event-driven and can be batched. A command recorded at frame F is paired with the issuing team's `GameFrame` snapshot at F−1.
- **Grouping:** `command_packets.jsonl` preserves original batches; `commands.jsonl` expands commands within each batch; `state_action_groups.jsonl` groups paired commands by player and frame.

An order packet can contain multiple commands or apply to multiple units. Record counts are therefore different from click counts, callback counts and independent human decisions. The AI-named network packet families also carry ordinary Lua UI orders.

## Current limits

This is a working extraction prototype. Its observations omit radar-only contacts, remembered enemy positions, terrain features and some other game information. Enemy property filtering has not yet been audited to match everything a human can see. The `GameFrame` snapshot precedes that frame's main simulation update, so F−1 is a conservative earlier observation. Same-frame action history still needs to be modeled.

The decoder covers `COMMAND`, `AICOMMAND`, `AICOMMAND_TRACKED` and `AICOMMANDS`. Other message families can contain gameplay decisions and need separate decoding. Unsupported messages must not be treated as idle labels. Requested orders can be changed, consumed or rejected by game logic. Raw keyboard/mouse labels and language instructions are not part of this dataset.

The exporter opens its output files in write mode. Preserve a capture before running it again. The joiner currently keeps state rows in memory; streaming storage is a next step for larger runs.

See [the measured results](docs/results.md), [format and timing notes](docs/semantics.md), and [source attribution](NOTICE.md). Game assets, engine binaries and replay files are obtained separately.

## Next steps

1. Validate full matches across maps, factions and supported game versions, including replay checksums, joins and command coverage.
2. Audit player visibility, add radar and observation memory, and finish the action schema.
3. Build a versioned dataset with entire matches held out for evaluation, then train and execute a command-prediction baseline.
4. Add language annotations and instruction-conditioned evaluation once the gameplay baseline is reliable.

## License

The original tools and documentation in this repository are released under [MIT](LICENSE). BAR, Recoil, maps and third-party replay content retain their own rights and licenses; the repository license does not grant rights to those external materials.
