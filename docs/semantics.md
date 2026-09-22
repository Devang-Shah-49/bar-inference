# Format and timing notes

## What is reconstructed

BAR's replay contains timed network packets. A compatible engine and the original game/map assets replay them to reconstruct simulation state. The Python decoder recovers requested unit orders from those packets; the Lua widget reads a feature subset during engine playback.

`SELECT` packets update the requested selection for a player. A following ordinary `COMMAND` uses that selection. The `AICOMMAND` and `AICOMMAND_TRACKED` families name one recipient. `AICOMMANDS` can hold multiple units and commands: ordinary mode applies each command to all requested units, while pairwise mode applies command[i] to unit[i], stopping at the shorter list.

The runtime can discard dead or unauthorized recipients, modify formation orders, or consume a setting command. The parser preserves requested recipients and raw parameters so those decisions remain auditable. The AI-named packet families also carry Lua UI orders and are not a reliable human-versus-bot indicator.

## Alignment

The verified engine runs 30 simulation frames per second. A frame packet advances the simulation; original command packets between frame packets carry the current simulation frame. Their order within that interval is recorded by `packet_index` and `command_index`.

`GameFrame` runs before that frame's main simulation update. The joiner uses a snapshot at F−1 for an original command at F. This prevents the command being included in its paired input but leaves an extra conservative delay. Multiple commands at F share that earlier input; prior commands within F are not folded into it. A training pipeline should preserve their ordered batch or explicitly include within-frame history.

Frames without one of the covered order families are not established idle labels. Other network and Lua messages can change gameplay. Current joins include positive command events only.

## Observations

The spectator widget reads all units and then filters each team's view to allied units and enemy units currently in line of sight. It includes only that team's resource totals and own-unit queues. Radar-only contacts, remembered positions, terrain/features and several other state components are omitted. Enemy property visibility needs further audit before treating the schema as a complete human observation.

The Lua serializer represents empty tables as `{}`. An empty queue may therefore appear as `{}` while a nonempty queue is an array. Consumers should normalize that field before training. Unit-definition IDs and custom command IDs are game-version dependent.

## Why callback counts differ

The first-minute run produced 36 original command records and 40 `UnitCommand` callbacks. Thirty-two originals matched callbacks. The other four were priority/factory-guard settings that exact-game gadgets applied in `AllowCommand` and then consumed. Eight additional callbacks set movement/fire states during unit creation.

This is why the final action labels come from original network packets. A `UnitCommand` callback is diagnostic: it is per unit, can include game-generated defaults, and occurs before final queue handling. Its presence alone does not prove an order was accepted or executed. `fromSynced` and `fromLua` flags do not fully identify human intent.

The decoder retains counts of unsupported Lua messages. In the full proof replay, many of those messages broadcast projected cursor positions, camera state, selection, activity or performance metrics. Their presence does not supply a complete physical keyboard/mouse recording. Some other Lua messages can affect gameplay, so they need their own schema audit.

Pinned source links are in [NOTICE.md](../NOTICE.md).
