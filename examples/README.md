# Small real example

These three command records and four observation rows come from the completed first-minute proof. Numeric player/team IDs are retained; names and account/server fields are absent. The player-to-team startscript is reduced to the fields required for joining and cannot launch a game.

`state_command_pairs.jsonl` is the expected result from the README's example command. The states are intentionally sparse, so their cadence summary has gaps. The completed runtime output had no gaps; its measured summary is under `evidence/`.

These records illustrate the exported schema and conservative F−1 alignment. They are not a training corpus. The last state row supplies the capture endpoint used by the joiner's range check.
