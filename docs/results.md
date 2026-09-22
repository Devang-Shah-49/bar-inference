# Measured results

Audit date: **September 22, 2026**.

## Paired extraction

The first 60 simulation seconds of one exact-version replay yielded **3,602 human-player observations**, **36 paired original commands**, and **zero missing joins**. There were 1,801 contiguous frames per player, including frame zero, at 30 Hz. Including Gaia gives 5,403 state rows.

The match is `d2b6b16a453a0b1db4c263d5aa0bc683`, on Great Divide V1, with Recoil 2026.07.04 and BAR test-31368-8379d65. The engine reported matching replay/server and client map and game checksums. See [the pairing summary](../evidence/first_minute_pairing_summary.json) and [input provenance](../evidence/provenance.json).

An extracted example pairs player 0's frame-4 state, with 1,000 metal and 1,000 energy, to a frame-5 order for unit 20267 to build unit type 405 at approximately `[2480, 244.145, 192]`. Three actual pairs are included under `examples/`.

## Command-only decoding

The decoder processed four complete replay streams with the pinned engine version. Through their first game-over messages, they contain **24,986 command records**, **10,557 order packets**, and **3,483 simulation seconds**, or 58.05 match-minutes. Command-record rates range from **3.13 to 9.77 per second across both players**. These counts include batches and UI-generated orders.

These four are a convenience sample. State reconstruction was demonstrated only for the first minute of the one match above. The four-replay result validates broader command parsing within this version, not four complete paired trajectories. See [per-replay results](../evidence/command_sample_summary.json).

## Archive availability

The public archive API returned **92,780 normally ended, no-bot duel records** for January 1 through September 21, 2026. Four date partitions returned **723,280 public replay records overall** for that period. These are metadata counts requiring replay download and processing.

All 271 duel records from September 21 were enumerated and checked: each had two human participants, two one-player teams, no bots and one winning team. Their reported durations totaled **78.407361 match-hours**. The median duration was 13.325 minutes; 255 games lasted at least five minutes.

Queries used `computeTotalResults=true`; the default `totalResults=-1` means no count was computed. Historical counts can change with imports and deletions. Archive-wide downloadability, dependency availability and successful state extraction have not been measured. No state-pair total is inferred for the full archive.

The exact count query URLs and returned totals are in [archive_count_queries.json](../evidence/archive_count_queries.json). The pinned API implementation is linked in [NOTICE.md](../NOTICE.md).
