# C02 BAR decision parity results

## Summary

The served path (B04 `HistoryStream`, with its KV cache) makes the same decisions as the training pass on all **1,818** compared decisions (six recorded cases, three weight sets, CPU and GPU). The largest logit difference was **4.8e-6** against a tolerance of **1e-4** set beforehand. All five deliberately broken serving paths were caught.

## Run and workload

These results come from my local machine. I will run the same command again on Google Colab and add those results here.

| Setting | Value |
|---|---|
| Hardware | RTX 4080, Intel i9-13900KF (4 threads), WSL2 |
| Software | Python 3.12, PyTorch 2.11.0+cu130, FP32, TF32 off |
| Reference | `HistoryPolicy.run` full pass over the whole episode at every decision, on CPU |
| Served | `HistoryStream` on CPU and GPU |
| Weights | Random H=8, and the reconstructed trained H=1 and H=8 from C01 |

The reference was first checked against Team B's own training pass on the 203 B04 validation orders (max difference 1.4e-6).

Each case is 40 snapshots (20 s) from the C01 recordings. A decision follows every snapshot and every recorded order.

| Case | Recording, first frame | Decisions | Recorded orders |
|---|---|---:|---:|
| Quiet opening | Great Divide, 240 | 40 | 0 |
| Construction (26 builds in one burst) | Great Divide, 2700 | 69 | 29 |
| Several orders in one frame | Great Divide, 9000 | 48 | 8 |
| Combat (up to 119 units) | Pinewood, 38070 | 51 | 11 |
| Disappearing target | Great Divide, 14715 | 50 | 10 |
| Game reset | Great Divide, 4050 then 18000 | 45 | 5 |

## Parity

Both paths get the same preceding action (the next recorded order, or the reference's greedy one) and every head's logits are compared. Sampling uses common random numbers seeded per decision, so equal distributions give equal samples on any device. Tolerances are in `scripts/c02/tolerances.json`.

| Device | Weights | Max logit diff | Max KL | Greedy / sampled orders equal | Closed-loop divergence |
|---|---|---:|---:|---:|---|
| CPU | Random H=8 | 7.7e-7 | 1.7e-13 | 100% / 100% | none |
| CPU | Trained H=1 | 2.4e-6 | 4.6e-13 | 100% / 100% | none |
| CPU | Trained H=8 | 2.9e-6 | 4.3e-13 | 100% / 100% | none |
| GPU | Random H=8 | 9.5e-7 | 2.4e-13 | 100% / 100% | none |
| GPU | Trained H=1 | 4.8e-6 | 8.1e-13 | 100% / 100% | none |
| GPU | Trained H=8 | 4.3e-6 | 7.6e-13 | 100% / 100% | none |

Unit mappings and masks were identical everywhere. The remaining differences are rounding, since the cache and the full pass add terms in a different order. Trained weights round about 5× more than random ones.

![Largest per-head logit error, trained H=8](../../evidence/c02/head_logit_errors.png)

## Negative controls

| Broken serving path | Cases failed | How it showed up |
|---|---:|---|
| Units reversed | 6/6 | Unit mapping changed |
| Padding unmasked | 6/6 | Model picked a padding slot and crashed |
| Target mask limited to own units | 4/6 | Masks changed (the other two cases have no enemies in view) |
| Sampling temperature 1.25 | 6/6 | Same-seed samples differ, logits do not |
| `reset()` ignored | 1/6 | Only the reset case |

## Per-game history

Each game served next to others must answer exactly as if served alone. This held with zero difference for three interleaved games of different lengths, a reused slot, a mid-game reset, repeated requests and an out-of-order frame (rejected without touching history). Reusing a slot without a reset differed by 0.19, so the check catches it.

A 13-unit ATTACK on unit 23513 is issued from frame 15000. The target dies (health 145, then 41, then gone). On time, B02's `check_executable` issues the order. Arriving at frame 15015, it rejects it with `target_gone`, and the stale order never enters history.

## Reference endpoint

`serve_reference.py` answers `/decision?match=<replay id>&decision=<n>` with the ordered commands, timestamps and model versions, using the reference path. Decision IDs are snapshot indices in the recording.

## Scope

- Trained weights are the C01 reconstruction because Team B has not released a checkpoint. Real checkpoints can be added as new configs.
- Only the eager FP32 stream is checked here. C03–C07 backends should be run against these fixtures.
- `check_executable` is B02's proposal, not yet agreed with Team D.

Evidence is in [evidence/c02](../../evidence/c02). The 27 MB of fixtures are rebuilt by the run, and their hashes are in `fixture_manifest.json`.
