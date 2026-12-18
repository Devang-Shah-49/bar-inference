# C08 serving comparison: initial implementation

## Purpose

Find which checked inference candidate can run in the game, its history length,
and how reliably valid orders arrive on time. Compare recording-executor and
live-game timing and outcomes.

## Implemented

[`scripts/c08/recording.py`](../../scripts/c08/recording.py) reruns the C07
recording-executor timing path for the FP32 eager reference and the FP32
`cuda_graph_decoder` candidate. Its manifest records the revision, checkpoint
and trace hashes, run settings, commands, stage outcomes and durations. H=1/H=8
can be selected while keeping all other inputs matched. It automatically
aggregates pooled and per-phase/per-repeat latency, exact decoded-order
agreement, and a short report through
[`scripts/c08/summarize_recording.py`](../../scripts/c08/summarize_recording.py).
[`scripts/c08/package_candidates.py`](../../scripts/c08/package_candidates.py)
prepares hash-manifested inference artifact ZIPs for the eager, graph, and C03
vLLM candidates at both H=1 and H=8. They include the policy checkpoint/code
but are not yet launchable by Team D.

## Status

No new C08 recording-executor rerun or live game was run while preparing this
update. C06's completed recording-executor concurrency measurements are
included below; no C08 live-game latency, order-application, outcome, or
concurrency result is claimed. The scripts use the C01 reconstructed
checkpoint bundle until Team B's final model selection is confirmed. The local
runtime has CPU-only PyTorch 2.11.0, so it cannot run the matched CUDA graph
candidate; the recording comparison needs a CUDA environment such as the C07
T4 setup.

| Work | Status | Unblocker |
|---|---|---|
| Recording-executor comparison | Initial rerun driver added | Run on selected frozen candidates and retain timing outputs |
| Recording-executor summary | Mean, p50/p95/p99/max, 100 ms misses, per-repeat summaries, and action equality are generated | Run the driver on the selected checkpoints |
| Candidate artifacts | Six ZIPs built for reference, graph, and vLLM candidates at H=1/H=8 | Confirm Team B checkpoint and connect Team D factory |
| Candidate set | C07 supports FP32 eager reference and FP32 graph candidate; C07 found no faster quantized path | Confirm final Team B checkpoint and metadata |
| vLLM comparison | C03 adapter passed C02; C04 found it slower than native optimized execution | Rerun in the pinned C03 runtime and retain versioned trace |
| Batched serving candidate | C06 recommends `dynamic_w10` for recording-executor capacity; it is not yet part of the Team D game package | Bind its scheduler to the live game protocol and verify checkpoint lineage |
| Live order submission and per-game timing | TODO | Team D game runner and agreed timing fields |
| Matched game outcomes | TODO | Approved EVAL-03 game list, settings, and result protocol |
| Recording-executor concurrency | C06 complete; `dynamic_w10` supports 16 synchronized, 64 staggered, and 16 burst games at 100 ms; `serial_graphs` supports 8/8/8 | Confirm exact checkpoint identity and validate through live game path |
| Independent reproduction | TODO | Saved live result and second team member run |

## Limitations

The recording rerun stops at the executor boundary. It does not include full
engine communication or order application. C06 measured sustainable capacity
at its recording-executor boundary, but C08's live p99 latency, observation
age, game outcomes, and live sustainable concurrency remain unmeasured here.
The prepared ZIPs contain model/code assets,
but not a BAR policy adapter: Team D's available control-loop path is a
scripted fixture with a small command catalog, and the live observation to
C01 feature/action codec mapping is not established. EVAL-03's current stand-in
manifest is a draft. C06's completed concurrency results use H=8 with 394,341
parameters, but its saved run configuration omits the checkpoint hash; verify
that lineage before treating its game counts as measurements of these exact
packages. C06 uses the recording executor and pipe transport, so its timings do
not include BAR engine order application.

## C06 capacity evidence

C06 fills the multi-game capacity evidence gap at the recording-executor
boundary. On one Colab T4 with two vCPUs, FP32 H=8, greedy decoding, and a 100
ms deadline, its largest passing counts were:

| Serving path | Synchronized | Staggered | Burst |
|---|---:|---:|---:|
| `dynamic_w10` batching | 16 | 64 | 16 |
| `serial_graphs` | 8 | 8 | 8 |
| `serial_eager` | 8 | 8 | 4 |
| `vllm_serial`¹ | 4 | 16 | 2 |

¹Separate vLLM 0.34/PyTorch 2.14 runtime. C06's passing rule allows up to 1%
deadline misses pooled and 3% in any repeat; at `dynamic_w10`, p99 was 76 ms
(16 synchronized), 49 ms (64 staggered), and 104 ms (16 burst). This is a
recording-driven capacity result, not a live-match result. See the full
[C06 report](../c06/results.md) and raw
[capacity recommendations](../../evidence/c06/recommendation.csv),
[vLLM recommendations](../../evidence/c06/vllm/recommendation.csv), and
[per-request timings](../../evidence/c06/requests.csv.gz).

C08's normalized extraction is in
[c06_capacity_summary.csv](../../evidence/c08/c06_capacity_summary.csv),
regenerated by [`import_c06.py`](../../scripts/c08/import_c06.py). The C06
evidence is complete, but `run_config.json` does not include a checkpoint hash;
the C08 package manifests do. Confirm those hashes match before attributing
C06's counts to a specific packaged ZIP.

## Prepared artifacts

The H=1 and H=8 package indexes contain per-archive SHA-256 values and the
shared checkpoint identity:

- [H=1 package manifest](../../evidence/c08/packages-h1/package_manifest.json)
- [H=8 package manifest](../../evidence/c08/packages-h8/package_manifest.json)

The archives pair each checkpoint and codec bundle with the eager reference,
exact graph runtime, or C03 vLLM adapter. The checkpoints are the current C01
reconstructions; replace them if Team B selects different final weights. C06's
`dynamic_w10` scheduler remains a separate measured capacity candidate and has
not been added to these game-adapter bundles.
