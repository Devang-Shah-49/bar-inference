# C06 BAR serving capacity results

## Summary

At the **100 ms** deadline, one Colab T4 server handles **16 games** when every game asks at the same moment, and **64 games** when requests are spread over the 500 ms tick. Both numbers use bounded dynamic batching that waits at most 10 ms. Serving one game at a time with Team B's stream handles **8** in both cases.

- All **306,401** delivered decisions equal the same game served alone. Batching every game together changed no decision (11,776 checked, largest logit difference 4.8e-7).
- Above about 16 synchronized games the limit is the host CPU, not the GPU. At 128 games, input preparation takes 132 ms per batch against 58 ms on the GPU, on Colab's 2 vCPUs.
- Recorded order bursts limit one-at-a-time serving. Team B's stream adds orders to history one at a time (about 4 ms each), so a 40-order build burst costs up to about 240 ms. The batched engine adds them in one pass and handles 32 spread-out games one at a time.
- C03's vLLM stream, also one game at a time, handles 16 spread games because bursts are cheaper. It handles no more synchronized games, so the recommendation stays.
- Keeping each game's history on the server matters. Rebuilding the last 8 snapshots for every request costs about 5× the model time, and no arm handles 4 synchronized cold games at 100 ms.

## Recommended game counts

Largest tested game count that passes, per arm, arrival pattern and deadline. An arm passes N games when, over the three repeats pooled, at most 1% of decisions miss the deadline, no repeat misses more than 3%, and every reply equals the game served alone. Every smaller N must pass too. The next tested count (2×) is where it first fails. Counts are powers of two, so the true limit is somewhere in between.

| Arm | Sync 50 | Sync 100 | Sync 200 | Spread 50 | Spread 100 | Spread 200 | Burst 50 | Burst 100 | Burst 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `serial_eager` (Team B's stream) | 2 | 8 | 8 | 8 | 8 | 8 | 2 | 4 | 8 |
| `serial_graphs` (C04 candidate) | 4 | 8 | 8 | 8 | 8 | 16 | 4 | 8 | 8 |
| `serial_batched` | 2 | 4 | 8 | 32 | 32 | 32 | 2 | 4 | 8 |
| `fixed_b8` | 8 | 16 | 32 | 1 | 1 | 1 | 4 | 8 | 16 |
| `dynamic_w2` | 4 | 16 | 32 | 32 | 64 | 64 | 4 | 8 | 16 |
| `dynamic_w10` | **8** | **16** | **32** | **64** | **64** | **64** | **4** | **16** | **32** |

Use **`dynamic_w10`**: dynamic batching, start a batch when the oldest request has waited **10 ms** or 128 requests are queued. It is never worse than the 2 ms wait and is better on synchronized arrivals at 50 ms and on bursts, because each batch collects more games. On spread-out arrivals the wait adds about 10 ms to every decision (p50 21 ms against 19 ms at 64 games).

Fixed batch 8 only works when at least 8 requests arrive together. With spread-out arrivals it holds each request until 8 have arrived, up to most of a tick, so it fails at 2 games.

At the recommended `dynamic_w10` loads (100 ms), p99 latency is 76 ms (sync, 16 games), 49 ms (spread, 64) and 104 ms (burst, 16; 1% miss, within the rule). No request was replaced.

## Run and workload

| Setting | Value |
|---|---|
| Hardware | Tesla T4, 2 vCPUs, Google Colab |
| Software | Python 3.13, PyTorch 2.11.0+cu129, FP32, TF32 off, one PyTorch CPU thread |
| Model | B04 history policy from Devang's shared bundle: H=8, 394,341 parameters, greedy decoding |
| Games | 1–128 game lanes over the two C01 recordings (Great Divide, Pinewood Derby), 4–121 units, one decision every 500 ms per game |
| History | Three of every four games come with 24 ticks of history; the rest start fresh |
| Run | 4 warm-up, 40 measured and 2 tail ticks per run (20 s measured); 3 repeats; 399 runs, about 3 hours |
| Client | Open loop on the game clock over a pipe to one server process; it keeps sending when the server is late |

Arrival patterns:

- **Synchronized:** every game asks at the start of the tick.
- **Spread:** games are spread evenly over the 500 ms tick.
- **Burst:** synchronized, and each request asks for the recorded orders of that snapshot (1–4, mean 1.1) instead of one.

Arms:

- **`serial_eager`:** B04's `HistoryStream`, one request at a time.
- **`serial_graphs`:** the same with C04's `cuda_graph_decoder`.
- **`serial_batched`:** the batched engine, one request at a time. It separates engine speed from the gain of batching games together.
- **`fixed_b8`:** batches of exactly 8, or all games when there are fewer.
- **`dynamic_w2`, `dynamic_w10`:** batches of up to 128, started when the oldest request has waited 2 or 10 ms.

Stale requests follow Team D's `latest-cancel` rule. A queued request that a newer one from the same game overtakes gets no order, but its observation still enters that game's history. A request already on the GPU is not cancelled. A reply after the deadline counts as a miss.

## Capacity curves

![p99 latency and valid decisions per second](../../evidence/c06/capacity_curves.png)

Valid decisions are delivered on time and equal to the game served alone. Peak valid decisions per second at 100 ms were about **57** (synchronized, `dynamic_w10`, 32 games) and **184** (spread, 128 games, against 256 offered). Error bars show the range over the three repeats.

## Where the time goes

`dynamic_w10`, synchronized, mean ms per request:

| Games | Batch | Transport in | Queue | Input prep | Model | Decode | Out | p50 latency |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.4 | 0.1 | 0.3 | 8.7 | 0.1 | 0.2 | 9.3 |
| 16 | 16 | 3.2 | 2.7 | 20.1 | 18.5 | 0.4 | 1.4 | 43.1 |
| 32 | 28 | 7.8 | 9.6 | 36.3 | 25.6 | 0.6 | 1.9 | 74.5 |
| 128 | 88 | 65.0 | 42.5 | 132.2 | 57.6 | 1.8 | 9.3 | 273.8 |

Input prep is B04's feature encoding and batching on the CPU, about 1–1.5 ms per game. Batching makes the GPU part cheap: 16 games take 18.5 ms against 8.7 ms for one. At high counts, transport in grows because the busy server reads new requests late. The client itself used at most 3.3% of a CPU in any run.

Serving one at a time, model time per decision is about 8 ms (eager) and 6.3 ms (graphs), matching C04's 7.98 and 6.60 ms. Synchronized games wait for each other, so 8 games already reach p99 96 ms. Spread out, the stream is limited by recorded order bursts instead. Four requests with 26–40 recorded orders take 100–240 ms each, in every repeat. That is why `serial_eager` and `serial_graphs` stop at 8 spread games while `serial_batched` reaches 32.

## History cache

Warm runs keep each game's history on the server. 87% of history tokens are reused from the cache, and each request adds its new snapshot and orders. Cold runs reset each game before every request, and the client resends the last 8 snapshots: synchronized, one repeat.

| Arm | Games | Warm p50 | Cold p50 | Cold model ms | Cold miss 100 ms |
|---|---:|---:|---:|---:|---:|
| `serial_eager` | 1 | 8.5 | 39.9 | 38.7 | 0% |
| `serial_eager` | 4 | 24.1 | 131.4 | 44.9 | 65% |
| `dynamic_w10` | 1 | 9.3 | 45.1 | 44.0 | 0% |
| `dynamic_w10` | 4 | 16.6 | 92.4 | 63.3 | 30% |
| `dynamic_w10` | 16 | 42.5 | 327.3 | 89.6 | 100% |

Cold results are checked against a cold reference, because without history the oldest snapshot's feedback orders drop out.

## Overload

Each arm got twice its spread-arrival capacity at 100 ms (at least 4 games). A quarter of those games play for 10 s, then all of them for 20 s, then a quarter again for 20 s.

| Arm | Games at peak | Miss before | Miss during | Miss after | Replaced during | Largest queue | Recovery |
|---|---:|---:|---:|---:|---:|---:|---:|
| `serial_eager` | 16 | 0% | 2.0% | 0% | 0 | 8 | immediate |
| `serial_graphs` | 16 | 0% | 1.4% | 0% | 0 | 6 | immediate |
| `serial_batched` | 64 | 2.3% | 97.7% | 15.2% | 1,880 | 63 | 3.0 s |
| `dynamic_w2` | 128 | 0% | 27.1% | 2.0% | 0 | 0 | immediate |
| `dynamic_w10` | 128 | 0.2% | 22.8% | 5.4% | 0 | 0 | 0.5 s |
| `fixed_b8` | 4 | 100% | 75.6% | 100% | 0 | 0 | none |

![Overload timeline](../../evidence/c06/overload.png)

- **One request at a time** (`serial_batched` at 64 games): the queue fills to one request per game. Older requests are replaced and their games get no order. Latency stays bounded, about 4.4 s at worst, and the queue drains 3 s after the load drops.
- **Dynamic batching** takes the whole queue at once, so the queue stays empty. Batches grow instead, and misses come in waves of a few seconds. It recovers right after the drop.
- **Later misses:** two one-off stalls of about 100 ms (at 35 s and 45 s) account for the misses after recovery. They appear in several arms at once, so they are most likely the shared VM.
- **`fixed_b8`** with one active game never fills a batch, so that game waits until the run ends.

Nothing is dropped for being late, and the queue holds at most one request per game.

## Memory

| Arm | Peak allocated, MiB | KV cache, MiB |
|---|---:|---:|
| `serial_eager` | 1.5–3.6 | 0.3 |
| `serial_graphs` | 10.7–58 (CUDA graphs) | 0.3 |
| Batched arms | 1.7–50 | 16.3 (preallocated for 128 games, 256 tokens each) |

Peaks are measured from after the previous run's memory is freed. GPU memory is not a limit at any tested count.

## vLLM

C03's vLLM stream (`vllm_serial`) ran on a separate Colab T4 in C03's environment (vLLM 0.34, PyTorch 2.14), with `serial_eager` alongside. It uses the same lanes and settings. In 116 runs, all **44,787** decisions equal the game served alone, with no errors. C03 found that the window mask holds only while each scheduler step has one game, so this arm serves one game at a time.

| Arm | Sync 50 | Sync 100 | Sync 200 | Spread 50 | Spread 100 | Spread 200 | Burst 50 | Burst 100 | Burst 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `serial_eager` (same environment) | 2 | 4 | 8 | 8 | 8 | 8 | 2 | 4 | 8 |
| `vllm_serial` | 2 | 4 | 8 | **16** | **16** | **16** | 1 | 2 | 8 |

- **A typical request is slower:** p50 about 16 ms against 9 ms. C03 measured the same fixed cost of about 12–13 ms per vLLM request. Synchronized games queue behind each other, so vLLM holds no more of them than the stream, and fewer with bursts.
- **Recorded order bursts are cheaper:** vLLM adds a 41-order burst in one pass, 65 ms against 210 ms for the stream. This is why it holds 16 spread games against 8.
- **Prefix cache:** with 2 or more games, vLLM reports 93–94% of prompt tokens from its prefix cache. With one game it reports none, and latency is unchanged, so the time is per-request overhead, not prompt compute.
- **Cold, one game:** p50 30 ms against 47 ms. Both fail at 4 synchronized games.
- **Overload** at 32 games: 91% of decisions miss during the high phase, 192 requests are replaced, the queue reaches 31, and it recovers 3 s after the drop. `serial_eager` at 16 games: 3.0% miss, recovers immediately.
- **Memory:** vLLM reserves a fixed 256 MiB KV cache.
- **Different environment:** `serial_eager` holds 4 synchronized games here against 8 in the main run. At 8 games it misses 2.4% here and 0.8% there, and model time is about 10% higher under PyTorch 2.14.

vLLM does not change the recommendation. `dynamic_w10` handles 16 synchronized and 64 spread games. To batch games in vLLM, the window mask would need to tell games apart within one scheduler step. Evidence is in [evidence/c06/vllm](../../evidence/c06/vllm).

## Scope

- One server process with one serving thread, on Colab's 2 vCPUs. More CPU cores, or moving feature encoding off the serving thread, would raise the synchronized counts. The GPU is not saturated.
- Repeats measure system noise. All repeats use the same game lanes.
- Recorded games are pieces of matches glued together. Lanes stay inside one continuous piece; crossing a join would send minutes of orders as one step.
- The cache hit rate for the native and batched engines counts reused history tokens. It is computed, not measured by a cache.
- `serial_batched` and the batched arms use a new batched implementation of the B04 stream (`capacity_model.py`). Every one of its decisions was compared with the stream.

Evidence is in [evidence/c06](../../evidence/c06). `requests.csv.gz` has every request's timings rounded to 0.1 ms; per-run settings and memory are in `capacity.csv`.
