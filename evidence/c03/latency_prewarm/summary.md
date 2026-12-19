# C03 step 5: decision latency with the history in vLLM

Config trained_h8, 100 steady decisions per recording/phase/repeat, paced at 2 Hz, deadline 100.0 ms. Python 3.13.16, torch 2.14.0+cu130, vLLM 0.34.0, Tesla T4

## All recordings and phases

| Path | Decisions | Mean ms | p50 | p99 | Max | Misses | Observe | History | of which table / generate | Decoder | Cached prompt tokens | Mean / max prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| vllm_stream | 600 | 22.99 | 22.48 | 30.59 | 39.30 | 0 | 4.08 | 15.42 | 1.80 / 12.92 | 2.96 | 91% | 374 / 489 |
| vllm_stream_inproc | 600 | 19.07 | 18.94 | 24.27 | 29.30 | 0 | 3.71 | 12.23 | 0.15 / 11.66 | 2.59 | 91% | 374 / 489 |
| vllm_stream_b16 | 600 | 23.48 | 23.15 | 32.12 | 38.74 | 0 | 3.76 | 16.16 | 1.85 / 13.61 | 3.03 | 98% | 374 / 489 |

## Mean / p99 response by recording and phase (ms)

| Recording / phase | vllm_stream | vllm_stream_inproc | vllm_stream_b16 |
|---|---:|---:|---:|
| data01 / early | 23.64 / 31.48 | 18.38 / 23.30 | 22.51 / 25.04 |
| data01 / late | 23.50 / 29.48 | 19.38 / 21.38 | 25.13 / 33.04 |
| data01 / middle | 22.71 / 30.59 | 18.81 / 22.20 | 23.45 / 32.11 |
| pinewood / early | 22.21 / 29.65 | 18.39 / 22.23 | 22.05 / 24.95 |
| pinewood / late | 23.39 / 29.12 | 19.91 / 24.53 | 24.17 / 29.67 |
| pinewood / middle | 22.48 / 29.10 | 19.53 / 27.71 | 23.57 / 32.72 |

## Startup, memory, agreement with eager_cuda

| Path | Ready s | Engine startup s | GPU used after start / end MiB | RSS incl. children MiB | Orders equal | Max hidden diff |
|---|---:|---:|---|---:|---:|---:|
| vllm_stream | 44.77 | 26.21 | 1201 / 625 | 4521 |  |  |
| vllm_stream_inproc | 29.0 | 11.32 | 475 / 475 | 2663 |  |  |
| vllm_stream_b16 | 45.61 | 25.87 | 711 / 757 | 4569 |  |  |
