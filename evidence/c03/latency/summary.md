# C03 step 5: decision latency with the history in vLLM

Config trained_h8, 100 steady decisions per recording/phase/repeat, paced at 2 Hz, deadline 100.0 ms. Python 3.13.16, torch 2.14.0+cu130, vLLM 0.34.0, Tesla T4

## All recordings and phases

| Path | Decisions | Mean ms | p50 | p99 | Max | Misses | Observe | History | of which table / generate | Decoder | Cached prompt tokens | Mean / max prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| eager_cuda | 600 | 11.11 | 10.43 | 25.37 | 49.82 | 0 | 7.75 | 0.03 |  | 2.21 |  |  |
| eager_cpu | 600 | 7.45 | 7.16 | 14.50 | 26.73 | 0 | 5.14 | 0.01 |  | 1.67 |  |  |
| vllm_full | 600 | 71.25 | 52.14 | 532.12 | 2801.35 | 7 | 1.44 | 53.08 | 1.84 / 18.44 | 2.81 | 91% | 374 / 489 |
| vllm_stream | 600 | 23.90 | 22.43 | 28.81 | 433.45 | 2 | 3.62 | 16.88 | 1.85 / 14.35 | 2.88 | 91% | 374 / 489 |
| vllm_stream_inproc | 600 | 20.11 | 18.78 | 25.86 | 393.36 | 2 | 3.69 | 13.34 | 0.15 / 12.78 | 2.55 | 91% | 374 / 489 |
| vllm_stream_b16 | 600 | 23.06 | 22.84 | 29.59 | 34.03 | 0 | 3.67 | 15.98 | 1.84 / 13.45 | 2.89 | 98% | 374 / 489 |

## Mean / p99 response by recording and phase (ms)

| Recording / phase | eager_cuda | eager_cpu | vllm_full | vllm_stream | vllm_stream_inproc | vllm_stream_b16 |
|---|---:|---:|---:|---:|---:|---:|
| data01 / early | 9.98 / 15.92 | 6.37 / 9.30 | 163.82 / 2354.22 | 29.36 / 372.10 | 25.21 / 365.86 | 21.78 / 23.85 |
| data01 / late | 11.30 / 16.61 | 7.88 / 10.51 | 55.68 / 61.89 | 23.49 / 28.18 | 19.38 / 21.20 | 23.84 / 26.68 |
| data01 / middle | 11.08 / 16.71 | 7.40 / 10.67 | 50.68 / 57.20 | 22.41 / 24.73 | 18.46 / 20.99 | 22.74 / 31.20 |
| pinewood / early | 10.25 / 24.68 | 6.45 / 9.05 | 50.34 / 54.63 | 22.06 / 26.04 | 18.37 / 25.86 | 22.10 / 24.55 |
| pinewood / late | 11.91 / 31.06 | 8.60 / 18.67 | 54.19 / 59.83 | 23.30 / 28.07 | 19.81 / 25.07 | 23.68 / 28.85 |
| pinewood / middle | 12.14 / 40.85 | 8.01 / 22.25 | 52.78 / 59.20 | 22.77 / 30.15 | 19.45 / 27.56 | 24.22 / 32.87 |

## Startup, memory, agreement with eager_cuda

| Path | Ready s | Engine startup s | GPU used after start / end MiB | RSS incl. children MiB | Orders equal | Max hidden diff |
|---|---:|---:|---|---:|---:|---:|
| eager_cuda | 0.0 |  | 109 / 155 | 1736 | 100.0% | 0.00e+00 |
| eager_cpu | 0.0 |  | 105 / 105 | 1113 | 100.0% | 1.19e-06 |
| vllm_full | 39.53 | 25.49 | 577 / 713 | 4593 | 100.0% | 9.54e-07 |
| vllm_stream | 39.77 | 25.68 | 577 / 625 | 4516 | 100.0% | 7.15e-07 |
| vllm_stream_inproc | 25.23 | 11.29 | 473 / 475 | 2660 | 100.0% | 7.15e-07 |
| vllm_stream_b16 | 39.69 | 25.68 | 709 / 757 | 4533 | 100.0% | 9.54e-07 |
