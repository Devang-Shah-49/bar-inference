# C08 recording-executor comparison

History: H=8. Device: cuda:0.
Timing boundary: recording executor through serialized local orders; excludes live engine communication and order application.

## Candidate summary

| Candidate | Calls | Mean ms | p50 ms | p95 ms | p99 ms | Max ms | >100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact_fp32_cuda_graph_decoder | 1800 | 7.25 | 6.73 | 10.89 | 17.43 | 36.77 | 0 |
| reference_fp32_eager | 1800 | 8.73 | 8.18 | 12.59 | 19.96 | 43.04 | 0 |

## Action equality

See `action_agreement.csv` for frame counts and exact decoded-order agreement by recording, phase, and repeat.
