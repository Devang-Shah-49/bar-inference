# HPML Final Project: Real-Time Inference for BAR Policies

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
>
> **Semester:** Fall 2026
>
> **Instructor:** Dr. Kaoutar El Maghraoui
>
> **Mentor:** Ali Janati Idrissi

## Team Information

- **Team ID:** 26
- **Project:** Janati_3, Team C: Inference and serving for BAR Policies 
- **Members:**
  - Devang Shah (dvs2130, GitHub: [@Devang-Shah-49](https://github.com/Devang-Shah-49)): baselines, profiling, execution optimization, quantization and experiment tracking.
  - Hasan Berk Zengin (hbz2106, GitHub: [@hbzengin](https://github.com/hbzengin)): decision parity, concurrent serving and dynamic batching.
  - Jeeho Shin (js7145, GitHub: [@JHshin6688](https://github.com/JHshin6688)): vLLM adapter, streaming inference and backend comparisons.
  - Keir Dorchen (kd2878, GitHub: [@kdorch11](https://github.com/kdorch11)): cache study, candidate packaging and replay verification.

### Contribution Statements

- **Devang Shah:** I built the native Faynt benchmark and the BAR inference harness which includes the CPU/T4 history sweep (`scripts/c00`, `scripts/c01`, `evidence/c00`, `docs/c00`, `docs/c01`, `evidence/c01`). Using perfetto, I profiled one decision trace to diagnose bottlenecks. Then implemented KV-cache slicing, tensor decoding and bucketed CUDA graphs (`scripts/c04`, `evidence/c04`, `docs/c04`) to optimize latency by ~17%. I further optimzed under the quantization ticket (`scripts/c07`, `evidence/c07`, `docs/c07`). There I compared FP32, FP16 and INT8 across eager and graph execution along with correctness validation. The selected FP32 graph path reduced H=8 mean latency by ~18.3% in comparison to its matched eager baseline. I also documented the results and reproduction steps, organized the supporting evidence and built the public Weights & Biases experiment tracking dashboard.
- **Hasan Berk Zengin:** I built the decision parity checks (scripts/c02, evidence/c02, docs/c02), which confirm that the served model makes the same decisions as the original model. All 1,818 decisions matched on CPU and T4, and the checks caught all five servers we broke on purpose. I then completed the concurrent serving study (scripts/c06, evidence/c06, docs/c06), including a server with dynamic batching. Within the 100 ms deadline, this raised capacity from 8 to 16 for synchronized games and from 8 to 64 for staggered games. I also documented the results and reproduction steps, and contributed to several parts of the paper including but not limited to Literature Review, Discussion and Conclusion.
- **Jeeho Shin:** I carried out the vLLM feasibility study (scripts/c03, evidence/c03, docs/c03), which tested whether the BAR policy can run in a general-purpose serving engine. I converted the policy’s history model to run in vLLM and added a custom attention mask for its game-snapshot window, without modifying vLLM itself. The vLLM path matched the reference on all 909 parity decisions. I then compared its latency with eager PyTorch on a T4. Even the best vLLM setup was about 1.7x slower for a single game (19.1 ms vs. 11.1 ms), mainly because of a fixed engine cost of about 12-13 ms per request. I also documented the results, limitations and reproduction steps. In addition, I created the final presentation slides and wrote the Profiling Tools and Metrics, Bottleneck Diagnosis and Hypothesis sections of the paper.
- **Keir Dorchen:** I created the complete cache study documented in docs/c05, measuring how adding a KV cache affects the model's effective context window and measuring how that change influences the model's behavior. Results of this study showed that although the effective window is changed, outputs stay safely within a small margin of the reference commands (<= 1.2e-6 absolute logit difference). I also built the reproduction of serving results in a recorded game executor, which is documented in docs/c08. Our results mostly held under this test, although it did expose difficulties involved with using the policy for a longer period of time and serving multiples games in practice. Inference time increased by several milliseconds, but remained consistently below the baseline, showing that our optimizations are indeed effective. I contributed most of the experimental results section to the project report, along with the introduction and abstract.  

## Submission Links

| Item | Link |
| --- | --- |
| Submission repository (private) | https://github.com/Devang-Shah-49/bar-inference |
| Original research repository | [Na00s/hpml, Team C branch](https://github.com/Na00s/hpml/tree/team-c/consolidated) (private, owned by our mentor) |
| Public experiment dashboard | [BAR Inference Experiments](https://forge.coreweave.com/wandb/devang16-cu/bar-policy-inference?nw=72f4f149e2z) |
| Final report | [hpml_report_Team26.pdf](deliverables/hpml_report_Team26.pdf) |
| Final presentation | [HPML_Final_Project_Team26.pptx](deliverables/HPML_Final_Project_Team26.pptx) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

## 1. Problem Statement

We optimize **inference** for a Beyond All Reason game policy on one NVIDIA T4. The server must turn game observations into commands within **100 ms**, even when several games share the GPU. Repeated CPU/GPU synchronization and small kernel launches slow individual decisions, while queueing limits concurrent games. We target lower decision latency and higher serving capacity without changing the policy's outputs.

## 2. Model and Setup

- **Model:** Frozen [B04 temporal policy](https://github.com/Na00s/hpml/blob/1cca97da573ca25f4579d8147f0a4d547f1fbadf/docs/b04/README.md#what-runs), 394,341 parameters. Two history layers, width 64, four query heads and two KV heads, followed by a conditional action decoder. Trained H=1/H=8 checkpoints, with a 128-unit cap.
- **Framework:** Python 3.13.16, PyTorch 2.11.0+cu129 and TorchAO 0.18.0 for the main precision study. vLLM 0.34.0 uses a separate PyTorch 2.14.0+cu130 environment and its own native reference. The cache and fresh replay studies use PyTorch 2.11.0+cu130.
- **Dataset:** Recorded observations and commands from Great Divide V1 and Pinewood Derby. Timing covers early, middle and late windows. Quality checks use 203 recorded validation orders per checkpoint and reset/eviction cases. [Input preparation](docs/c01/reproduce.md#setup-and-inputs) gives the pinned sources. External data retains its original terms; see [NOTICE.md](NOTICE.md).
- **Changes from the upstream implementation:** Added measurement and parity harnesses, contiguous KV views, tensor decoding, bucketed decoder CUDA graphs, a vLLM adapter, batching and precision comparisons. Model training recipes come from [Team B](https://github.com/Na00s/hpml/blob/1cca97da573ca25f4579d8147f0a4d547f1fbadf/docs/b04/README.md#what-runs).
- **Hardware:** One NVIDIA Tesla T4, 16 GB, Linux, one PyTorch CPU thread. The native precision study uses CUDA runtime 12.9 and driver 580.178.04. The capacity study ran on a Colab host with two vCPUs. C02 parity checks used four PyTorch CPU threads.
- **Run configuration:** FP32, TF32 off, greedy decoding, batch one for execution measurements. Serving offers one decision every 500 ms per game. H counts observation steps containing observation and command tokens.

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** Native FP32 eager PyTorch with the original cached history and decoder. H=8 mean decision latency was **7.92 ms**, with **19.23 ms p99**, in the paired precision study.
- **Bottleneck:** Repeated host reads and many small GPU launches. Across four matched late-game decisions, scalar reads fell from **20 to 0** and stream synchronizations from **137 to 71** with the graph path. [Profiler counts](evidence/c07/profile_counts.csv).

**Scalar-read detail (C04):** native decoder reads line up with device-to-host copies and stream waits.

![Perfetto zoom showing scalar reads, device-to-host copies and stream waits](evidence/c04/perfetto_scalar_reads.png)

**Decoder comparison (C04):** traces aligned at decoder start. The profiled CPU decoder span falls from **3.129 to 1.001 ms**.

![Perfetto comparison of eager and CUDA-graph decoder CPU and GPU tracks](evidence/c04/perfetto_decoder_comparison.png)

| Hypothesis | Optimization | Predicted effect | Measured effect | Source |
| --- | --- | --- | --- | --- |
| Cached serving must keep the training computation | Full-pass fixtures, reset checks and broken-path controls | Catch output and per-game state errors | Decisions matched; deliberately broken paths were detected | [Parity checks](docs/c02/results.md) |
| BAR's window counts timesteps, not tokens | vLLM embedding adapter and timestep-aware mask | Preserve attention and action behavior | Greedy and same-seed sampled orders matched | [vLLM adapter](docs/c03/results.md) |
| Eviction can leave older information in cached keys | Compare streaming, masked full pass and rolling recomputation | Identify equivalent cache paths | Streaming matched the full pass; strict rolling recomputation differed after eviction | [Cache study](docs/c05/results.md) |
| Host reads and small launches add delay | KV views, tensor decoding and bucketed CUDA graphs | Less indexing, fewer waits and launches | Lower latency in both paired studies | [Execution](docs/c04/results.md), [precision](docs/c07/results.md) |
| Several small requests can share GPU work | Dynamic batching with a 10 ms wait limit | More games meet the deadline | Higher synchronized and staggered capacity | [Serving study](docs/c06/results.md) |
| Lower precision may reduce memory and compute cost | FP16 autocast and INT8 PTQ | Smaller state or lower latency | Storage savings, but no latency win over FP32 graphs | [Precision study](docs/c07/results.md) |
| The selected path should retain its gain in a fresh run | Recording-executor replay and saved-order checks | Confirm speed and exact actions before packaging | Faster responses with identical orders | [Replay verification](docs/c08/results.md) |

## 4. Results Summary

Each study keeps its own baseline, inputs and environment.

**Decision latency and memory (C04/C07).** The values below use the paired H=8 precision study.

**Mean** averages all calls and is affected by slow calls. **p50** is the median: 50% of calls finish within that time.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | ---: | ---: | ---: | --- |
| Mean decision latency | 7.92 ms | 6.48 ms | 18.3% lower | [Latency CSV](evidence/c07/latency_summary.csv) |
| Latency (p50) | 7.35 ms | 6.02 ms | 18.1% lower | [Latency CSV](evidence/c07/latency_summary.csv) |
| Latency (p99) | 19.23 ms | 16.86 ms | 12.3% lower | [Latency CSV](evidence/c07/latency_summary.csv) |
| Peak allocated GPU memory | 10.86 MiB | 65.70 MiB | 54.84 MiB more | [Memory CSV](evidence/c07/memory_peaks.csv) |

**Serving capacity (C06).** H=8, serial eager versus dynamic batching with a 10 ms wait limit.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | ---: | ---: | ---: | --- |
| Synchronized capacity, 100 ms deadline | 8 games | 16 games | 2x | [Capacity CSV](evidence/c06/recommendation.csv) |
| Staggered capacity, 100 ms deadline | 8 games | 64 games | 8x | [Capacity CSV](evidence/c06/recommendation.csv) |

Capacity compares serial eager with dynamic batching. A passing count has at most 1% pooled deadline misses, at most 3% in each repeat, and identical delivered decisions. Counts were tested in powers of two. Graphs and dynamic batching were measured separately.

**Backend correctness, cache cost and replay verification (C02/C03/C05/C08).**

| Study | Main result | Source |
| --- | --- | --- |
| Native serving parity (C02) | 1,818 decisions matched across CPU/T4 and three weight sets. Max logit difference 4.8e-6, below the 1e-4 tolerance. | [Parity CSV](evidence/c02/parity_summary.csv), [negative controls](evidence/c02/controls.csv) |
| vLLM streaming adapter (C03) | 909 decisions matched, with max logit difference 5.2e-6. Warmed in-process latency was 19.07 ms versus 11.11 ms for native eager in that study. | [Parity CSV](evidence/c03/c02_vllm_stream/parity_summary.csv), [latency results](docs/c03/results.md) |
| History cost at H=8 (C05) | Stream: 3.53 ms/token and 24.0 KiB peak extra allocation. Rolling recompute: 2.87 ms/token and 62.5 KiB. Their older context differs after eviction. | [Cache sweep](evidence/c05/sweep.csv), [semantics](docs/c05/results.md) |
| Fresh recording replay (C08) | Mean response 8.73 to 7.25 ms; p99 19.96 to 17.43 ms. All 2,160 paired orders matched, including warm-up. | [Timings](evidence/c08/recording-h8/candidate_summary.csv), [order checks](evidence/c08/recording-h8/action_agreement.csv) |

C05 times the history path only. C08 includes queue wait and uses its own PyTorch build. 

**Measurement method:** Execution uses 20 warm-ups & 100 measured calls per recording/phase/path, repeated in 3 fresh processes. Each complete cell pools 1800 measured calls. Synchronized host timing includes preprocessing, transfers, model work, decoding and local JSON output. Profiles run separately. Serving uses four warm-up and 40 measured ticks, with 3 repeats and queue-inclusive response times. Study documents record the cold-cache and vLLM exceptions.

**Headline result:** *On one T4, FP32 decoder graphs cut H=8 mean decision latency by 18.3%, and a separate dynamic-batching study raised staggered capacity from 8 to 64 games with reference decisions preserved.*

## 5. Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt          # Shared pinned native BAR environment
├── NOTICE.md
├── scripts/c00/ ... c08/    # Benchmark code and environment setup
├── docs/c00/ ... c08/       # Results & reproduction documentation
├── evidence/c00/ ... c08/   # Measured tables, figures and checks
├── tests/                   # Shared model and backend checks
├── lua/                     # Replay extraction tools
└── examples/                # Replay and schema examples
└── deliverables/            # final report PDF and presentation
```

C00 covers Faynt; C01 establishes the BAR baseline; C02 checks parity; C03 adds vLLM; C04 studies execution; C05 studies caches; C06 measures serving capacity; C07 compares precision; C08 verifies and packages candidates. Each study has its own results and reproduction document under `docs/`.

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone --branch main https://github.com/Devang-Shah-49/bar-inference.git
cd bar-inference
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The root requirements combine the shared native BAR packages, CUDA pins and quantization dependency. Original study requirements remain unchanged. Faynt uses its [separate setup](docs/c00/faynt-reproduce.md).

**Requirements:** Linux, Python 3.13, Git and an NVIDIA GPU with a compatible CUDA driver. Reported main results use a T4 with 16 GB. Keep vLLM in a separate environment:

```bash
bash scripts/c04/setup.sh vllm tmp/vllm-env
```

### 6.2 Data

```bash
python scripts/c01/prepare_inputs.py --output-dir tmp/c01-inputs
```

The script retrieves pinned source/data revisions and reconstructs seed-0 checkpoints on CPU using the published training commands. It creates both traces, validation orders, matching model code and H=1/H=8 weights. No existing local ZIP is needed. Allow 6 GB for preparation, plus the environment. Reconstructed weights can vary slightly across platforms. [Input details](docs/c01/reproduce.md#setup-and-inputs), [data attribution](NOTICE.md).

### 6.3 Baseline and Optimized Runs

```bash
python scripts/c04/run_study.py \
  --inputs tmp/c01-inputs --output-dir tmp/reproduce-execution \
  --study baseline --configs trained_h8 \
  --modes native_eager cuda_graph_decoder
```

Run the separate capacity study, about 2.5 hours on T4:

```bash
python scripts/c06/run_capacity.py \
  --inputs tmp/c01-inputs --output-dir tmp/reproduce-capacity
```

Additional runs: [vLLM adapter and latency](docs/c03/reproduce.md), [cache semantics and cost](docs/c05/reproduce.md), and [replay verification and candidate packages](docs/c08/reproduce.md).

### 6.4 Evaluation

```bash
python scripts/c02/check_parity.py \
  --inputs tmp/c01-inputs --devices cpu cuda:0 --output-dir tmp/reproduce-parity
```

This compares the training-pass and served paths, including resets and eviction. The fresh replay comparison has separate [commands and environment](docs/c08/reproduce.md).

### 6.5 Profiling

```bash
for backend in eager graph; do
  python scripts/c07/case.py profile \
    --inputs tmp/c01-inputs --output "tmp/reproduce-profile-$backend" \
    --history 8 --mode fp32 --backend "$backend" \
    --trace trace_data01.json --phase late
done
```

Open the saved trace JSON in [Perfetto](https://ui.perfetto.dev/). Use unprofiled timing runs for the latency results.

### 6.6 Quickstart: Headline Result

After environment and input preparation, run the paired precision study:

```bash
python scripts/c07/study.py --inputs tmp/c01-inputs --output tmp/reproduce-precision
```

The measured full study took **2.30 hours on T4**, excluding setup and input preparation. It covers H=1/H=8, eager/graphs and seven precision recipes. It saves timings, actions, memory, profiles, summaries and a ZIP. The two unsupported dynamic-INT8 capture attempts remain recorded failures. Reproduce capacity separately with Section 6.3.

**Checkpoints:** reconstructed by Section 6.2 from the [published B04 commands](https://github.com/Na00s/hpml/blob/1cca97da573ca25f4579d8147f0a4d547f1fbadf/docs/b04/README.md#what-runs).

## 7. Experiment Tracking

- **Dashboard:** [BAR Inference Experiments](https://forge.coreweave.com/wandb/devang16-cu/bar-policy-inference).
- **Platform:** Weights & Biases.
- **Run tags:** `Baseline`, `Candidate`, `Ours` and `Failed`. Runs keep their measured settings, saved outputs and available logs.
- **Saved view:** [Baseline and optimized comparisons](https://forge.coreweave.com/wandb/devang16-cu/bar-policy-inference?nw=72f4f149e2z). The left sidebar separates baseline, execution, precision, serving,  validation, and replay verification.

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** each runtime is compared with its reference using the same weights, observations and feedback. The native/vLLM parity suite uses `atol=rtol=1e-4` for logits and a maximum KL divergence of `1e-6`. Unit mappings and masks must match exactly. Sampled checks use the same random numbers. [Check criteria](scripts/c02/tolerances.json).

Native cached serving matched **1,818/1,818 decisions**; streaming vLLM matched **909/909**. Checks cover reset, eviction, retries and separate game histories. All **306,401 delivered native serving decisions** matched each game served alone. The fresh graph/eager replay matched **2,160/2,160 orders**, including warm-up. [Native parity](evidence/c02/parity_summary.csv), [vLLM parity](evidence/c03/c02_vllm_stream/parity_summary.csv), [serving](docs/c06/results.md), [replay](evidence/c08/recording-h8/action_agreement.csv).

- **vLLM adapter:** preserved the timestep window and conditional action heads. The warmed in-process path averaged 19.07 ms per decision, versus 11.11 ms for native eager in that study. [Backend results](docs/c03/results.md).
- **Graphs:** combined KV views, tensor decoding and bucketed decoder capture. Encoder/history updates ran in eager mode. Mean decision latency fell by 18.3%, and peak allocation increased from 10.86 to 65.70 MiB.
- **Dynamic batching:** the 10 ms wait setting served 16 synchronized or 64 staggered games within the acceptance rule. CPU input preparation became the largest stage at high synchronized load. [Serving results](docs/c06/results.md).
- **Precision:** weight-only INT8 reduced serialized state by 58.5%; its H=8 graph path was 24.1% slower than FP32 graphs. History-only INT8 matched 99.58% of FP32 sampled-feedback actions. All-layer dynamic INT8 failed graph capture. [Precision results](docs/c07/results.md).
- **Cache behavior:** streaming matched the controlled masked full pass within 1.2e-6. Fresh rolling-window logits differed by up to 9.8e-3 after eviction. [Cache results](docs/c05/results.md).
- **Replay verification:** C08 replayed recorded observations at one decision per 15 game frames and saved the output orders. Both eager and graph paths had zero 100 ms deadline misses across 1,800 measured calls each. [Replay results](docs/c08/results.md).

![Latency across precision and execution paths](evidence/c07/quality_latency.png)

![Serving capacity, repeat ranges and deadline](evidence/c06/capacity_curves.png)

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude Code | Debugging and optimising harness scripts, environment setup error fixing, running small diagnostic checks, and formatting slide and report text. | Source scripts, documentation | Reviewed generated code thoroughly, checked outputs against logged experiment metrics, and reviewed slide and report formatting. |
| OpenAI Codex | Copyediting, tightening prose, and adjusting LaTeX layout, figures, and table formatting on our initial self-drafted notes. | Documentation, Final report | Checked every edit against our draft and raw result tables to ensure no numbers, interpretations, or conclusions were altered. |

## 10. License and Citation

Released under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for upstream and data attribution. External data and dependencies retain their own licenses.

```bibtex
@misc{team262026hpml,
  title  = {Real-Time Inference for BAR Policies},
  author = {Shah, Devang and Zengin, Hasan Berk and Shin, Jeeho and Dorchen, Keir},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/Devang-Shah-49/bar-inference/tree/main}
}
```

**Contact:** [Open a GitHub issue](https://github.com/Devang-Shah-49/bar-inference/issues).
