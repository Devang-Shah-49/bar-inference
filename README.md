# hpml

## What we are trying to learn

How much history does a real-time BAR policy need, and what does that history cost us in data processing, training and inference?

We will build an imitation-learning policy from recorded Beyond All Reason matches. A useful result is a reproducible account of where longer history improves decisions, how much compute and memory it needs, and whether the resulting policy can issue useful orders on time. The first learned policy can be small. We need to understand its observations, targets and behavior well enough to trust the comparisons that follow.

Faynt provides a useful example of the whole research process: constructing a replay dataset, defining the state and action representation, comparing training choices, measuring the complete inference path, and evaluating behavior. Eric Gu's HAL gives us another implementation and a set of focused experiments to read. We will adapt their methods to BAR's changing unit population, partial visibility and event-driven commands.

## How the teams fit together

- **Team A, data:** scale the usable corpus, make state extraction comprehensive, and measure quality and alignment. Build the shared loader and document the information each player can see.
- **Team B, model and training:** choose a representation and action decoder, establish a small baseline, and study context, training cost and quality.
- **Team C, inference:** measure the full decision path, compare PyTorch execution choices, investigate vLLM, and find a useful operating point for latency and concurrent games.
- **Team D, evaluation:** connect the policy to the engine, test order semantics, and run repeatable games that show how prediction quality and runtime behavior affect play.

All four groups have started. Everyone should be able to follow one example from the original replay packet to the order submitted to the engine. Begin with SHARED-01 and a small demonstration from your own part of that path.

## The first version we should build

Start with one validated complete match and a representative 20-match release. Make a one-snapshot model learn a small set of decisions, then establish held-out baseline results. Team C can begin immediately with released action policies in C00, then use random weights for the first BAR architecture while Team D builds the control loop with a scripted policy.

Use a compact state encoder, preserve the current-unit mapping for recipient and target heads, and write down the action factorization. Expand to H=1/8/32/128 once the baseline and timing are understood. Keep observation rate, policy decision rate and the allowed response time separate. Two policy decisions per second is an initial experiment. Raw states remain at 30 Hz and command timestamps remain event-driven.

Scale the data toward 1,000 validated games and repeat the most informative model comparisons. Profile before choosing an optimization. Bring measured runs, traces and examples to the discussion, including the cases where a change does little or makes the system worse.

## What we will borrow from Faynt and HAL

Use whole-match splits, fixed validation examples, explicit counts of unique data and processed targets, and a record of sampler state. Make model shapes and action-head conditioning visible. Compare learning choices under matched exposure and measured compute budgets. Preserve optimizer and scheduler state when continuing runs.

For inference, measure input preparation, transfers, queueing, model execution, decoding and order submission. Check logits, distributions and decoded actions when changing the implementation. A cached policy may retain information beyond a freshly rebuilt rolling window. Describe the actual computation and evaluate its quality when the context changes.

The reading list distinguishes HAL's revision cited by Faynt from its later work. Its pinned O48 scaling document is a proposed study marked canceled before launch. Treat it as protocol reading. Results from Melee need their own BAR experiment before they support a claim about this project.

## Existing policies the inference team can use now

Start with Faynt 10M and its public Transformers example, then measure a short recorded-state trace. HAL's public 247M checkpoint offers a larger game-policy comparison and a maintained offline replay benchmark. SmolVLA provides a compact robotics policy with recorded LIBERO inputs. OpenVLA 7B is a larger action-token model listed in the current vLLM supported-model documentation.

Choose one checkpoint for the first native inference measurement. Add a second architecture when the input path and available GPU are understood. C00 links code, weights and sample-data sources. Keep each policy's original observation and action representation, and report backend comparisons within the same checkpoint and workload. Once Team B has a BAR policy, use the same measurement conventions for it.

## Where vLLM fits

Begin with a short compatibility study for the chosen architecture. State features, unit pointers and conditional action heads need an explicit adapter. A registered model or token/embedding path should preserve the selected policy and its action semantics. Compare the smallest working path with eager PyTorch using the same checkpoint and inputs.

If that path is sound and the implementation effort fits the course, include vLLM in the cache, graph, batching and concurrency studies. Measure the full decision latency and valid orders arriving within the deadline. Record startup cost, memory, the actual prefix reuse, and any representation changes. A precise explanation of an incompatible operation is also a useful result of the feasibility study.

## Working on an issue

Pick one accountable owner and name the teammate reviewing the result. The issue should tell you what question to answer, how to start, which comparisons matter and what evidence to bring back. Large tickets can be split into student-sized subtasks once the first implementation is understood.

Use Backlog, Ready, In progress, In review and Done. Use Blocked when a named missing input prevents the next step, and record what would unblock it. Keep the four extension studies Parked until the core comparison and resource plan justify them. Team D is part of the main project.

At the weekly meeting, show one result or inspectable example, explain what it changes in your understanding, and choose the next experiment. Close an issue when its stated question has a documented answer and another student can reproduce the key result. A measured negative or inconclusive result can be useful if its limits are explained.

## Experiment records and data

Record code commit, data and split versions, architecture, action vocabulary, seed, hardware, precision, batch, context, cadence, schedule and checkpoint. Keep large data, checkpoints and traces in agreed storage and link their manifests. Keep privileged engine audit state separate from player observations. Check that every training input precedes its target.

The repository starts from bar-replay-tools at e8b43083e90ba978c1ae11e62f1183451eb506dd. Its current measured proof covers a short paired extraction, with full replay command decoding documented separately. Treat full-match validation, model training and evaluation as work requiring new evidence.

## Scope and schedule

The main study covers data, a small baseline, context and representation comparisons, training performance, inference performance and closed-loop evaluation. Model-size scaling, demonstration selection, distillation and action chunks are extensions. The default optimizer can be AdamW; Muon is a bounded comparison once the baseline is stable. Choose feasible backends and precisions based on available hardware.

Kickoff was October 19-25. The dates below schedule the work remaining from October 29 through the final deadline on December 23, 2026. Start dates are planned work windows; the board should record actual progress as the teams report it. Finish the main experiments by December 11, the live comparisons and report draft by December 18, and use the remaining days for reproduction, corrections and the final handoff.

| Check-in | What we should have |
|---|---|
| Nov 13 | Validate the first 20-match release, agree schema v1, demonstrate the H=1 baseline, and run the scripted engine loop. Team C brings measurements from a released policy. |
| Nov 20 | Check the loader, history semantics, checkpoint resume, command decoder and serving parity together. Complete the first vLLM compatibility result. |
| Dec 4 | Release the measured corpus and finish the main history comparison. Choose one focused representation comparison and retain the runs and raw measurements. |
| Dec 11 | Finish the main experiment matrix, training profiles, serving capacity and precision comparisons. Admit extensions only when their prerequisites and compute leave room for this deadline. |
| Dec 18 | Complete matched live evaluation, inspect failures and reproduce the headline results. Bring a complete report draft and traceable figures. |
| Dec 23 | Submit the final report, code, experiment manifests and instructions for reproducing the main findings. Use the last days for corrections and packaging. |

Each issue has a planned start, a concrete checkpoint and a due date. Early fixtures and the 20-match release let other teams start before the larger study finishes. Use November 23-27 for consolidation and limited reruns, with the next main review on December 4. The four extension tickets remain Parked until their prerequisites and remaining time justify them.
