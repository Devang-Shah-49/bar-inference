The B04 cache specification 





C05 Semantics Summary

Status: DRAFT. Items marked TODO need confirmation or measurement. Rule of thumb: this file summarizes and points to B04. It never overrides it. If B04 and this file disagree, B04 wins; fix this file.

0. Provenance
Item	Value
B04 source commit	1cca97da573ca25f4579d8147f0a4d547f1fbadf
B04 doc path	/docs/b04
C02 fixtures commit / path	TODO
Model checkpoint	output/b04/history_w8.pt (TODO: record data version + selected step from checkpoint meta)
vLLM version / commit	TODO (pin)
Faynt reference commit	TODO
HAL reference commit	cdf84f904d322d2a8c342fe3ea75d926e10346ba
Hardware	TODO
1. Scope

Architectures covered by this study:

Architecture	Defined in B04?	Reference computation	Status
Rebuilt rolling window (exact-H recompute)	Yes (as a comparison path)	Section 4.2	
Append-only causal stream	TODO: confirm whether it exists outside B04		
Recurrent state with bounded cache	TODO: confirm whether it exists outside B04		
Windowed KV-cache stream (HistoryStream)	Yes	Section 4.3	
2. Sequence and timestep definitions (B04: "Sequence")
Episode: one player in one match, within one minute block. History never crosses train/val/test.
Token order: time order, OBS followed by the CMDs issued from that snapshot.
Timestep: one OBS plus the CMDs after it. Snapshots exist only where an order was given (event-anchored).
Window: last H timesteps, including the current one. H=1 still sees earlier orders in the same frame.
Prediction site: the token immediately before the order's CMD (its own OBS or an earlier CMD in the same frame). An order never sees its own CMD.
Max tokens in window at H=8 on val: 126.
3. Information formation
Quantity	How it is formed	B04 reference	Notes
Positions	RoPE on absolute token index within the episode; scores depend only on position differences, so eviction needs no re-rotation	"Model", "Streaming and the cache"	Padding goes after the last timestep
Timestep features	No explicit time-delta or game-time feature. Only token-kind embedding, RoPE on token index, and timestep ids used for the mask	"Model", mask	TODO: confirm with Team B that this is complete
Pooled tokens	No temporal pooling. Pooling occurs only inside a CMD vector (mean of recipient unit vectors, mean location-cell embedding)	"Model"	TODO: confirm
Unit identities	Slot index within each snapshot (K=79 in the example). Recipients and targets index into the order's own snapshot. Unit vectors come from the order's own snapshot	"Model"	TODO: does a unit keep the same slot across snapshots?
OBS vector	B01 state_token + token-kind embedding	"Model"	
CMD vector	type + option bits + mean recipient vectors + target vector + mean location-cell embedding + facing + radius (each only if the type uses it)	"Model"	
4. Reference computations
4.1 Masked full pass (training computation)
Definition: mask history_mask: query i sees key j iff j <= i, j is real (not padding), same segment, and j's timestep is within the last H of i's.
Code: bar_policy/history.py, bar_policy/history_model.py.
Role: ground truth for what was trained.
4.2 Exact-window recompute
Definition: each prediction recomputed from scratch on only the last H timesteps.
Role: reference if exactly-H semantics are required.
Effective history: exactly H timesteps.
4.3 Stream (HistoryStream)
API: observe(row), predict(sample=False), commit(targets), reset().
Cache per layer: rotated K and V [1, 2, n, 16] plus the timestep of each cached token.
Eviction rule: on observe, drop cached tokens older than H timesteps, then add the OBS token.
Effective history: up to L x H timesteps (L = layers), because cached layer-1+ keys for in-window tokens were computed while now-evicted timesteps were still visible.
Role: serves what was trained, but is an approximate policy relative to exact-H recompute (Section 6).
4.4 Other cached paths (TODO)
Faynt ring-buffer optimization: TODO (what is cached, what history is visible; B04's note says it preserves its existing cached computation).
HAL temporal KV-cache ablation: TODO (same questions).
vLLM prefix caching: TODO (Section 8).
5. Known baseline results (from B04, random weights, H=8)
Comparison	1 layer	2 layers
Stream vs masked full pass, all tokens	1.1e-6	1.2e-6
Exact-window recompute vs full pass, before first eviction	7.2e-7	4.8e-7
Exact-window recompute vs full pass, after eviction	4.8e-7	0.15

Our own re-measurements go in Section 10. Pin these numbers in a regression test.

6. Information-retained diagram (central deliverable)
[ ] Timeline of timesteps with window H marked
[ ] Layer-1 dependency span: H back
[ ] Layer-2 dependency span in the stream: up to 2H back (L x H in general)
[ ] Contrast: exact-H recompute (H back at every layer)
[ ] Mark the first eviction and what each path still "knows" about the evicted timestep

File: TODO (docs/c05/retained_info.png, plus the script that generates it)

7. Phase definitions for tests
Phase	Definition	Expected behavior (from B04)	Test name
Warm-up	Fewer than H timesteps seen	All paths agree	test_warmup_paths_agree
First eviction	First observe that drops a timestep	1 layer: agree. 2 layers: recompute diverges, stream still matches full pass	test_first_eviction_*
Repeated evictions	Many evictions, at least 2 full windows	TODO: does divergence stay bounded or grow?	test_repeated_eviction_*
Async reset	TODO: definition needed from Team B (reset mid-stream with pending prediction? reset not aligned to a minute block?)	reset() should match a fresh stream	test_async_reset_*
8. vLLM prefix-cache study (TODO)
Pinned version/commit: TODO
How custom/embedded inputs are hashed: TODO (read the code at the pinned commit)
Serialization/embedding of histories used for measurement: TODO
Hypothesis: after an eviction the earliest context changes, so reuse drops unless the encoding is shift-tolerant. Reuse requires equality of the encoded preceding context.
Measurements: hit rate per step, across warm-up / first eviction / repeated evictions / reset.
9. Metrics and procedure (C02)
Per-head distribution error: TODO (metric definition from C02)
Action disagreement: TODO (C02 definition)
Pass thresholds: TODO
Fixtures used: TODO (controlled streams, recorded games)
10. Results log
Date	Comparison	Data	Config	Result	Command	Output file
						
11. Curve labeling template

Every published curve must carry:

Context semantics (exact-H recompute / stream with L x H effective history / other)
H, layers, heads, KV heads
Cache configuration (what is cached, eviction rule)
Backend and version (PyTorch / vLLM commit)
Hardware and precision
Data (stream type, fixtures, number of windows)
12. Open questions
#	Question	Asked of	Answer	Date
1	Is the absence of a time-delta / game-time feature intended?	Team B		
2	Is there any temporal pooling beyond CMD-internal means?	Team B		
3	What exactly is an "asynchronous reset"?	Team B / lead		
4	Do units keep slot indices across snapshots?	Team B		
5	Are append-only and recurrent architectures defined outside B04?	lead		
6	New schedule (checkpoint Dec 1 / due Dec 4 have passed)?	lead		
7	H=8 equals H=1 on val; do we need a stress set where old context matters?	Team A / lead		
13. Test-to-rule map
Rule	Test	Source (existing B04 test or new)
Stream equals masked full pass	test_stream_matches_masked_full_pass	adapt from tests/test_history_model.py
Cache holds only the window	test_cache_holds_only_window	adapt from B04
Reset equals fresh stream	test_reset_matches_fresh_stream	adapt from B04
Recompute matches before first eviction	test_recompute_matches_before_first_eviction	new
2-layer recompute diverges after eviction (pins ~0.15)	test_recompute_diverges_after_eviction_2_layers	new
Order never sees its own CMD		existing B04 test
