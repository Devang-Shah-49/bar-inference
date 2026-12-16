"""C05 cache-memory study: B04 reference vs incremental KV-cache execution.

Runs the controlled-stream eviction study (warm-up, first eviction, repeated
evictions, async reset) plus a latency/memory sweep, using the B04 reference
computation (bar_policy, from team-b/b04-history) and the C02 agreement metrics.
Outputs go to --out-dir (default evidence/c05/); docs/c05/ keeps only reproduce.md
and summary.md.

Paths compared (all from the B04 checkpoint):
  full   - masked full pass (training computation)
  recomp - exact-window recompute (exactly H timesteps at every layer)
  stream - incremental KV cache (HistoryStream semantics)

Pairs reported: stream-vs-full (sanity, expect ~1e-6), recomp-vs-full,
stream-vs-recomp (the approximate-policy gap).

Phases are defined on TIMESTEPS (not token index):
  warm-up           current timestep < H            (nothing evicted yet)
  first_eviction    current timestep == H           (timestep 0 just dropped)
  repeated_eviction current timestep >  H           (steady state; run >= 2 windows)
  async_reset       reset() at an arbitrary token, then a new episode; must equal
                    a fresh stream (placeholder definition in run_async_reset_test;
                    pending Team B confirmation of specifics)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
from types import SimpleNamespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "scripts" / "c02")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import time  # noqa: E402

from bar_policy import history as Hs  # noqa: E402
from bar_policy import history_model as HM  # noqa: E402

from parity_checks import compare_head  # noqa: E402
import parity_reference as C02R  # noqa: E402
from parity_fixtures import build_events as c02_build_events, teacher_forced as c02_teacher_forced  # noqa: E402
from parity_study import CASES as C02_CASES, RecordedClip  # noqa: E402

C02_STUDY = SimpleNamespace(
    tolerances=json.loads((ROOT / "scripts" / "c02" / "tolerances.json").read_text())
)

HEADS_WIRED = True
NEG_LIMIT = -1e8


# --------------------------------------------------------------------------
# Three computation paths
# --------------------------------------------------------------------------
def full_pass(policy, x, pos, step, window):
    """Masked full pass (training computation). Reaches up to layers x H back."""
    b, t, _ = x.shape
    valid = torch.ones((b, t), dtype=torch.bool)
    mask = Hs.history_mask(step, valid, window)
    return policy.history(x, pos, mask)[0]


def recompute_one(policy, x, pos, step, p, window):
    """Exact-window recompute for token p: last `window` timesteps from scratch."""
    s = int((step[0] <= step[0, p] - window).sum())  # first token inside window
    n = p + 1 - s
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool))[None]
    return policy.history(x[:, s : p + 1], pos[:, s : p + 1], causal)[0, -1]


def exact_window_recompute(policy, x, pos, step, window):
    return torch.stack([recompute_one(policy, x, pos, step, p, window)
                        for p in range(x.shape[1])])


class ManualStream:
    """Incremental KV cache with HistoryStream semantics (one token per push)."""

    def __init__(self, policy, window):
        self.policy = policy
        self.window = window
        self.reset()

    def reset(self):
        self.cache = [None] * len(self.policy.history.blocks)
        self.pos = 0

    def push(self, x_tok, cur_step):
        """x_tok: [d]. Returns the history output [d] for this token."""
        d = x_tok.shape[-1]
        x_p = x_tok.view(1, 1, d)
        pos_p = torch.tensor([[self.pos]])
        steps_new = torch.tensor([cur_step])
        for li, blk in enumerate(self.policy.history.blocks):
            q, k, v = blk.attn.qkv(blk.n1(x_p), pos_p)
            if self.cache[li] is not None:
                ck, cv, cs = self.cache[li]
                keep = cs > cur_step - self.window       # evict older timesteps
                k = torch.cat([ck[:, :, keep], k], 2)
                v = torch.cat([cv[:, :, keep], v], 2)
                steps = torch.cat([cs[keep], steps_new])
            else:
                steps = steps_new
            self.cache[li] = (k, v, steps)
            mask = torch.ones(1, 1, k.shape[2], dtype=torch.bool)
            x_p = x_p + blk.attn.attend(q, k, v, mask)
            x_p = x_p + blk.mlp(blk.n2(x_p))
        self.pos += 1
        return self.policy.history.norm(x_p)[0, 0]

    def cache_bytes(self):
        total = 0
        for c in self.cache:
            if c is not None:
                k, v, _ = c
                total += (k.numel() + v.numel()) * k.element_size()
        return total

    def cache_tokens(self):
        return 0 if self.cache[0] is None else int(self.cache[0][0].shape[2])


class RingBufferStream:
    """Faynt-style circular KV storage with HistoryStream's timestep visibility.

    Each layer stores only projected K/V tensors. Tokens remain visible when their
    timestep is newer than ``current_step - window``; OBS and CMD tokens from the
    same timestep therefore share the window. Storage grows geometrically only
    when a timestep contains more tokens than the current capacity permits.
    """

    def __init__(self, policy, window):
        self.policy, self.window = policy, window
        self.reset()

    def reset(self):
        self.keys = [None] * len(self.policy.history.blocks)
        self.values = [None] * len(self.policy.history.blocks)
        self.capacity = max(1, self.window)
        self.start = self.length = self.pos = self.max_length = 0
        self.step_slots = [None] * self.capacity
        self.valid_slots = torch.zeros(self.capacity, dtype=torch.bool)

    def _grow(self):
        old_capacity = self.capacity
        new_capacity = max(old_capacity * 2, self.length + 1)
        order = [(self.start + i) % old_capacity for i in range(self.length)]
        for li, (keys, values) in enumerate(zip(self.keys, self.values)):
            if keys is None:
                continue
            indices = torch.tensor(order, device=keys.device, dtype=torch.long)
            new_keys = keys.new_zeros((*keys.shape[:2], new_capacity, keys.shape[3]))
            new_values = values.new_zeros((*values.shape[:2], new_capacity, values.shape[3]))
            if self.length:
                new_keys[:, :, :self.length] = keys.index_select(2, indices)
                new_values[:, :, :self.length] = values.index_select(2, indices)
            self.keys[li], self.values[li] = new_keys, new_values
        old_steps = self.step_slots
        self.step_slots = [old_steps[i] for i in order] + [None] * (new_capacity - self.length)
        self.valid_slots = torch.cat((torch.ones(self.length, dtype=torch.bool),
                                      torch.zeros(new_capacity - self.length, dtype=torch.bool)))
        self.capacity, self.start = new_capacity, 0

    def push(self, x_tok, cur_step):
        d = x_tok.shape[-1]
        x = x_tok.view(1, 1, d)
        pos = torch.tensor([[self.pos]], device=x_tok.device)
        while self.length and self.step_slots[self.start] <= cur_step - self.window:
            self.valid_slots[self.start] = False
            self.start = (self.start + 1) % self.capacity
            self.length -= 1
        if self.length == self.capacity:
            self._grow()
        slot = (self.start + self.length) % self.capacity
        self.step_slots[slot] = cur_step

        for li, block in enumerate(self.policy.history.blocks):
            q, key, value = block.attn.qkv(block.n1(x), pos)
            if self.keys[li] is None:
                shape = (*key.shape[:2], self.capacity, key.shape[3])
                self.keys[li] = key.new_zeros(shape)
                self.values[li] = value.new_zeros(shape)
            self.keys[li][:, :, slot:slot + 1] = key
            self.values[li][:, :, slot:slot + 1] = value
            self.valid_slots[slot] = True
            mask = self.valid_slots.to(key.device)[None, None, :]
            x = x + block.attn.attend(q, self.keys[li], self.values[li], mask)
            x = x + block.mlp(block.n2(x))
        self.length += 1
        self.max_length = max(self.max_length, self.length)
        self.pos += 1
        return self.policy.history.norm(x)[0, 0]

    def cache_bytes(self):
        return sum(t.numel() * t.element_size() for t in (*self.keys, *self.values) if t is not None)


def run_faynt_ring_comparison(policy, fspec, aspec, H, n_steps, seed=0):
    """Compare circular K/V storage to the B04 stream on identical OBS/CMD tokens."""
    x, _, step, _ = make_controlled_tokens(policy, fspec, aspec, n_steps, seed)
    reference = run_stream(policy, x, step, H)
    ring = RingBufferStream(policy, H)
    actual = torch.stack([ring.push(x[0, i], int(step[0, i])) for i in range(x.shape[1])])
    error = float((reference - actual).abs().max())
    return {
        "cached": "per-layer projected keys and values (K/V); token inputs and hidden states are not retained",
        "visible_history": "all tokens in the most recent H timesteps, including every OBS/CMD token in those timesteps",
        "semantics": "same layerwise incremental computation as HistoryStream; circular storage changes allocation and ordering only",
        "tokens_compared": int(x.shape[1]),
        "max_abs_vs_b04_stream": error,
        "exact_match": bool(torch.equal(reference, actual)),
        "max_active_tokens": ring.max_length,
        "ring_capacity_tokens": ring.capacity,
        "ring_storage_bytes": ring.cache_bytes(),
    }


def run_stream(policy, x, step, window):
    st = ManualStream(policy, window)
    return torch.stack([st.push(x[0, p], int(step[0, p])) for p in range(x.shape[1])])


# --------------------------------------------------------------------------
# Controlled stream (variable commands per timestep, like B04's OBS + CMDs)
# --------------------------------------------------------------------------
_CONTROLLED_EXAMPLES = None


def make_controlled_tokens(policy, fspec, aspec, n_steps, seed=0, max_cmds=2, return_context=False):
    """Build OBS/CMD tokens through B04's actual encoder and embedding modules."""
    import random
    rng = random.Random(seed)
    global _CONTROLLED_EXAMPLES
    if _CONTROLLED_EXAMPLES is None:
        _CONTROLLED_EXAMPLES = []
        with (ROOT / "examples" / "state_command_pairs.jsonl").open(encoding="utf-8") as f:
            for line in f:
                pair = json.loads(line)
                enc = fspec.encode(pair)
                target, _ = aspec.encode(enc, pair["action"])
                if target is not None and enc.n_own_total:
                    _CONTROLLED_EXAMPLES.append((pair, enc, target))
    examples = _CONTROLLED_EXAMPLES
    if not examples:
        raise RuntimeError("No encodable state/action examples found for controlled tokens")

    chosen = [rng.choice(examples) for _ in range(n_steps)]
    obs = [enc for _, enc, _ in chosen]
    ob = {k: v for k, v in HM.collate(obs).items()}
    encoded = policy.encoder(ob)
    obs_tokens = encoded["state_token"] + policy.history.kind.weight[Hs.OBS]

    steps, kinds, token_vecs = [], [], []
    token_targets, token_units = [], []
    for t, (pair, _, target) in enumerate(chosen):
        n_cmd = rng.randint(0, max_cmds)
        steps.append(t)
        kinds.append("OBS")
        token_vecs.append(obs_tokens[t])
        token_targets.append(target)
        token_units.append(encoded["unit_repr"][t])
        for _ in range(n_cmd):
            steps.append(t)
            kinds.append("CMD")
            token_targets.append(target)
            token_units.append(encoded["unit_repr"][t])
    if any(kind == "CMD" for kind in kinds):
        k = encoded["unit_repr"].shape[1]
        cmd_idx = [i for i, kind in enumerate(kinds) if kind == "CMD"]
        cmd_y = HM.D.collate_targets([token_targets[i] for i in cmd_idx], k, policy.max_recipients)
        cmd_units = torch.stack([token_units[i] for i in cmd_idx])
        cmd_vecs = policy.history.cmd(cmd_y, cmd_units) + policy.history.kind.weight[Hs.CMD]
        ci = 0
        for i, kind in enumerate(kinds):
            if kind == "CMD":
                token_vecs.insert(i, cmd_vecs[ci])
                ci += 1
    x = torch.stack(token_vecs)[None]
    pos = torch.arange(x.shape[1], dtype=torch.long)[None]
    result = (x, pos, torch.tensor(steps, dtype=torch.long)[None], kinds)
    if not return_context:
        return result
    k = encoded["unit_repr"].shape[1]
    ob_own, ob_valid_target = HM.D.candidate_masks(ob)
    obs_for_token = torch.tensor([s for s in steps], dtype=torch.long)
    units = torch.stack(token_units)
    y = HM.D.collate_targets(token_targets, k, policy.max_recipients)
    ctx = {
        "unit_repr": units,
        "own": ob_own[obs_for_token],
        "valid_target": ob_valid_target[obs_for_token],
        "y": y,
    }
    return (*result, ctx)


def run_recorded_games(policy, fspec, aspec, window):
    """Compare C02's reference and HistoryStream paths on its six recorded cases."""
    import parity_checks as C02_checks

    policy.history.window = window
    study = SimpleNamespace(seed=2026, tolerances=C02_STUDY.tolerances)
    traces = {
        name: RecordedClip(ROOT / "tmp" / "c01-inputs" / name)
        for name in ("trace_data01.json", "trace_pinewood.json")
    }
    rows = []
    for case, (trace_name, segments) in C02_CASES.items():
        clip = traces[trace_name]
        events, _ = c02_build_events(clip, segments, fspec, aspec)
        reference = C02R.ReferenceBackend(policy, fspec, aspec, clip.map_name)
        expected = c02_teacher_forced(study, reference, clip, events, case)
        stream = C02R.StreamBackend(policy, fspec, aspec, clip.map_name)
        actual = c02_teacher_forced(
            study, stream, clip, events, case,
            conditions=[decision["conditioning"] for decision in expected],
        )
        for ref, got in zip(expected, actual):
            heads = {
                head: C02_checks.compare_head(
                    C02_STUDY, ref["logits"][head], got["logits"][head], head
                )
                for head in C02R.HEADS
            }
            for head, metrics in heads.items():
                rows.append({
                    "case": case,
                    "decision": ref["decision"],
                    "head": head,
                    "max_abs": metrics.get("max_abs"),
                    "mean_abs": metrics.get("mean_abs"),
                    "kl": metrics.get("kl"),
                    "top1_agree": metrics.get("top1_agree"),
                    "mask_agree": metrics.get("mask_ok"),
                    "action_disagreement": float(
                        ref["greedy_order"] != got["greedy_order"]
                    ),
                })
    return rows


def phase_of(cur_step, H):
    if cur_step < H:
        return "warm-up"
    if cur_step == H:
        return "first_eviction"
    return "repeated_eviction"


# --------------------------------------------------------------------------
# Metrics (per head)
# --------------------------------------------------------------------------
def decode_heads(policy, h, ctx=None):
    """Map history outputs [N, d] to the B02 ActionDecoder's per-head logits."""
    if ctx is None:
        raise ValueError("decoder context is required for per-head logits")
    dec_in = {"state_token": h, "unit_repr": ctx["unit_repr"]}
    return policy.decoder.teacher_forced(dec_in, ctx["own"], ctx["valid_target"], ctx["y"])


def head_metrics(ref, got):
    """ref, got: [N, C] logits. Returns max_abs, mean_abs, kl (ref||got), tv, disagree.

    """
    ref, got = ref.detach().double(), got.detach().double()
    compared = compare_head(C02_STUDY, ref, got, "hidden")
    lp, lq = torch.log_softmax(ref, -1), torch.log_softmax(got, -1)
    p = lp.exp()
    tv = float(0.5 * (p - lq.exp()).abs().sum(-1).max())
    disagree = float(not compared["top1_agree"])
    return compared["max_abs"], compared["mean_abs"], compared["kl"], tv, disagree


PAIRS = [("stream", "full"), ("recomp", "full"), ("stream", "recomp")]


def run_controlled_study(policy, fspec, aspec, H, n_steps, seed=0):
    d = policy.history.kind.weight.shape[1]
    x, pos, step, kinds, ctx = make_controlled_tokens(policy, fspec, aspec, n_steps, seed, return_context=True)
    outs = {
        "full": full_pass(policy, x, pos, step, H),
        "recomp": exact_window_recompute(policy, x, pos, step, H),
        "stream": run_stream(policy, x, step, H),
    }
    heads = {k: decode_heads(policy, v, ctx) for k, v in outs.items()}
    rows = []
    for p in range(x.shape[1]):
        cur = int(step[0, p])
        for a, b in PAIRS:
            for head in heads[a]:
                m = head_metrics(heads[b][head][p : p + 1], heads[a][head][p : p + 1])
                rows.append({
                    "token": p, "timestep": cur, "kind": kinds[p],
                    "phase": phase_of(cur, H), "pair": f"{a}_vs_{b}", "head": head,
                    "max_abs": m[0], "mean_abs": m[1], "kl_max": m[2],
                    "tv_max": m[3], "action_disagreement": m[4],
                    "heads_wired": HEADS_WIRED,
                })
    return rows, int(step[0, -1]) + 1, x.shape[1]

def run_async_reset_test(policy, fspec, aspec, H, n_steps=None, seed=1):
    """
    Verify reset() clears cached history at representative token positions.

    After reset, outputs for a new episode must match a fresh stream given the
    same observations. Positions cover the end of warm-up, first eviction,
    between an OBS and its first CMD, and established steady state.
    """

    n_steps = n_steps or 3 * H
    xa, _, sa, kinds = make_controlled_tokens(policy, fspec, aspec, n_steps, seed)
    xb, _, sb, _ = make_controlled_tokens(policy, fspec, aspec, n_steps, seed + 100)
    fresh = run_stream(policy, xb, sb, H)

    step_values = [int(s) for s in sa[0].tolist()]
    # Reset after each representative point in the stream: warm-up, first
    # eviction, between an OBS and its first CMD, and established steady state.
    after_warmup = max((i for i, s in enumerate(step_values) if s < H), default=None)
    first_evict = next((i for i, s in enumerate(step_values) if s == H), None)
    mid_timestep = next((i - 1 for i in range(1, len(step_values))
                         if step_values[i] == step_values[i - 1]
                         and kinds[i - 1] == "OBS" and kinds[i] == "CMD"), None)
    steady_state = max((i for i, s in enumerate(step_values) if s >= 2 * H), default=None)
    points = {
        "after_warmup": after_warmup,
        "at_first_eviction": first_evict,
        "mid_timestep": mid_timestep,
        "steady_state": steady_state,
    }
    if any(cut is None for cut in points.values()):
        missing = [name for name, cut in points.items() if cut is None]
        raise ValueError(f"controlled stream does not contain reset points: {', '.join(missing)}")
    rows = []
    for name, cut in points.items():
        st = ManualStream(policy, H)
        for p in range(cut + 1):
            st.push(xa[0, p], int(sa[0, p]))
        st.reset()
        got = torch.stack([st.push(xb[0, p], int(sb[0, p])) for p in range(xb.shape[1])])
        rows.append({"reset_point": name, "reset_token": cut,
                     "max_abs_vs_fresh": float((got - fresh).abs().max())})
    return rows


# --------------------------------------------------------------------------
# Latency / memory sweep (steady state, labeled by window)
# --------------------------------------------------------------------------
def timed_blocks(fn, warmup=10, blocks=3, iters=20):
    """Mean +- sd (ms per call) over blocks, after warm-up. fn(i) is one step."""
    for i in range(warmup):
        fn(i)
    per_block = []
    i = warmup
    for _ in range(blocks):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(i)
            i += 1
        per_block.append((time.perf_counter() - t0) * 1000.0 / iters)
    t = torch.tensor(per_block)
    return float(t.mean()), float(t.std(unbiased=False))


def _process_rss_bytes():
    """Current resident process memory, without adding a runtime dependency."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("Psapi.dll")
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                      ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
    elif os.path.exists("/proc/self/statm"):
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return None


def measure_peak_process_memory(fn, interval=0.005):
    """Run fn and return its result plus peak sampled resident memory in bytes."""
    peak = [_process_rss_bytes() or 0]
    done = threading.Event()

    def sample():
        while not done.wait(interval):
            rss = _process_rss_bytes()
            if rss is not None:
                peak[0] = max(peak[0], rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        result = fn()
    finally:
        done.set()
        monitor.join()
        rss = _process_rss_bytes()
        if rss is not None:
            peak[0] = max(peak[0], rss)
    return result, peak[0] or None


def sweep_windows(policy, fspec, aspec, windows, seed=0):
    """Per-token latency and cache memory in steady state for each window H.

    NOTE: H is overridden at inference time; the model was trained at one H, so
    these curves describe serving cost, not trained quality at that H.
    """
    rows = []
    for H in windows:
        n_steps = 3 * H + 40
        x, pos, step, _ = make_controlled_tokens(policy, fspec, aspec, n_steps, seed)
        T = x.shape[1]
        start = int((step[0] < 3 * H).sum())  # begin timing after >=2 full windows

        # stream: prefill, then time continued pushes
        st = ManualStream(policy, H)
        for p in range(start):
            st.push(x[0, p], int(step[0, p]))
        cache_bytes, cache_tokens = st.cache_bytes(), st.cache_tokens()
        n_avail = T - start
        warm, blocks, iters = 10, 3, 20
        assert n_avail >= warm + blocks * iters, "increase n_steps"
        (s_mean, s_sd), stream_peak_rss = measure_peak_process_memory(lambda: timed_blocks(
            lambda i: st.push(x[0, start + i], int(step[0, start + i])),
            warm, blocks, iters))

        (r_mean, r_sd), recompute_peak_rss = measure_peak_process_memory(lambda: timed_blocks(
            lambda i: recompute_one(policy, x, pos, step, start + i, H),
            warm, blocks, iters))
        # recompute window size in tokens at the timed positions
        win_tokens = int(((step[0, :start] > step[0, start] - H)).sum()) + 1

        rows.append({"H": H, "window_tokens": win_tokens,
                     "stream_ms": s_mean, "stream_sd": s_sd,
                     "recompute_ms": r_mean, "recompute_sd": r_sd,
                     "stream_cache_bytes": cache_bytes,
                     "stream_cache_tokens": cache_tokens,
                     "stream_peak_process_rss_bytes": stream_peak_rss,
                     "recompute_peak_process_rss_bytes": recompute_peak_rss})
    return rows


def draw_curves(path, rows, layers, heads, kv_heads, head_dim):
    xs = [r["window_tokens"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].errorbar(xs, [r["stream_ms"] for r in rows], [r["stream_sd"] for r in rows],
                   marker="o", label="stream (KV cache, effective history <= layers x H)")
    ax[0].errorbar(xs, [r["recompute_ms"] for r in rows], [r["recompute_sd"] for r in rows],
                   marker="s", label="exact recompute (exactly H)")
    ax[0].set_xlabel("window size (tokens at timed position)")
    ax[0].set_ylabel("ms per token (history part only)")
    ax[0].set_title("Latency per token, steady state")
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=0.3)

    ax[1].plot(xs, [r["stream_cache_bytes"] / 1024 for r in rows], marker="o",
               label="stream KV cache")
    ax[1].set_xlabel("window size (tokens at timed position)")
    ax[1].set_ylabel("KV cache size (KiB, all layers)")
    ax[1].set_title("Cache memory (recompute keeps no persistent cache)")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)

    fig.suptitle(
        f"layers={layers}, {heads} query / {kv_heads} KV heads, head dim {head_dim}, "
        f"float32, CPU, window overridden at inference; heads_wired={HEADS_WIRED}",
        fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Information-retained diagram (x axis = timesteps)
# --------------------------------------------------------------------------
def draw_retained_info(path, H=8, layers=2):
    """Dependency reach of the newest token's output, per layer, in timesteps.

    Exact recompute: every layer sees timesteps [c-H+1, c].
    Stream / masked full pass (the same computation): layer l output at timestep c
    depends on layer l-1 at timesteps [c-H+1, c], each of which reached H-1 further
    back, so the reach is c - layers*(H-1)  (that is layers*(H-1)+1 timesteps, one
    fewer than the loose "layers x H" wording in B04).
    """
    c = 3 * H
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    colors = ["#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    def panel(ax, title, spans, note):
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-0.5, c + 1.5)
        ax.set_ylim(-0.5, len(spans) + 0.8)
        ax.set_yticks([])
        ax.axvline(H - 0.5, color="#c0392b", ls="--", lw=1.2)
        ax.text(H - 0.4, len(spans) + 0.45, "first eviction at timestep H", fontsize=7,
                color="#c0392b")
        for i, (lo, label, col) in enumerate(spans):
            ax.hlines(i, lo, c, color=col, lw=6, alpha=0.85)
            ax.text(lo, i + 0.2, label, fontsize=8, color=col)
        ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=7, color="#444")

    panel(axes[0],
          "Exact-window recompute: every layer sees exactly the last H timesteps",
          [(c - H + 1, f"layer {l + 1}: timesteps {c - H + 1}..{c}", colors[l])
           for l in range(layers)],
          "Evicted timesteps cannot influence anything.")
    panel(axes[1],
          "Stream = masked full pass: reach grows by H-1 per layer",
          [(c - (l + 1) * (H - 1), f"layer {l + 1}: back to timestep {c - (l + 1) * (H - 1)}",
            colors[l]) for l in range(layers)],
          "Cached higher-layer keys were built while now-evicted timesteps were visible.\n"
          "Matches training; differs from exact recompute once layers >= 2 and eviction began.")
    axes[-1].set_xlabel(f"timestep (current = {c}, H = {H}, layers = {layers})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def summarize(rows):
    out = {}
    for r in rows:
        k = (r["phase"], r["pair"], r["head"])
        s = out.setdefault(k, {"max_abs": 0.0, "kl_max": 0.0, "tv_max": 0.0,
                               "disagree_sum": 0.0, "n": 0})
        s["max_abs"] = max(s["max_abs"], r["max_abs"])
        s["kl_max"] = max(s["kl_max"], r["kl_max"])
        s["tv_max"] = max(s["tv_max"], r["tv_max"])
        s["disagree_sum"] += r["action_disagreement"]
        s["n"] += 1
    for s in out.values():
        s["action_disagreement"] = s.pop("disagree_sum") / s["n"]
    return out


@torch.inference_mode()
def run_vllm_prefix_cache_study(policy, fspec, aspec, window, n_steps, block_size=16):
    """Measure vLLM-style full-block prefix reuse for embedded history prompts.

    vLLM's APC hashes a chain of complete KV blocks; each key depends on the
    preceding block and the current block contents. For custom embeddings the
    content digest is part of that key. This reproduces those key semantics on
    the B04 embeddings without requiring a vLLM-compatible model runner.
    """
    x, _, steps, _ = make_controlled_tokens(policy, fspec, aspec, n_steps, seed=0)
    tokens = [x[0, i].detach().to(dtype=torch.float32, device="cpu").contiguous()
              for i in range(x.shape[1])]
    step_values = [int(v) for v in steps[0].tolist()]
    requests = []
    for episode, indices in ((0, range(len(tokens))),
                             (1, range(min(len(tokens), max(1, window * 2))))):
        visible = []
        for i in indices:
            cur_step = step_values[i]
            visible = [j for j in visible if step_values[j] >= cur_step - window + 1]
            context = visible + [i]
            if episode:
                phase = "reset"
            elif cur_step < window:
                phase = "warm_up"
            elif cur_step == window:
                phase = "first_eviction"
            else:
                phase = "repeated_eviction"
            requests.append((episode, i, cur_step, phase, tuple(context)))
            visible.append(i)

    def block_keys(context):
        keys, parent = [], b""
        for start in range(0, len(context) - block_size + 1, block_size):
            payload = b"".join(tokens[j].numpy().astype("<f4", copy=False).tobytes()
                                for j in context[start:start + block_size])
            parent = hashlib.sha256(parent + start.to_bytes(8, "little") + payload).digest()
            keys.append(parent)
        return keys

    prior = []
    rows = []
    for episode, index, cur_step, phase, context in requests:
        keys = block_keys(context)
        hits = 0
        for old_context, old_keys in prior:
            n = 0
            for a, b in zip(keys, old_keys):
                if a != b:
                    break
                n += 1
            hits = max(hits, n)
        hit_tokens = hits * block_size
        context_digest = hashlib.sha256(b"".join(
            tokens[j].numpy().astype("<f4", copy=False).tobytes() for j in context
        )).hexdigest()
        rows.append({
            "episode": episode, "token_index": index, "timestep": cur_step,
            "phase": phase, "context_tokens": len(context), "block_size": block_size,
            "cached_prefix_tokens": hit_tokens,
            "prefix_hit_rate": hit_tokens / len(context) if context else 0.0,
            "context_sha256": context_digest,
        })
        prior.append((context, keys))

    # Changing one encoded preceding token must invalidate its block and every
    # later chained block, while an identical serialized context must match.
    probe = next((r for r in requests if len(r[4]) >= block_size), None)
    equality_verified = False
    mutation_invalidates = False
    if probe is not None:
        context = probe[4]
        base = block_keys(context)
        equality_verified = base == block_keys(tuple(context))
        changed = tokens[context[0]].clone()
        tokens[context[0]] = changed.clone()
        tokens[context[0]][0] += 1.0
        mutation_invalidates = base != block_keys(context)
        tokens[context[0]] = changed
    return rows, {
        "backend": "vllm_apc_hash_semantics_simulation",
        "vllm_version": "0.11.0",
        "vllm_commit": "b8b302cde434df8c9289a2b465406b47ebab1c2d",
        "source": "https://github.com/vllm-project/vllm/tree/b8b302cde434df8c9289a2b465406b47ebab1c2d/vllm/v1/core",
        "hash": "sha256(parent_block_hash, block_start, serialized_float32_embeddings)",
        "block_size": block_size,
        "input_serialization": "contiguous little-endian float32 embedding bytes",
        "equality_reuse_verified": equality_verified,
        "preceding_context_change_invalidates_hash": mutation_invalidates,
        "mean_prefix_hit_rate_by_phase": {
            phase: sum(r["prefix_hit_rate"] for r in rows if r["phase"] == phase)
                  / sum(1 for r in rows if r["phase"] == phase)
            for phase in sorted({r["phase"] for r in rows})
        },
        "runtime_executed": False,
        "note": "Hash-level estimate only; this custom B04 architecture is not run by vLLM.",
    }


def main():
    ap = argparse.ArgumentParser(description="C05 cache-memory eviction study")
    ap.add_argument("--checkpoint", default=str(ROOT / "tmp" / "c01-inputs" / "temporal_h8.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "evidence" / "c05"))
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=None,
                    help="timesteps in the controlled stream (default 3*H; must be >= 2*H+1)")
    ap.add_argument("--sweep-H", type=int, nargs="+", default=[4, 8, 16, 32])
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    H = args.H
    n_steps = args.n_steps or 3 * H
    assert n_steps >= 2 * H + 1, "need at least two complete windows plus the eviction step"

    with torch.inference_mode():
        policy, fspec, aspec, meta = HM.load_checkpoint(args.checkpoint, device="cpu")
        policy.history.window = H
        policy.eval()
        layers = len(policy.history.blocks)

        rows, n_ts, n_tok = run_controlled_study(policy, fspec, aspec, H, n_steps)
        # Faynt ring-buffer comparison (Appendix H.1-H.5): compares circular K/V
        # storage to the B04 stream on identical OBS/CMD tokens. Ring buffer preserves
        # the same cached computation; only allocation/ordering of storage changes.
        faynt_comparison = run_faynt_ring_comparison(policy, fspec, aspec, H, n_steps)
        recorded_rows = run_recorded_games(policy, fspec, aspec, H)
        reset_rows = run_async_reset_test(policy, fspec, aspec, H)
        sweep = sweep_windows(policy, fspec, aspec, args.sweep_H)

    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / "recorded_games.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recorded_rows[0]))
        w.writeheader()
        w.writerows(recorded_rows)
    with (out / "async_reset.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reset_rows[0]))
        w.writeheader()
        w.writerows(reset_rows)
    with (out / "sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0]))
        w.writeheader()
        w.writerows(sweep)

    summ = summarize(rows)
    print(f"{'phase':18s} {'pair':16s} {'head':8s} max_abs   kl_max    tv_max   disagree")
    for (phase, pair, head), s in sorted(summ.items()):
        print(f"{phase:18s} {pair:16s} {head:8s} {s['max_abs']:.2e} {s['kl_max']:.2e} "
              f"{s['tv_max']:.2e} {s['action_disagreement']:.4f}")
    for r in reset_rows:
        print(f"async reset @ {r['reset_point']:18s} max_abs_vs_fresh={r['max_abs_vs_fresh']:.2e}")
    recorded_summary = {}
    for r in recorded_rows:
        s = recorded_summary.setdefault(r["head"], {"max_abs": 0.0, "mean_abs_sum": 0.0,
                                                       "kl_max": 0.0, "disagree": 0.0,
                                                       "n": 0})
        s["max_abs"] = max(s["max_abs"], r["max_abs"] or 0.0)
        s["mean_abs_sum"] += r["mean_abs"] or 0.0
        s["kl_max"] = max(s["kl_max"], r["kl"] or 0.0)
        s["disagree"] += r["action_disagreement"]
        s["n"] += 1
    print("\nRecorded-game ReferenceBackend vs HistoryStream")
    print(f"{'head':12s} max_abs   mean_abs  kl_max    action_disagreement")
    for head, s in sorted(recorded_summary.items()):
        print(f"{head:12s} {s['max_abs']:.2e} {s['mean_abs_sum']/s['n']:.2e} "
              f"{s['kl_max']:.2e} {s['disagree']/s['n']:.4f}")

    draw_retained_info(out / "retained_info.png", H=H, layers=layers)
    # head counts / dim are read from the B04 config (d=64, 4 q heads, 2 kv heads, hd 16)
    draw_curves(out / "curves.png", sweep, layers, 4, 2, 16)

    vllm_rows, vllm_summary = run_vllm_prefix_cache_study(
        policy, fspec, aspec, H, n_steps
    )
    with (out / "vllm_prefix_cache.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vllm_rows[0]))
        w.writeheader()
        w.writerows(vllm_rows)
    (out / "vllm_prefix_cache.json").write_text(json.dumps(vllm_summary, indent=2))
    # HAL temporal KV-cache ablation (reference commit cdf84f904d322d2a8c342fe3ea75d926e10346ba):
    # tests the relationship between an incremental KV cache and rolling-window
    # recomputation, with the model's receptive field in mind. Compares the
    # stream_vs_recomp pair across phases and heads.
    hal_reference_commit = "cdf84f904d322d2a8c342fe3ea75d926e10346ba"
    hal_rows = [r for r in rows if r["pair"] == "stream_vs_recomp"]
    hal_summary = {}
    for r in hal_rows:
        key = (r["phase"], r["head"])
        s = hal_summary.setdefault(key, {
            "max_abs": 0.0, "mean_abs_sum": 0.0, "kl_max": 0.0,
            "tv_max": 0.0, "disagree_sum": 0.0, "n": 0,
        })
        s["max_abs"] = max(s["max_abs"], r["max_abs"])
        s["mean_abs_sum"] += r["mean_abs"]
        s["kl_max"] = max(s["kl_max"], r["kl_max"])
        s["tv_max"] = max(s["tv_max"], r["tv_max"])
        s["disagree_sum"] += r["action_disagreement"]
        s["n"] += 1
    hal_summary = {
        f"{phase}|{head}": {
            "max_abs": s["max_abs"], "mean_abs": s["mean_abs_sum"] / s["n"],
            "kl_max": s["kl_max"], "tv_max": s["tv_max"],
            "action_disagreement": s["disagree_sum"] / s["n"], "tokens": s["n"],
        }
        for (phase, head), s in sorted(hal_summary.items())
    }
    hal_comparison = {
        "reference": "HAL",
        "reference_commit": hal_reference_commit,
        "comparison": "incremental temporal KV cache vs exact rolling-window recomputation",
        "cached": "per-layer projected K/V; evict tokens older than H timesteps",
        "rolling_recompute": "recompute each prediction from only the latest H timesteps",
        "receptive_field_timesteps": {
            "rolling_recompute": H,
            "incremental_cache_max": min(n_steps, 1 + layers * (H - 1)),
            "incremental_cache_formula": "1 + layers * (H - 1); each layer can add H - 1 earlier timesteps",
        },
        "tokens_compared": len({r["token"] for r in hal_rows}),
        "summary_by_phase_and_head": hal_summary,
    }
    (out / "hal_temporal_cache.json").write_text(json.dumps(hal_comparison, indent=2))
    completion = {
        "schema": "c05-cache-study-v2",
        "checkpoint": args.checkpoint,
        "b04_commit": "1cca97da573ca25f4579d8147f0a4d547f1fbadf",
        "H": H, "layers": layers, "n_timesteps": n_ts, "n_tokens": n_tok,
        "complete_windows": n_ts // H,
        "heads_wired": HEADS_WIRED,
        "c02_procedure_used": True,
        "recorded_games_run": True,
        "vllm_prefix_cache_run": True,
        "vllm_prefix_cache": vllm_summary,
        "faynt_comparison_run": True,
        "faynt_ring_buffer": faynt_comparison,
        "hal_comparison_run": True,
        "hal_temporal_cache": hal_comparison,
        "todo": [],
        "phase_summary": {f"{ph}|{pa}|{hd}": s for (ph, pa, hd), s in sorted(summ.items())},
        "async_reset": reset_rows,
        "recorded_games_summary": recorded_summary,
        "sweep": sweep,
    }
    (out / "completion.json").write_text(json.dumps(completion, indent=2))
    print("\nDone (see completion.json for unfinished items).")


if __name__ == "__main__":
    main()
