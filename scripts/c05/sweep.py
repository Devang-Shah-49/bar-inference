"""Latency / memory sweep in steady state, labeled by window size."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes

import torch

from c05 import paths
from c05.tokens import make_controlled_tokens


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
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("Psapi.dll")
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        ):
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
        x, pos, step, _ = make_controlled_tokens(
            policy, fspec, aspec, n_steps, seed
        )
        T = x.shape[1]
        start = int((step[0] < 3 * H).sum())  # begin timing after >=2 full windows

        # stream: prefill, then time continued pushes
        st = paths.ManualStream(policy, H)
        for p in range(start):
            st.push(x[0, p], int(step[0, p]))
        cache_bytes, cache_tokens = st.cache_bytes(), st.cache_tokens()
        n_avail = T - start
        warm, blocks, iters = 10, 3, 20
        assert n_avail >= warm + blocks * iters, "increase n_steps"

        (s_mean, s_sd), stream_peak_rss = measure_peak_process_memory(
            lambda: timed_blocks(
                lambda i: st.push(
                    x[0, start + i], int(step[0, start + i])
                ),
                warm,
                blocks,
                iters,
            )
        )

        (r_mean, r_sd), recompute_peak_rss = measure_peak_process_memory(
            lambda: timed_blocks(
                lambda i: paths.recompute_one(
                    policy, x, pos, step, start + i, H
                ),
                warm,
                blocks,
                iters,
            )
        )
        win_tokens = int(((step[0, :start] > step[0, start] - H)).sum()) + 1

        rows.append(
            {
                "H": H,
                "window_tokens": win_tokens,
                "stream_ms": s_mean,
                "stream_sd": s_sd,
                "recompute_ms": r_mean,
                "recompute_sd": r_sd,
                "stream_cache_bytes": cache_bytes,
                "stream_cache_tokens": cache_tokens,
                "stream_peak_process_rss_bytes": stream_peak_rss,
                "recompute_peak_process_rss_bytes": recompute_peak_rss,
            }
        )
    return rows
