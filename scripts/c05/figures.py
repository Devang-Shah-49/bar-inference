"""Figures: latency/memory curves and information-retained diagram."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from c05.common import HEADS_WIRED


def draw_curves(path, rows, layers, heads, kv_heads, head_dim, device="cpu", hardware="CPU"):
    """Latency and cache-memory curves labeled by window size."""
    xs = [r["window_tokens"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].errorbar(
        xs, [r["stream_ms"] for r in rows], [r["stream_sd"] for r in rows],
        marker="o",
        label="stream (KV cache, effective history <= layers x H)",
    )
    ax[0].errorbar(
        xs, [r["recompute_ms"] for r in rows], [r["recompute_sd"] for r in rows],
        marker="s",
        label="exact recompute (exactly H)",
    )
    ax[0].set_xlabel("window size (tokens at timed position)")
    ax[0].set_ylabel("ms per token (history part only)")
    ax[0].set_title("Latency per token, steady state")
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=0.3)

    ax[1].plot(
        xs, [r["stream_cache_bytes"] / 1024 for r in rows], marker="o",
        label="stream KV cache",
    )
    ax[1].set_xlabel("window size (tokens at timed position)")
    ax[1].set_ylabel("KV cache size (KiB, all layers)")
    ax[1].set_title("Cache memory (recompute keeps no persistent cache)")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)

    fig.suptitle(
        f"layers={layers}, {heads} query / {kv_heads} KV heads, head dim {head_dim}, "
        f"float32, {hardware} ({device}), window overridden at inference; "
        f"heads_wired={HEADS_WIRED}",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_retained_info(path, H=8, layers=2):
    """Dependency reach of the newest token's output, per layer, in timesteps.

    Exact recompute: every layer sees timesteps [c-H+1, c].
    Stream / masked full pass (the same computation): layer l output at timestep c
    depends on layer l-1 at timesteps [c-H+1, c], each of which reached H-1 further
    back, so the reach is c - layers*(H-1) (that is layers*(H-1)+1 timesteps, one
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
        ax.text(H - 0.4, len(spans) + 0.45, "first eviction at timestep H",
                fontsize=7, color="#c0392b")
        for i, (lo, label, col) in enumerate(spans):
            ax.hlines(i, lo, c, color=col, lw=6, alpha=0.85)
            ax.text(lo, i + 0.2, label, fontsize=8, color=col)
        ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=7, color="#444")

    panel(
        axes[0],
        "Exact-window recompute: every layer sees exactly the last H timesteps",
        [(c - H + 1, f"layer {l + 1}: timesteps {c - H + 1}..{c}", colors[l])
         for l in range(layers)],
        "Evicted timesteps cannot influence anything.",
    )
    panel(
        axes[1],
        "Stream = masked full pass: reach grows by H-1 per layer",
        [(c - (l + 1) * (H - 1),
          f"layer {l + 1}: back to timestep {c - (l + 1) * (H - 1)}",
          colors[l]) for l in range(layers)],
        "Cached higher-layer keys were built while now-evicted timesteps were "
        "visible.\nMatches training; differs from exact recompute once layers >= 2 "
        "and eviction began.",
    )
    axes[-1].set_xlabel(f"timestep (current = {c}, H = {H}, layers = {layers})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
