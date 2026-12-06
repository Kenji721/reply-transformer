#!/usr/bin/env python3
"""Plot Step 4 scaling sweep (dev bits/byte vs. training tokens) in FT red-and-white style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Financial Times red-and-white palette
BG_WHITE = "#FFFFFF"
FT_CRIMSON = "#990F3D"     # Primary series (3.7M scaling frontier)
FT_RED = "#CC0000"         # Secondary / highlight (11.5M pilot)
FT_LIGHT_RED = "#E6A0B0"   # Faint trajectory lines
FT_CHARCOAL = "#33302E"    # Title & primary text
FT_MUTED = "#66605C"       # Subtitle, axes, annotations
FT_GRID = "#E6E2DE"        # Subtle horizontal gridlines


def load_curve(run_name: str) -> tuple[list[float], list[float], dict]:
    path = ROOT / "outputs/reports" / run_name / "results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    curve = data["run"]["curve"]
    xs = [pt["targets"] / 1e6 for pt in curve if pt["targets"] > 0]
    ys = [pt["dev_bits_per_utf8_byte"] for pt in curve if pt["targets"] > 0]
    return xs, ys, data


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": FT_CHARCOAL,
            "axes.linewidth": 0.8,
            "xtick.color": FT_MUTED,
            "ytick.color": FT_MUTED,
            "text.color": FT_CHARCOAL,
        }
    )

    fig, ax = plt.subplots(figsize=(10.0, 5.8), dpi=200)
    fig.patch.set_facecolor(BG_WHITE)
    ax.set_facecolor(BG_WHITE)

    # Load sweep runs
    runs_3_7m = ["sweep-3_7m-25m", "sweep-3_7m-100m", "sweep-3_7m-250m"]
    endpoints_x, endpoints_y = [], []

    for rname in runs_3_7m:
        xs, ys, _ = load_curve(rname)
        ax.plot(xs, ys, color=FT_LIGHT_RED, linewidth=1.6, alpha=0.85, zorder=2)
        endpoints_x.append(xs[-1])
        endpoints_y.append(ys[-1])

    # Step 2 17.4M upgraded baseline endpoint
    xs_17m, ys_17m, _ = load_curve("mlx-upgraded-3_7m-2026-11-28")
    all_3_7_x = [xs_17m[-1]] + endpoints_x
    all_3_7_y = [ys_17m[-1]] + endpoints_y

    # Plot 3.7M cosine-annealed frontier
    ax.plot(
        all_3_7_x,
        all_3_7_y,
        color=FT_CRIMSON,
        linewidth=2.6,
        marker="o",
        markersize=7.5,
        markerfacecolor=FT_CRIMSON,
        markeredgecolor=BG_WHITE,
        markeredgewidth=1.4,
        label="3.7M decoder (4L · d256 · ctx 128, cosine end)",
        zorder=4,
    )

    # Plot 11.5M pilot trajectory + endpoint
    xs_11m, ys_11m, _ = load_curve("sweep-11_5m-25m")
    ax.plot(xs_11m, ys_11m, color=FT_RED, linewidth=1.8, linestyle="--", alpha=0.75, zorder=3)
    ax.scatter(
        [xs_11m[-1]],
        [ys_11m[-1]],
        color=FT_RED,
        s=95,
        marker="D",
        edgecolors=BG_WHITE,
        linewidths=1.4,
        label="11.5M pilot (6L · d384 · ctx 256, 25M tokens)",
        zorder=5,
    )

    # Original Step 0 constant-LR baseline reference
    ax.scatter(
        [17.444598],
        [1.9511],
        color=BG_WHITE,
        s=75,
        marker="o",
        edgecolors=FT_MUTED,
        linewidths=1.6,
        label="Step 0 baseline (3.7M constant LR, 17.4M tok)",
        zorder=4,
    )

    # Direct value labels on key points
    offsets = [(0, 10), (0, 10), (0, 10), (-14, 10)]
    for (x, y), (dx, dy) in zip(zip(all_3_7_x, all_3_7_y), offsets):
        ax.annotate(
            f"{y:.3f}",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=FT_CRIMSON,
        )

    ax.annotate(
        f"11.5M @ 25M: {ys_11m[-1]:.3f}",
        xy=(xs_11m[-1], ys_11m[-1]),
        xytext=(12, -16),
        textcoords="offset points",
        ha="left",
        fontsize=9.5,
        fontweight="bold",
        color=FT_RED,
        arrowprops=dict(arrowstyle="-", color=FT_RED, lw=0.9),
    )

    ax.annotate(
        "1.951 (const LR)",
        xy=(17.444598, 1.9511),
        xytext=(12, 4),
        textcoords="offset points",
        ha="left",
        fontsize=8.5,
        color=FT_MUTED,
    )

    # Clean FT-style axes
    ax.set_xscale("log")
    ax.set_xticks([10, 17.4, 25, 50, 100, 250])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}M"))
    ax.set_xlim(5.5, 310)

    ymin = min(min(all_3_7_y), min(ys_11m)) - 0.12
    ymax = max(1.98, max(ys_11m[0], 2.15))
    ax.set_ylim(max(1.2, ymin), ymax)

    ax.grid(axis="y", color=FT_GRID, linewidth=0.9, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Training tokens seen (log scale, millions)", fontsize=10.5, color=FT_CHARCOAL, labelpad=8)
    ax.set_ylabel("Dev bits per UTF-8 byte (lower is better)", fontsize=10.5, color=FT_CHARCOAL, labelpad=8)

    # FT top crimson rule + title & subtitle
    fig.add_artist(plt.Line2D([0.08, 0.95], [0.965, 0.965], color=FT_CRIMSON, linewidth=3.0, transform=fig.transFigure))
    fig.text(
        0.08,
        0.915,
        "Spanish LM scaling sweep on Apple M4",
        fontsize=16,
        fontweight="bold",
        color=FT_CHARCOAL,
    )
    fig.text(
        0.08,
        0.875,
        "Held-out bits per UTF-8 byte on 800 fixed FineWeb2 Spanish dev documents (whole-word + byte v1 tokenizer)",
        fontsize=10.2,
        color=FT_MUTED,
    )

    ax.legend(
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=FT_GRID,
        fontsize=8.8,
        loc="upper right",
    )

    fig.text(
        0.08,
        0.02,
        "Source: Local MLX runs on FineWeb2 spa_Latn shards (seed 42, warmup+cosine LR, grad clip 1.0). Faint lines show intermediate evals.",
        fontsize=8.2,
        color=FT_MUTED,
    )

    plt.subplots_adjust(left=0.09, right=0.95, top=0.82, bottom=0.14)
    out_path = ROOT / "outputs/figures/step4_scaling_sweep_ft.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved FT-style scaling chart: {out_path}")


if __name__ == "__main__":
    main()
