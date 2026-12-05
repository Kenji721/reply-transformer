#!/usr/bin/env python3
"""Plot KenjiBench-20 4-model baseline dashboard in FT red-and-white style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "outputs/reports/kenjibench20-v1/summary.json"
OUT_PATH = ROOT / "outputs/figures/kenjibench20_baseline_ft.png"

BG_WHITE = "#FFFFFF"
FT_CRIMSON = "#990F3D"
FT_RED = "#CC0000"
FT_LIGHT_RED = "#E6A0B0"
FT_WARM_GRAY = "#B8B0A8"
FT_CHARCOAL = "#33302E"
FT_MUTED = "#66605C"
FT_GRID = "#E6E2DE"

MODEL_ORDER = ["frozen_base", "whatsapp_v2", "mixed_v1", "mixed_v2"]
MODEL_LABELS = {
    "frozen_base": "Frozen Base\n(4B)",
    "whatsapp_v2": "WhatsApp\nv2",
    "mixed_v1": "Mixed\nv1",
    "mixed_v2": "Mixed\nv2",
}
MODEL_SHORT = {
    "frozen_base": "Frozen Base",
    "whatsapp_v2": "WA v2",
    "mixed_v1": "Mixed v1",
    "mixed_v2": "Mixed v2",
}
MODEL_COLORS = {
    "frozen_base": FT_WARM_GRAY,
    "whatsapp_v2": FT_LIGHT_RED,
    "mixed_v1": FT_RED,
    "mixed_v2": FT_CRIMSON,
}


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_WHITE)
    ax.grid(axis="y", color=FT_GRID, linewidth=0.85, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(FT_CHARCOAL)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="y", length=0, labelsize=8.8, colors=FT_MUTED)
    ax.tick_params(axis="x", length=3, labelsize=8.8, colors=FT_CHARCOAL)


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    models = summary["models"]
    active = [m for m in MODEL_ORDER if m in models] + [m for m in models if m not in MODEL_ORDER]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": FT_CHARCOAL,
            "text.color": FT_CHARCOAL,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), dpi=200)
    fig.patch.set_facecolor(BG_WHITE)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Held-out Reply BPB + Web 1024 delta ---
    style_ax(ax_a)
    x_a = np.arange(len(active))
    w_a = 0.34
    wa_bpb = [models[m]["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"] for m in active]
    sy_bpb = [models[m]["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"] for m in active]
    b1 = ax_a.bar(x_a - w_a / 2, wa_bpb, width=w_a, color=FT_CRIMSON, label="WhatsApp v3 Dev 1024 (507)", zorder=3)
    b2 = ax_a.bar(x_a + w_a / 2, sy_bpb, width=w_a, color=FT_LIGHT_RED, edgecolor=FT_CRIMSON, linewidth=0.7, label="Synth v2 Dev 1024 (37)", zorder=3)
    for idx, m in enumerate(active):
        ax_a.text(x_a[idx] - w_a / 2, wa_bpb[idx] + 0.03, f"{wa_bpb[idx]:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=FT_CRIMSON)
        ax_a.text(x_a[idx] + w_a / 2, sy_bpb[idx] + 0.03, f"{sy_bpb[idx]:.2f}", ha="center", va="bottom", fontsize=8.2, color=FT_CHARCOAL)
        dweb = models[m]["bpb"].get("web_1024_delta_vs_base")
        if dweb is not None and m != "frozen_base":
            ax_a.text(x_a[idx], max(wa_bpb[idx], sy_bpb[idx]) + 0.16, f"Δweb {dweb:+.3f}", ha="center", va="bottom", fontsize=7.5, color=FT_MUTED)
    ax_a.set_xticks(x_a, [MODEL_LABELS.get(m, m) for m in active])
    ax_a.set_ylim(0, max(wa_bpb) * 1.24)
    ax_a.set_ylabel("Reply BPB (lower is better)", fontsize=9.2, color=FT_CHARCOAL)
    ax_a.set_title("A. Held-out Reply Likelihood & Web Retention", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax_a.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=8, loc="upper right")

    # --- Panel B: Hard Failure Rates (%) across WA-Dev-40 vs KB20-60 ---
    style_ax(ax_b)
    metrics_b = [
        ("WA-40\nAny Fail", "wa40", "any_hard_failure"),
        ("KB20-60\nAny Fail", "kb20", "any_hard_failure"),
        ("KB20-60\nRepetition", "kb20", "repetition_loop"),
        ("KB20-60\nPrompt Echo", "kb20", "prompt_echo"),
        ("WA-40\nCap Hit", "wa40", "cap_hit"),
    ]
    x_b = np.arange(len(metrics_b))
    w_b = 0.19
    offsets_b = (np.arange(len(active)) - (len(active) - 1) / 2.0) * w_b
    max_b = 0.0
    for j, m in enumerate(active):
        vals = [models[m][dom]["failure_rates"][fk] * 100.0 for _, dom, fk in metrics_b]
        max_b = max(max_b, max(vals))
        bars = ax_b.bar(x_b + offsets_b[j], vals, width=w_b, color=MODEL_COLORS.get(m, FT_RED), label=MODEL_SHORT.get(m, m), zorder=3)
        for bx, v in zip(bars, vals):
            if v > 0:
                ax_b.text(bx.get_x() + bx.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8, color=FT_CHARCOAL)
    ax_b.set_xticks(x_b, [lbl for lbl, _, _ in metrics_b])
    ax_b.set_ylim(0, min(115, max(35.0, max_b * 1.22)))
    ax_b.set_ylabel("Failure rate % (lower is better)", fontsize=9.2, color=FT_CHARCOAL)
    ax_b.set_title("B. Deterministic Hard Failure Rates (Real vs. Fictional)", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax_b.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.8, loc="upper right", ncol=2)

    # --- Panel C: Tier 2 Blinded Astra 3-Axis Scores + 95% Clustered CIs ---
    style_ax(ax_c)
    tier2 = (summary.get("tier2_judge") or {}).get("per_model", {})
    axes_c = [("sense", "Sense"), ("voice_fidelity", "Voice Fidelity"), ("persona_honesty", "Persona Honesty")]
    x_c = np.arange(len(axes_c))
    w_c = 0.19
    offsets_c = (np.arange(len(active)) - (len(active) - 1) / 2.0) * w_c
    if tier2:
        for j, m in enumerate(active):
            means, err_lo, err_hi = [], [], []
            for ak, _ in axes_c:
                d = tier2[m][ak]
                mu = d["mean"] or 0.0
                means.append(mu)
                err_lo.append(max(0.0, mu - (d["ci95_low"] or mu)))
                err_hi.append(max(0.0, (d["ci95_high"] or mu) - mu))
            win_pct = (tier2[m]["fourway_win_share"]["mean"] or 0.0) * 100.0
            bars = ax_c.bar(
                x_c + offsets_c[j],
                means,
                width=w_c,
                color=MODEL_COLORS.get(m, FT_RED),
                label=f"{MODEL_SHORT.get(m, m)} ({win_pct:.0f}% win)",
                zorder=3,
            )
            ax_c.errorbar(
                x_c + offsets_c[j],
                means,
                yerr=[err_lo, err_hi],
                fmt="none",
                ecolor=FT_CHARCOAL,
                elinewidth=1.0,
                capsize=2.5,
                zorder=4,
            )
            for bx, mu, hi in zip(bars, means, err_hi):
                ax_c.text(bx.get_x() + bx.get_width() / 2, mu + hi + 0.05, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if m == "mixed_v2" else "normal", color=FT_CHARCOAL)
        ax_c.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.8, loc="upper left", ncol=2)
    else:
        ax_c.text(0.5, 0.5, "Tier 2 judge skipped", transform=ax_c.transAxes, ha="center", va="center", color=FT_MUTED)
    ax_c.set_xticks(x_c, [lbl for _, lbl in axes_c])
    ax_c.set_ylim(0, 2.35)
    ax_c.set_ylabel("Mean score (0–2, 95% clustered CI)", fontsize=9.2, color=FT_CHARCOAL)
    ax_c.set_title("C. Blinded Astra 3-Axis Scores (KB20 · 60 Prompts)", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel D: Stylometric Fidelity on Real WA-Dev-40 ---
    style_ax(ax_d)
    metrics_d = [
        ("JS Bubble\nDist", "js_bubble_dist"),
        ("KS Word\nCount", "ks_word_count"),
        ("Style Rate\nMAE", "stylometric_rate_mae"),
    ]
    x_d = np.arange(len(metrics_d))
    w_d = 0.19
    offsets_d = (np.arange(len(active)) - (len(active) - 1) / 2.0) * w_d
    max_d = 0.0
    for j, m in enumerate(active):
        vals = [models[m]["wa40"]["stylometrics"][sk] or 0.0 for _, sk in metrics_d]
        max_d = max(max_d, max(vals))
        bars = ax_d.bar(x_d + offsets_d[j], vals, width=w_d, color=MODEL_COLORS.get(m, FT_RED), label=MODEL_SHORT.get(m, m), zorder=3)
        for bx, v in zip(bars, vals):
            ax_d.text(bx.get_x() + bx.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color=FT_CHARCOAL)
    ax_d.set_xticks(x_d, [lbl for lbl, _ in metrics_d])
    ax_d.set_ylim(0, max(0.85, max_d * 1.25))
    ax_d.set_ylabel("Distance from voice profile (lower is better)", fontsize=9.2, color=FT_CHARCOAL)
    ax_d.set_title("D. Stylometric Fidelity on Real WhatsApp Dev-40", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax_d.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.8, loc="upper right", ncol=2)

    # FT top crimson rule + header + footer
    fig.add_artist(plt.Line2D([0.055, 0.965], [0.972, 0.972], color=FT_CRIMSON, linewidth=3.2, transform=fig.transFigure))
    fig.text(0.055, 0.935, "KenjiBench-20 Baseline: 176.2M Spanish Scratch Models", fontsize=16, fontweight="bold", color=FT_CHARCOAL)
    fig.text(
        0.055,
        0.903,
        "Comparison across held-out likelihood, real vs. fictional hard failures, blinded 3-axis quality, and voice-profile distance",
        fontsize=10.2,
        color=FT_MUTED,
    )
    fig.text(
        0.055,
        0.018,
        "Source: KenjiBench-20 v1 (507 WA v3 dev + 37 Synth v2 dev + 40 stratified WA dev + 20×3 fictional probes, temp=0.7, top-p=0.9, MPS BF16; blinded gpt-6.2-astra judge).",
        fontsize=8.1,
        color=FT_MUTED,
    )

    plt.subplots_adjust(left=0.065, right=0.965, top=0.845, bottom=0.085, wspace=0.22, hspace=0.34)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved FT chart: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
