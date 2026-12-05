#!/usr/bin/env python3
"""Plot Step 3 ablation & Best-of-8 dashboard in Financial Times red-and-white style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "private/reply-pilot/step9-v3_1/runs"
ABLATION_SUMMARY = ROOT / "outputs/reports/kenjibench20-step3-ablation/summary.json"
BEST_OF_8_PATH = ROOT / "outputs/reports/kenjibench20-step3-ablation/best_of_8.json"
OUT_PATH = ROOT / "outputs/figures/step3_ablation_ft.png"

BG_WHITE = "#FFFFFF"
FT_CRIMSON = "#990F3D"
FT_RED = "#CC0000"
FT_LIGHT_RED = "#E6A0B0"
FT_WARM_GRAY = "#B8B0A8"
FT_CHARCOAL = "#33302E"
FT_MUTED = "#66605C"
FT_GRID = "#E6E2DE"

ARM_ORDER = ["wa_v3_1_only", "mixed_v3_1_2x", "mixed_v3_1_3x"]
ARM_LABELS = {
    "wa_v3_1_only": "WA v3.1 (0×)",
    "mixed_v3_1_2x": "Mixed v3.1 (2×)",
    "mixed_v3_1_3x": "Mixed v3.1 (3×)",
}
ARM_COLORS = {
    "wa_v3_1_only": FT_LIGHT_RED,
    "mixed_v3_1_2x": FT_RED,
    "mixed_v3_1_3x": FT_CRIMSON,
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
    ax.tick_params(axis="y", length=0, labelsize=8.6, colors=FT_MUTED)
    ax.tick_params(axis="x", length=3, labelsize=8.5, colors=FT_CHARCOAL)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": FT_CHARCOAL,
            "text.color": FT_CHARCOAL,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8), dpi=200)
    fig.patch.set_facecolor(BG_WHITE)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: SFT Training Curves ---
    style_ax(ax_a)
    for arm in ARM_ORDER:
        rep_path = RUNS_DIR / arm / "train_report.json"
        if not rep_path.is_file():
            continue
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        curve = rep["dev_eval_curve"]
        xs = [pt["update_step"] for pt in curve]
        wa_ys = [pt["whatsapp_v3_bpb"] for pt in curve]
        sy_ys = [pt["synth_v2_bpb"] for pt in curve]
        c = ARM_COLORS[arm]
        ax_a.plot(xs, wa_ys, color=c, linewidth=2.2, marker="o", markersize=5, label=f"{ARM_LABELS[arm]} · WA BPB", zorder=4)
        ax_a.plot(xs, sy_ys, color=c, linewidth=1.6, linestyle="--", marker="s", markersize=4, alpha=0.8, label=f"{ARM_LABELS[arm]} · Synth BPB", zorder=3)
    ax_a.axhline(1.7740, color=FT_WARM_GRAY, linestyle=":", linewidth=1.3, zorder=2, label="mixed_v2 @ 123 WA (1.774)")
    ax_a.axhline(1.0498, color=FT_MUTED, linestyle=":", linewidth=1.1, zorder=2, label="mixed_v2 @ 123 Synth (1.050)")
    ax_a.set_xticks([64, 128, 192, 256])
    ax_a.set_xlabel("Optimizer updates (eff_batch=16)", fontsize=9.0, color=FT_CHARCOAL)
    ax_a.set_ylabel("Dev reply BPB (lower is better)", fontsize=9.0, color=FT_CHARCOAL)
    ax_a.set_title("A. Matched-Budget SFT Curves (256 Updates)", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax_a.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=6.9, loc="center right", ncol=2)

    # --- Panel B: 4-Way KenjiBench-20 Blinded Astra Scores ---
    style_ax(ax_b)
    ab_summary = json.loads(ABLATION_SUMMARY.read_text(encoding="utf-8"))
    models = ab_summary["models"]
    ab_order = list(models.keys())
    ab_colors = {
        ab_order[0]: FT_WARM_GRAY,
    }
    palette_cycle = [FT_LIGHT_RED, FT_RED, FT_CRIMSON]
    for idx, mid in enumerate(ab_order[1:]):
        ab_colors[mid] = palette_cycle[idx % len(palette_cycle)]

    def short_name(mid: str) -> str:
        if mid == "mixed_v2":
            return "Mixed v2 (ref)"
        for k, v in ARM_LABELS.items():
            if mid.startswith(k):
                return v
        return mid

    tier2 = (ab_summary.get("tier2_judge") or {}).get("per_model", {})
    axes_b = [("sense", "Sense"), ("voice_fidelity", "Voice Fidelity"), ("persona_honesty", "Persona Honesty")]
    x_b = np.arange(len(axes_b))
    w_b = 0.19
    off_b = (np.arange(len(ab_order)) - (len(ab_order) - 1) / 2.0) * w_b
    if tier2:
        for j, m in enumerate(ab_order):
            means, elo, ehi = [], [], []
            for ak, _ in axes_b:
                d = tier2[m][ak]
                mu = d["mean"] or 0.0
                means.append(mu)
                elo.append(max(0.0, mu - (d["ci95_low"] or mu)))
                ehi.append(max(0.0, (d["ci95_high"] or mu) - mu))
            win_pct = (tier2[m]["fourway_win_share"]["mean"] or 0.0) * 100.0
            bars = ax_b.bar(x_b + off_b[j], means, width=w_b, color=ab_colors[m], label=f"{short_name(m)} ({win_pct:.0f}%)", zorder=3)
            ax_b.errorbar(x_b + off_b[j], means, yerr=[elo, ehi], fmt="none", ecolor=FT_CHARCOAL, elinewidth=1.0, capsize=2.3, zorder=4)
            for bx, mu, hi in zip(bars, means, ehi):
                ax_b.text(bx.get_x() + bx.get_width() / 2, mu + hi + 0.05, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.0, color=FT_CHARCOAL)
        ax_b.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.5, loc="upper left", ncol=2)
    ax_b.set_xticks(x_b, [lbl for _, lbl in axes_b])
    ax_b.set_ylim(0, 2.35)
    ax_b.set_ylabel("Mean score (0–2, 95% clustered CI)", fontsize=9.0, color=FT_CHARCOAL)
    ax_b.set_title("B. KenjiBench-20 Blinded 3-Axis Quality (60 Items)", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel C: Voice Distance & Failure Rates ---
    style_ax(ax_c)
    metrics_c = [
        ("WA-40\nJS Bubble", lambda md: md["wa40"]["stylometrics"]["js_bubble_dist"]),
        ("WA-40\nKS Words", lambda md: md["wa40"]["stylometrics"]["ks_word_count"] or 0.0),
        ("WA-40\nFail Rate", lambda md: md["wa40"]["failure_rates"]["any_hard_failure"]),
        ("KB20\nFail Rate", lambda md: md["kb20"]["failure_rates"]["any_hard_failure"]),
    ]
    x_c = np.arange(len(metrics_c))
    w_c = 0.19
    off_c = (np.arange(len(ab_order)) - (len(ab_order) - 1) / 2.0) * w_c
    max_c = 0.0
    for j, m in enumerate(ab_order):
        vals = [fn(models[m]) for _, fn in metrics_c]
        max_c = max(max_c, max(vals))
        bars = ax_c.bar(x_c + off_c[j], vals, width=w_c, color=ab_colors[m], label=short_name(m), zorder=3)
        for bx, v in zip(bars, vals):
            ax_c.text(bx.get_x() + bx.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, color=FT_CHARCOAL)
    ax_c.set_xticks(x_c, [lbl for lbl, _ in metrics_c])
    ax_c.set_ylim(0, max(0.35, max_c * 1.28))
    ax_c.set_ylabel("Distance / failure fraction (lower is better)", fontsize=9.0, color=FT_CHARCOAL)
    ax_c.set_title("C. Real WA-Dev-40 Stylometry & Hard Failures", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax_c.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.5, loc="upper right", ncol=2)

    # --- Panel D: Best-of-8 Decision Gate ---
    style_ax(ax_d)
    if BEST_OF_8_PATH.is_file():
        bo8 = json.loads(BEST_OF_8_PATH.read_text(encoding="utf-8"))
        p1 = bo8["pass_at_1_acceptable"]["mean"] * 100.0
        p8 = bo8["pass_at_8_acceptable"] * 100.0
        t1 = bo8["tier1_clean_at_1"] * 100.0
        t8 = bo8["tier1_clean_at_8"] * 100.0
        labels_d = ["Acceptable\npass@1", "Acceptable\npass@8", "Tier-1 Clean\n@1", "Tier-1 Clean\n@8"]
        vals_d = [p1, p8, t1, t8]
        cols_d = [FT_LIGHT_RED, FT_CRIMSON, FT_WARM_GRAY, FT_RED]
        x_d = np.arange(len(labels_d))
        bars_d = ax_d.bar(x_d, vals_d, width=0.52, color=cols_d, zorder=3)
        for bx, v in zip(bars_d, vals_d):
            ax_d.text(bx.get_x() + bx.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=FT_CHARCOAL)
        # Annotate top failure reasons inside panel
        fhist = bo8["failure_mode_histogram"]
        top_fails = sorted([(k, v) for k, v in fhist.items() if k != "none" and v > 0], key=lambda kv: -kv[1])[:3]
        fail_txt = ", ".join(f"{k}: {v}" for k, v in top_fails) if top_fails else "none"
        ax_d.text(
            0.02,
            0.94,
            f"Model: {bo8['model_id']} | Headroom: {bo8['headroom_pp']:+.1f} pp\nTop failures (/200): {fail_txt}",
            transform=ax_d.transAxes,
            va="top",
            fontsize=8.0,
            color=FT_CHARCOAL,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_WHITE, edgecolor=FT_GRID),
        )
        ax_d.set_xticks(x_d, labels_d)
        ax_d.set_ylim(0, 118)
        ax_d.set_ylabel("Percentage of prompts / samples (%)", fontsize=9.0, color=FT_CHARCOAL)
    else:
        ax_d.text(0.5, 0.5, "Best-of-8 report not found", transform=ax_d.transAxes, ha="center", va="center", color=FT_MUTED)
    ax_d.set_title("D. Best-of-8 Decision Gate (25 Prompts × 8 Seeds)", loc="left", fontsize=11, fontweight="bold", pad=8)

    fig.add_artist(plt.Line2D([0.055, 0.965], [0.972, 0.972], color=FT_CRIMSON, linewidth=3.2, transform=fig.transFigure))
    fig.text(0.055, 0.935, "Step 3 SFT Ablation & Best-of-8 Decision Gate", fontsize=16, fontweight="bold", color=FT_CHARCOAL)
    fig.text(
        0.055,
        0.903,
        "Matched 256-update ablation on v3.1 data (0× vs 2× vs 3× clean synthetic) compared against mixed_v2 on KenjiBench-20",
        fontsize=10.2,
        color=FT_MUTED,
    )
    fig.text(
        0.055,
        0.018,
        "Source: Local M4 MPS BF16 runs (lr=3e-5, wd=0.05, eff_batch=16, 256 updates) + KenjiBench-20 & Best-of-8 Astra blinded evaluation.",
        fontsize=8.1,
        color=FT_MUTED,
    )

    plt.subplots_adjust(left=0.065, right=0.965, top=0.845, bottom=0.085, wspace=0.22, hspace=0.34)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved FT ablation chart: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
