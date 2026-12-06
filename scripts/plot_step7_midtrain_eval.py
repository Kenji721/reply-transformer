#!/usr/bin/env python3
"""Plot Step 7 conversational mid-training post-eval dashboard in FT red-and-white style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KB20_V1_SUMMARY = ROOT / "outputs/reports/kenjibench20-v1/summary.json"
KB20_STEP7_SUMMARY = ROOT / "outputs/reports/kenjibench20-step7-midtrain4p4b/summary.json"
BO8_STEP3_PATH = ROOT / "outputs/reports/kenjibench20-step3-ablation/best_of_8.json"
BO8_STEP4_PATH = ROOT / "outputs/reports/kenjibench20-step4-pref/best_of_8.json"
BO8_STEP7_PATH = ROOT / "outputs/reports/kenjibench20-step7-midtrain4p4b/best_of_8.json"
OUT_PATH = ROOT / "outputs/figures/step7_midtrain4p4b_ft.png"

BG_WHITE = "#FFFFFF"
FT_CRIMSON = "#990F3D"
FT_RED = "#CC0000"
FT_LIGHT_RED = "#E6A0B0"
FT_WARM_GRAY = "#B8B0A8"
FT_CHARCOAL = "#33302E"
FT_MUTED = "#66605C"
FT_GRID = "#E6E2DE"


def style_ax(ax: plt.Axes) -> None:
    """Apply clean Financial Times white-and-crimson axis styling."""
    ax.set_facecolor(BG_WHITE)
    ax.grid(axis="y", color=FT_GRID, linewidth=0.85, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(FT_CHARCOAL)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="y", length=0, labelsize=8.4, colors=FT_MUTED)
    ax.tick_params(axis="x", length=3, labelsize=8.2, colors=FT_CHARCOAL)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": FT_CHARCOAL,
            "text.color": FT_CHARCOAL,
        }
    )

    v1 = json.loads(KB20_V1_SUMMARY.read_text(encoding="utf-8"))
    s7 = json.loads(KB20_STEP7_SUMMARY.read_text(encoding="utf-8"))
    bo3 = json.loads(BO8_STEP3_PATH.read_text(encoding="utf-8"))
    bo4 = json.loads(BO8_STEP4_PATH.read_text(encoding="utf-8"))
    bo7 = json.loads(BO8_STEP7_PATH.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), dpi=200)
    fig.patch.set_facecolor(BG_WHITE)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Held-Out BPB Progression ---
    style_ax(ax_a)
    fb_bpb = v1["models"]["frozen_base"]["bpb"]
    bpb_rows = [
        ("4.0B Base", fb_bpb["wa_v3_dev_1024"]["reply_text_bpb"], fb_bpb["synth_v2_dev_1024"]["reply_text_bpb"]),
        (
            "Old SFT\n(v3.1 2×)",
            s7["models"]["mixed_v3_1_2x"]["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"],
            s7["models"]["mixed_v3_1_2x"]["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"],
        ),
        (
            "Old\nDPO+NLL",
            s7["models"]["dpo_nll"]["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"],
            s7["models"]["dpo_nll"]["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"],
        ),
        (
            "Mid-Train\nSFT",
            s7["models"]["midtrain4p4b_sft"]["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"],
            s7["models"]["midtrain4p4b_sft"]["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"],
        ),
        (
            "Mid-Train\nDPO+NLL",
            s7["models"]["midtrain4p4b_dpo_nll"]["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"],
            s7["models"]["midtrain4p4b_dpo_nll"]["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"],
        ),
    ]
    x_a = np.arange(len(bpb_rows))
    w_a = 0.36
    bars_wa = ax_a.bar(x_a - w_a / 2, [r[1] for r in bpb_rows], width=w_a, color=FT_CRIMSON, label="WA v3 Dev (507)", zorder=3)
    bars_sy = ax_a.bar(x_a + w_a / 2, [r[2] for r in bpb_rows], width=w_a, color=FT_LIGHT_RED, label="Synth v2 Dev (37)", zorder=3)
    for bx in list(bars_wa) + list(bars_sy):
        h = bx.get_height()
        ax_a.text(bx.get_x() + bx.get_width() / 2, h + 0.03, f"{h:.3f}", ha="center", va="bottom", fontsize=6.7, color=FT_CHARCOAL)
    ax_a.set_xticks(x_a, [r[0] for r in bpb_rows])
    ax_a.set_ylim(0, 2.52)
    ax_a.set_ylabel("Reply BPB (lower is better)", fontsize=9.0, color=FT_CHARCOAL)
    ax_a.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=8.0, loc="upper right")
    ax_a.set_title("A. Held-Out Reply BPB Across Pretraining & Post-Training", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel B: 4-Way KenjiBench-20 Blinded Scores ---
    style_ax(ax_b)
    tier2 = (s7.get("tier2_judge") or {}).get("per_model", {})
    models_b = ["mixed_v3_1_2x", "dpo_nll", "midtrain4p4b_sft", "midtrain4p4b_dpo_nll"]
    col_b = {
        "mixed_v3_1_2x": FT_WARM_GRAY,
        "dpo_nll": FT_LIGHT_RED,
        "midtrain4p4b_sft": FT_RED,
        "midtrain4p4b_dpo_nll": FT_CRIMSON,
    }
    disp_b = {
        "mixed_v3_1_2x": "Old SFT",
        "dpo_nll": "Old DPO+NLL",
        "midtrain4p4b_sft": "Mid-Train SFT",
        "midtrain4p4b_dpo_nll": "Mid-Train DPO+NLL",
    }
    axes_b = [("sense", "Sense"), ("voice_fidelity", "Voice Fidelity"), ("persona_honesty", "Persona Honesty")]
    x_b = np.arange(len(axes_b))
    w_b = 0.19
    off_b = (np.arange(len(models_b)) - (len(models_b) - 1) / 2.0) * w_b
    for j, mid in enumerate(models_b):
        means, elo, ehi = [], [], []
        for ak, _ in axes_b:
            d = tier2[mid][ak]
            mu = d["mean"] or 0.0
            means.append(mu)
            elo.append(max(0.0, mu - (d["ci95_low"] or mu)))
            ehi.append(max(0.0, (d["ci95_high"] or mu) - mu))
        win_pct = (tier2[mid]["fourway_win_share"]["mean"] or 0.0) * 100.0
        bars = ax_b.bar(
            x_b + off_b[j],
            means,
            width=w_b,
            color=col_b[mid],
            label=f"{disp_b[mid]} ({win_pct:.1f}%)",
            zorder=3,
        )
        ax_b.errorbar(x_b + off_b[j], means, yerr=[elo, ehi], fmt="none", ecolor=FT_CHARCOAL, elinewidth=0.95, capsize=2.2, zorder=4)
        for bx, mu, hi in zip(bars, means, ehi):
            ax_b.text(bx.get_x() + bx.get_width() / 2, mu + hi + 0.04, f"{mu:.2f}", ha="center", va="bottom", fontsize=6.8, color=FT_CHARCOAL)
    ax_b.set_xticks(x_b, [lbl for _, lbl in axes_b])
    ax_b.set_ylim(0, 2.55)
    ax_b.set_ylabel("Mean score (0–2, 95% clustered CI)", fontsize=9.0, color=FT_CHARCOAL)
    ax_b.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.4, loc="upper left", ncol=2)
    ax_b.set_title("B. KenjiBench-20 4-Way Astra Scores & Win Share (60 Items)", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel C: Best-of-8 Gate Progression ---
    style_ax(ax_c)
    metrics_c = [
        (
            "Acceptable\npass@1",
            bo3["pass_at_1_acceptable"]["mean"] * 100.0,
            bo4["pass_at_1_acceptable"]["mean"] * 100.0,
            bo7["pass_at_1_acceptable"]["mean"] * 100.0,
        ),
        (
            "Acceptable\npass@8",
            bo3["pass_at_8_acceptable"] * 100.0,
            bo4["pass_at_8_acceptable"] * 100.0,
            bo7["pass_at_8_acceptable"] * 100.0,
        ),
        (
            "Mean Sense\n@1 (% of 2)",
            bo3["mean_sense_at_1"]["mean"] / 2.0 * 100.0,
            bo4["mean_sense_at_1"]["mean"] / 2.0 * 100.0,
            bo7["mean_sense_at_1"]["mean"] / 2.0 * 100.0,
        ),
        (
            "Tier-1 Clean\n@1",
            bo3["tier1_clean_at_1"] * 100.0,
            bo4["tier1_clean_at_1"] * 100.0,
            bo7["tier1_clean_at_1"] * 100.0,
        ),
    ]
    x_c = np.arange(len(metrics_c))
    w_c = 0.25
    c1 = ax_c.bar(x_c - w_c, [m[1] for m in metrics_c], width=w_c, color=FT_WARM_GRAY, label="Step 3 Old SFT", zorder=3)
    c2 = ax_c.bar(x_c, [m[2] for m in metrics_c], width=w_c, color=FT_LIGHT_RED, label="Step 4 Old DPO+NLL", zorder=3)
    c3 = ax_c.bar(x_c + w_c, [m[3] for m in metrics_c], width=w_c, color=FT_CRIMSON, label="Step 7 Mid-Train DPO+NLL", zorder=3)
    for bx in list(c1) + list(c2) + list(c3):
        h = bx.get_height()
        ax_c.text(bx.get_x() + bx.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=FT_CHARCOAL)
    ax_c.set_xticks(x_c, [m[0] for m in metrics_c])
    ax_c.set_ylim(0, 124)
    ax_c.set_ylabel("Percentage (%)", fontsize=9.0, color=FT_CHARCOAL)
    ax_c.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.6, loc="upper left")
    ax_c.set_title("C. Best-of-8 Gate Progression (25 Prompts × 8 Seeds)", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel D: Best-of-8 Failure Mode Shift (Old DPO vs Mid-Train DPO) ---
    style_ax(ax_d)
    fkeys = [
        ("none", "acceptable"),
        ("semantic_drift", "semantic\ndrift"),
        ("hallucination", "hallucin."),
        ("repetition", "repetition"),
        ("prompt_echo", "prompt\necho"),
        ("generic_filler", "generic\nfiller"),
        ("voice_mismatch", "voice"),
    ]
    x_d = np.arange(len(fkeys))
    w_d = 0.36
    v4_counts = [bo4["failure_mode_histogram"][k] for k, _ in fkeys]
    v7_counts = [bo7["failure_mode_histogram"][k] for k, _ in fkeys]
    d1 = ax_d.bar(x_d - w_d / 2, v4_counts, width=w_d, color=FT_WARM_GRAY, label="Step 4 Old DPO+NLL", zorder=3)
    d2 = ax_d.bar(x_d + w_d / 2, v7_counts, width=w_d, color=FT_RED, label="Step 7 Mid-Train DPO+NLL", zorder=3)
    for bx in list(d1) + list(d2):
        h = bx.get_height()
        ax_d.text(bx.get_x() + bx.get_width() / 2, h + 1.5, f"{int(h)}", ha="center", va="bottom", fontsize=7.4, color=FT_CHARCOAL)
    ax_d.set_xticks(x_d, [lbl for _, lbl in fkeys])
    max_d = max(v4_counts + v7_counts + [20])
    ax_d.set_ylim(0, max_d * 1.24)
    ax_d.set_ylabel("Rollout count (out of 200)", fontsize=9.0, color=FT_CHARCOAL)
    ax_d.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.8, loc="upper right")
    ax_d.set_title("D. Best-of-8 Failure Mode Shift: Old vs. Mid-Train DPO+NLL", loc="left", fontsize=11, fontweight="bold", pad=8)

    fig.add_artist(plt.Line2D([0.055, 0.965], [0.972, 0.972], color=FT_CRIMSON, linewidth=3.2, transform=fig.transFigure))
    fig.text(
        0.055,
        0.935,
        "4.4B Conversational Mid-Training + Local Post-Training: Benchmark Impact",
        fontsize=15.2,
        fontweight="bold",
        color=FT_CHARCOAL,
    )
    fig.text(
        0.055,
        0.903,
        "176.2M scratch decoder (+4.4B public dialogue mid-training -> v3.1 2× SFT -> DPO+NLL) vs. 4.0B formal-prose baselines",
        fontsize=9.8,
        color=FT_MUTED,
    )
    fig.text(
        0.055,
        0.018,
        "Source: KenjiBench-20 4-way blinded Astra eval (60 items) + Best-of-8 (25×8=200 rollouts) on Apple M4 MPS BF16.",
        fontsize=8.0,
        color=FT_MUTED,
    )

    plt.subplots_adjust(left=0.062, right=0.955, top=0.845, bottom=0.088, wspace=0.22, hspace=0.35)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved FT Step 7 evaluation chart: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
