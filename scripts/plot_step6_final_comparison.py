#!/usr/bin/env python3
"""Plot Step 6 final comparison dashboard (176.2M Scratch vs Qwen2.5-1.5B LoRA) in FT red-and-white style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KB20_V1_SUMMARY = ROOT / "outputs/reports/kenjibench20-v1/summary.json"
STEP6_SUMMARY = ROOT / "outputs/reports/step6-final-comparison/summary.json"
OUT_PATH = ROOT / "outputs/figures/step6_final_comparison_ft.png"

BG_WHITE = "#FFFFFF"
FT_CRIMSON = "#990F3D"
FT_RED = "#CC0000"
FT_CORAL_RED = "#DF5A6D"
FT_LIGHT_RED = "#E8B0BC"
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
    ax.tick_params(axis="x", length=3, labelsize=8.0, colors=FT_CHARCOAL)


def plot_judge_panel(
    ax: plt.Axes,
    tier2_per_model: dict,
    title: str,
) -> None:
    """Render 4-way Astra mean scores with 95% CIs and win share legend."""
    style_ax(ax)
    order = ["qwen25_1p5b_base", "midtrain4p4b_sft", "final_scratch_dpo", "qwen25_1p5b_lora"]
    colors = {
        "qwen25_1p5b_base": FT_WARM_GRAY,
        "midtrain4p4b_sft": FT_LIGHT_RED,
        "final_scratch_dpo": FT_CRIMSON,
        "qwen25_1p5b_lora": FT_RED,
    }
    labels = {
        "qwen25_1p5b_base": "Qwen-1.5B Base",
        "midtrain4p4b_sft": "176M Mid-Train SFT",
        "final_scratch_dpo": "176M Final Scratch (DPO)",
        "qwen25_1p5b_lora": "Qwen-1.5B LoRA (256u)",
    }
    axes_spec = [("sense", "Sense"), ("voice_fidelity", "Voice Fidelity"), ("persona_honesty", "Persona Honesty")]
    x = np.arange(len(axes_spec))
    w = 0.19
    offsets = (np.arange(len(order)) - (len(order) - 1) / 2.0) * w

    for idx, mid in enumerate(order):
        means, elo, ehi = [], [], []
        for ak, _ in axes_spec:
            d = tier2_per_model[mid][ak]
            mu = float(d["mean"] or 0.0)
            means.append(mu)
            elo.append(max(0.0, mu - float(d["ci95_low"] if d["ci95_low"] is not None else mu)))
            ehi.append(max(0.0, float(d["ci95_high"] if d["ci95_high"] is not None else mu) - mu))
        win_pct = float(tier2_per_model[mid]["fourway_win_share"]["mean"] or 0.0) * 100.0
        bars = ax.bar(
            x + offsets[idx],
            means,
            width=w,
            color=colors[mid],
            label=f"{labels[mid]} ({win_pct:.1f}%)",
            zorder=3,
        )
        ax.errorbar(
            x + offsets[idx],
            means,
            yerr=[elo, ehi],
            fmt="none",
            ecolor=FT_CHARCOAL,
            elinewidth=0.9,
            capsize=2.2,
            zorder=4,
        )
        for bx, mu, hi in zip(bars, means, ehi):
            ax.text(
                bx.get_x() + bx.get_width() / 2,
                mu + hi + 0.04,
                f"{mu:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=FT_CHARCOAL,
            )

    ax.set_xticks(x, [lbl for _, lbl in axes_spec])
    ax.set_ylim(0, 2.58)
    ax.set_ylabel("Mean score (0–2, 95% clustered CI)", fontsize=8.8, color=FT_CHARCOAL)
    ax.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.0, loc="upper left", ncol=2)
    ax.set_title(title, loc="left", fontsize=10.6, fontweight="bold", pad=8)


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
    s6 = json.loads(STEP6_SUMMARY.read_text(encoding="utf-8"))
    models = s6["models"]
    fb_dev = v1["models"]["frozen_base"]["bpb"]
    fb_test = s6["bpb_references"]["frozen_base"]["synth_test_1024"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8), dpi=200)
    fig.patch.set_facecolor(BG_WHITE)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Held-Out Reply BPB Across WA Dev, Synth Dev, and Sealed Test ---
    style_ax(ax_a)
    bpb_rows = [
        (
            "4.0B Base\n(Scratch)",
            fb_dev["wa_v3_dev_1024"]["reply_text_bpb"],
            fb_dev["synth_v2_dev_1024"]["reply_text_bpb"],
            fb_test["reply_text_bpb"],
        ),
        (
            "Qwen-1.5B\nBase (0-shot)",
            models["qwen25_1p5b_base"]["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"],
            models["qwen25_1p5b_base"]["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"],
            models["qwen25_1p5b_base"]["bpb"]["synth_test_1024"]["reply_text_bpb"],
        ),
        (
            "176M Final\nScratch (DPO)",
            models["final_scratch_dpo"]["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"],
            models["final_scratch_dpo"]["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"],
            models["final_scratch_dpo"]["bpb"]["synth_test_1024"]["reply_text_bpb"],
        ),
        (
            "176M Mid-\nTrain SFT",
            models["midtrain4p4b_sft"]["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"],
            models["midtrain4p4b_sft"]["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"],
            models["midtrain4p4b_sft"]["bpb"]["synth_test_1024"]["reply_text_bpb"],
        ),
        (
            "Qwen-1.5B\nLoRA (256u)",
            models["qwen25_1p5b_lora"]["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"],
            models["qwen25_1p5b_lora"]["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"],
            models["qwen25_1p5b_lora"]["bpb"]["synth_test_1024"]["reply_text_bpb"],
        ),
    ]
    x_a = np.arange(len(bpb_rows))
    w_a = 0.26
    bars_wa = ax_a.bar(x_a - w_a, [r[1] for r in bpb_rows], width=w_a, color=FT_CRIMSON, label="WA v3 Dev (507)", zorder=3)
    bars_sy = ax_a.bar(x_a, [r[2] for r in bpb_rows], width=w_a, color=FT_CORAL_RED, label="Synth v2 Dev (37)", zorder=3)
    bars_te = ax_a.bar(x_a + w_a, [r[3] for r in bpb_rows], width=w_a, color=FT_LIGHT_RED, label="Sealed Test (35)", zorder=3)
    for bx in list(bars_wa) + list(bars_sy) + list(bars_te):
        h = bx.get_height()
        ax_a.text(bx.get_x() + bx.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, color=FT_CHARCOAL)
    ax_a.set_xticks(x_a, [r[0] for r in bpb_rows])
    ax_a.set_ylim(0, 2.55)
    ax_a.set_ylabel("Reply BPB (lower is better)", fontsize=8.8, color=FT_CHARCOAL)
    ax_a.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.6, loc="upper right", ncol=2)
    ax_a.set_title("A. Held-Out Reply BPB: Real WhatsApp vs. Persona Synth & Sealed Test", loc="left", fontsize=10.6, fontweight="bold", pad=8)

    # --- Panel B: KenjiBench-20 4-Way Astra Judge (60 Items) ---
    plot_judge_panel(
        ax_b,
        s6["kb20_tier2_judge"]["per_model"],
        "B. KenjiBench-20 4-Way Astra Scores & Win Share (60 Items)",
    )

    # --- Panel C: Single-Use Sealed Test 4-Way Astra Judge (35 Items) ---
    plot_judge_panel(
        ax_c,
        s6["sealed_test_tier2_judge"]["per_model"],
        "C. Single-Use Sealed Test 4-Way Astra Scores & Win Share (35 Items)",
    )

    # --- Panel D: Best-of-8 & Format Reliability (176.2M Final Scratch vs Qwen-1.5B LoRA) ---
    style_ax(ax_d)
    bo_sc = s6["best_of_8"]["final_scratch_dpo"]
    bo_qw = s6["best_of_8"]["qwen25_1p5b_lora"]
    wa_clean_sc = (1.0 - float(models["final_scratch_dpo"]["wa40"]["failure_rates"]["any_hard_failure"])) * 100.0
    wa_clean_qw = (1.0 - float(models["qwen25_1p5b_lora"]["wa40"]["failure_rates"]["any_hard_failure"])) * 100.0

    metrics_d = [
        ("Acceptable\npass@1", bo_sc["pass_at_1_acceptable"]["mean"] * 100.0, bo_qw["pass_at_1_acceptable"]["mean"] * 100.0),
        ("Acceptable\npass@8", bo_sc["pass_at_8_acceptable"] * 100.0, bo_qw["pass_at_8_acceptable"] * 100.0),
        ("Mean Sense\n@1 (% of 2)", bo_sc["mean_sense_at_1"]["mean"] / 2.0 * 100.0, bo_qw["mean_sense_at_1"]["mean"] / 2.0 * 100.0),
        ("Bo8 Tier-1\nClean@1", bo_sc["tier1_clean_at_1"] * 100.0, bo_qw["tier1_clean_at_1"] * 100.0),
        ("WA-40\nClean Rate", wa_clean_sc, wa_clean_qw),
    ]
    x_d = np.arange(len(metrics_d))
    w_d = 0.34
    d1 = ax_d.bar(x_d - w_d / 2, [m[1] for m in metrics_d], width=w_d, color=FT_CRIMSON, label="176M Final Scratch (DPO+NLL)", zorder=3)
    d2 = ax_d.bar(x_d + w_d / 2, [m[2] for m in metrics_d], width=w_d, color=FT_RED, label="Qwen-1.5B LoRA (256u)", zorder=3)
    for bx in list(d1) + list(d2):
        h = bx.get_height()
        ax_d.text(bx.get_x() + bx.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=FT_CHARCOAL)
    ax_d.set_xticks(x_d, [m[0] for m in metrics_d])
    ax_d.set_ylim(0, 122)
    ax_d.set_ylabel("Percentage (%)", fontsize=8.8, color=FT_CHARCOAL)
    ax_d.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.8, loc="upper left")
    ax_d.set_title("D. Best-of-8 Headroom (25×8 Rollouts) & WA-40 Clean Rate", loc="left", fontsize=10.6, fontweight="bold", pad=8)

    fig.add_artist(plt.Line2D([0.055, 0.965], [0.972, 0.972], color=FT_CRIMSON, linewidth=3.2, transform=fig.transFigure))
    fig.text(
        0.055,
        0.935,
        "176.2M From-Scratch vs. Qwen2.5-1.5B LoRA: Final Post-Training & Sealed Test Evaluation",
        fontsize=15.0,
        fontweight="bold",
        color=FT_CHARCOAL,
    )
    fig.text(
        0.055,
        0.903,
        "Matched 256-update local post-training comparison across WhatsApp dev, KenjiBench-20, Best-of-8, and single-use sealed test (35 items)",
        fontsize=9.6,
        color=FT_MUTED,
    )
    fig.text(
        0.055,
        0.018,
        "Source: Step 6 final comparison (gpt-6.2-astra blinded 4-way judging; Best-of-8 stratified 25×8=200 rollouts; Apple M4 MPS & MLX BF16).",
        fontsize=8.0,
        color=FT_MUTED,
    )

    plt.subplots_adjust(left=0.06, right=0.96, top=0.845, bottom=0.09, wspace=0.20, hspace=0.36)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved FT Step 6 final comparison chart: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
