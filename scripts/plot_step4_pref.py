#!/usr/bin/env python3
"""Plot Step 4 preference optimization dashboard in Financial Times red-and-white style."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "private/reply-pilot/step9-v3_1/pref_v1/runs"
KB20_PREF_SUMMARY = ROOT / "outputs/reports/kenjibench20-step4-pref/summary.json"
BO8_STEP3_PATH = ROOT / "outputs/reports/kenjibench20-step3-ablation/best_of_8.json"
BO8_STEP4_PATH = ROOT / "outputs/reports/kenjibench20-step4-pref/best_of_8.json"
OUT_PATH = ROOT / "outputs/figures/step4_pref_ft.png"

BG_WHITE = "#FFFFFF"
FT_CRIMSON = "#990F3D"
FT_RED = "#CC0000"
FT_LIGHT_RED = "#E6A0B0"
FT_WARM_GRAY = "#B8B0A8"
FT_CHARCOAL = "#33302E"
FT_MUTED = "#66605C"
FT_GRID = "#E6E2DE"


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_WHITE)
    ax.grid(axis="y", color=FT_GRID, linewidth=0.85, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(FT_CHARCOAL)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="y", length=0, labelsize=8.5, colors=FT_MUTED)
    ax.tick_params(axis="x", length=3, labelsize=8.4, colors=FT_CHARCOAL)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": FT_CHARCOAL,
            "text.color": FT_CHARCOAL,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=200)
    fig.patch.set_facecolor(BG_WHITE)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Preference Dev Accuracy (left) & WA v3 Dev BPB (right) ---
    style_ax(ax_a)
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["left"].set_visible(False)
    ax_a2.spines["right"].set_color(FT_GRID)
    ax_a2.tick_params(axis="y", length=0, labelsize=8.2, colors=FT_MUTED)

    arm_cfg = [
        ("dpo_nll", "DPO+NLL (α=0.5)", FT_RED, "o"),
        ("simpo_nll_tuned", "SimPO+NLL (α=1.5)", FT_CRIMSON, "s"),
    ]
    handles_a, labels_a = [], []
    for arm_id, label, col, mk in arm_cfg:
        rep_p = RUNS_DIR / arm_id / "train_report.json"
        if not rep_p.is_file():
            continue
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        curve = rep["eval_curve"]
        xs = [pt["update_step"] for pt in curve]
        accs = [pt["pref_dev_acc"] * 100.0 for pt in curve]
        bpbs = [pt["whatsapp_v3_bpb"] for pt in curve]
        h1, = ax_a.plot(xs, accs, color=col, linewidth=2.3, marker=mk, markersize=5, label=f"{label} · Pref Acc (%)", zorder=4)
        h2, = ax_a2.plot(xs, bpbs, color=col, linewidth=1.6, linestyle="--", marker="^", markersize=4.5, alpha=0.85, label=f"{label} · WA BPB", zorder=3)
        handles_a.extend([h1, h2])
        labels_a.extend([h1.get_label(), h2.get_label()])

    simpo_unanchored = RUNS_DIR / "simpo_nll" / "train_report.json"
    if simpo_unanchored.is_file():
        rep_u = json.loads(simpo_unanchored.read_text(encoding="utf-8"))
        cu = rep_u["eval_curve"]
        hu, = ax_a2.plot(
            [pt["update_step"] for pt in cu],
            [pt["whatsapp_v3_bpb"] for pt in cu],
            color=FT_LIGHT_RED,
            linewidth=1.4,
            linestyle="-.",
            label="SimPO (α=0.5) · WA BPB",
            zorder=2,
        )
        handles_a.append(hu)
        labels_a.append(hu.get_label())

    h_guard = ax_a2.axhline(1.77, color=FT_WARM_GRAY, linestyle=":", linewidth=1.4, label="WA BPB guard (1.77)", zorder=2)
    handles_a.append(h_guard)
    labels_a.append(h_guard.get_label())
    ax_a.set_xticks([0, 32, 64, 96, 128, 160])
    ax_a.set_xlabel("Optimizer updates (eff_batch=16 pairs)", fontsize=9.0, color=FT_CHARCOAL)
    ax_a.set_ylabel("Pref dev accuracy (%)", fontsize=9.0, color=FT_CHARCOAL)
    ax_a2.set_ylabel("WA v3 Dev BPB (lower is better)", fontsize=8.8, color=FT_MUTED)
    ax_a.set_ylim(-2, 104)
    ax_a2.set_ylim(1.655, 1.92)
    ax_a.legend(handles_a, labels_a, frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=6.0, loc="lower right", bbox_to_anchor=(0.99, 0.02))
    ax_a.set_title("A. Preference Accuracy vs. WA BPB Guard (Step 0–160)", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel B: 3-Way KenjiBench-20 Blinded Scores ---
    style_ax(ax_b)
    kb_summary = json.loads(KB20_PREF_SUMMARY.read_text(encoding="utf-8"))
    tier2 = (kb_summary.get("tier2_judge") or {}).get("per_model", {})
    models_b = list(kb_summary["models"].keys())
    col_map_b = {
        models_b[0]: FT_WARM_GRAY,
    }
    if len(models_b) > 1:
        col_map_b[models_b[1]] = FT_CRIMSON
    if len(models_b) > 2:
        col_map_b[models_b[2]] = FT_LIGHT_RED
    disp_b = {
        "mixed_v3_1_2x": "Mixed v3.1 (2× SFT)",
        "dpo_nll": "DPO+NLL",
        "simpo_nll": "SimPO+NLL",
        "simpo_nll_tuned": "SimPO+NLL (α=1.5)",
    }
    axes_b = [("sense", "Sense"), ("voice_fidelity", "Voice Fidelity"), ("persona_honesty", "Persona Honesty")]
    x_b = np.arange(len(axes_b))
    w_b = 0.24
    off_b = (np.arange(len(models_b)) - (len(models_b) - 1) / 2.0) * w_b
    if tier2:
        for j, mid in enumerate(models_b):
            means, elo, ehi = [], [], []
            for ak, _ in axes_b:
                d = tier2[mid][ak]
                mu = d["mean"] or 0.0
                means.append(mu)
                elo.append(max(0.0, mu - (d["ci95_low"] or mu)))
                ehi.append(max(0.0, (d["ci95_high"] or mu) - mu))
            win_pct = (tier2[mid]["fourway_win_share"]["mean"] or 0.0) * 100.0
            bars = ax_b.bar(x_b + off_b[j], means, width=w_b, color=col_map_b[mid], label=f"{disp_b.get(mid, mid)} ({win_pct:.0f}%)", zorder=3)
            ax_b.errorbar(x_b + off_b[j], means, yerr=[elo, ehi], fmt="none", ecolor=FT_CHARCOAL, elinewidth=1.0, capsize=2.5, zorder=4)
            for bx, mu, hi in zip(bars, means, ehi):
                ax_b.text(bx.get_x() + bx.get_width() / 2, mu + hi + 0.05, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.4, color=FT_CHARCOAL)
        ax_b.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.5, loc="upper left")
    ax_b.set_xticks(x_b, [lbl for _, lbl in axes_b])
    ax_b.set_ylim(0, 2.35)
    ax_b.set_ylabel("Mean score (0–2, 95% clustered CI)", fontsize=9.0, color=FT_CHARCOAL)
    ax_b.set_title("B. KenjiBench-20 3-Way Astra Scores (60 Items)", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel C: Best-of-8 Before vs After ---
    style_ax(ax_c)
    bo3 = json.loads(BO8_STEP3_PATH.read_text(encoding="utf-8"))
    bo4 = json.loads(BO8_STEP4_PATH.read_text(encoding="utf-8"))
    metrics_c: list[tuple[str, float, float]] = [
        ("Acceptable\npass@1", bo3["pass_at_1_acceptable"]["mean"] * 100.0, bo4["pass_at_1_acceptable"]["mean"] * 100.0),
        ("Acceptable\npass@8", bo3["pass_at_8_acceptable"] * 100.0, bo4["pass_at_8_acceptable"] * 100.0),
        ("Mean Sense\n@1 (% of 2)", bo3["mean_sense_at_1"]["mean"] / 2.0 * 100.0, bo4["mean_sense_at_1"]["mean"] / 2.0 * 100.0),
        ("Tier-1 Clean\n@1", bo3["tier1_clean_at_1"] * 100.0, bo4["tier1_clean_at_1"] * 100.0),
    ]
    x_c = np.arange(len(metrics_c))
    w_c = 0.34
    b1 = ax_c.bar(x_c - w_c / 2, [m[1] for m in metrics_c], width=w_c, color=FT_WARM_GRAY, label=f"Step 3 SFT ({bo3['model_id']})", zorder=3)
    b2 = ax_c.bar(x_c + w_c / 2, [m[2] for m in metrics_c], width=w_c, color=FT_CRIMSON, label=f"Step 4 ({disp_b.get(bo4['model_id'], bo4['model_id'])})", zorder=3)
    for bx in list(b1) + list(b2):
        h = bx.get_height()
        ax_c.text(bx.get_x() + bx.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=FT_CHARCOAL)
    ax_c.set_xticks(x_c, [m[0] for m in metrics_c])
    ax_c.set_ylim(0, 118)
    ax_c.set_ylabel("Percentage (%)", fontsize=9.0, color=FT_CHARCOAL)
    ax_c.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.8, loc="upper left")
    ax_c.set_title("C. Best-of-8 Gate: Step 3 SFT vs. Step 4 Winner (25 × 8)", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel D: Failure Mode Shift (200 Rollouts) ---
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
    v3_counts = [bo3["failure_mode_histogram"][k] for k, _ in fkeys]
    v4_counts = [bo4["failure_mode_histogram"][k] for k, _ in fkeys]
    d1 = ax_d.bar(x_d - w_d / 2, v3_counts, width=w_d, color=FT_WARM_GRAY, label=bo3["model_id"], zorder=3)
    d2 = ax_d.bar(x_d + w_d / 2, v4_counts, width=w_d, color=FT_RED, label=disp_b.get(bo4["model_id"], bo4["model_id"]), zorder=3)
    for bx in list(d1) + list(d2):
        h = bx.get_height()
        ax_d.text(bx.get_x() + bx.get_width() / 2, h + 1.4, f"{int(h)}", ha="center", va="bottom", fontsize=7.4, color=FT_CHARCOAL)
    ax_d.set_xticks(x_d, [lbl for _, lbl in fkeys])
    max_d = max(v3_counts + v4_counts + [20])
    ax_d.set_ylim(0, max_d * 1.24)
    ax_d.set_ylabel("Rollout count (out of 200)", fontsize=9.0, color=FT_CHARCOAL)
    ax_d.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.8, loc="upper right")
    ax_d.set_title("D. Best-of-8 Failure Mode Shift (200 Rollouts)", loc="left", fontsize=11, fontweight="bold", pad=8)

    fig.add_artist(plt.Line2D([0.055, 0.965], [0.972, 0.972], color=FT_CRIMSON, linewidth=3.2, transform=fig.transFigure))
    fig.text(0.055, 0.935, "Step 4 Contrastive Preference Optimization: DPO+NLL vs. SimPO+NLL", fontsize=15.5, fontweight="bold", color=FT_CHARCOAL)
    fig.text(
        0.055,
        0.903,
        "Matched 160-update local MPS BF16 runs from mixed_v3_1_2x evaluated on KenjiBench-20 and Best-of-8 (25×8)",
        fontsize=10.0,
        color=FT_MUTED,
    )
    fig.text(
        0.055,
        0.018,
        "Source: Local M4 MPS BF16 runs (lr=1e-5, wd=0.05, beta=2.0, alpha_nll=0.5, eff_batch=16) + KenjiBench-20 & Best-of-8 Astra blinded eval.",
        fontsize=8.0,
        color=FT_MUTED,
    )

    plt.subplots_adjust(left=0.062, right=0.945, top=0.845, bottom=0.088, wspace=0.25, hspace=0.35)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved FT preference chart: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
