#!/usr/bin/env python3
"""Build privacy-safe NotebookLM source pack (4 briefs, 2 new FT figures, 7-page FT Visual Atlas PDF)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs/figures"
NB_DIR = ROOT / "docs/notebooklm"

BG_WHITE = "#FFFFFF"
FT_CRIMSON = "#990F3D"
FT_RED = "#CC0000"
FT_LIGHT_RED = "#E6A0B0"
FT_TINT_CLOUD = "#F7F5F2"
FT_TINT_LOCAL = "#FDF6F7"
FT_WARM_GRAY = "#B8B0A8"
FT_CHARCOAL = "#262322"
FT_MUTED = "#66605C"
FT_GRID = "#E6E2DE"


def read_json(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_verified_metrics() -> dict[str, Any]:
    r_3_7 = read_json("outputs/reports/sweep-3_7m-250m/results.json")
    r_21_100 = read_json("outputs/reports/scratch-reference-100m/results.json")
    r_31_100 = read_json("outputs/reports/scratch-depth-100m/results.json")
    r_54_100 = read_json("outputs/reports/scratch-width-100m/results.json")
    r_21_450 = read_json("outputs/reports/overnight-10l-21m-450m/results.json")
    r_4b = read_json("outputs/reports/runpod-176m-4b-es-v1/results.json")
    b_4b = read_json("outputs/reports/runpod-176m-4b-es-v1/benchmark.json")
    kb_v1 = read_json("outputs/reports/kenjibench20-v1/summary.json")
    kb_s3 = read_json("outputs/reports/kenjibench20-step3-ablation/summary.json")
    bo8_s3 = read_json("outputs/reports/kenjibench20-step3-ablation/best_of_8.json")
    ret_s3 = read_json("outputs/reports/kenjibench20-step3-winner-retention/summary.json")
    kb_s4 = read_json("outputs/reports/kenjibench20-step4-pref/summary.json")
    bo8_s4 = read_json("outputs/reports/kenjibench20-step4-pref/best_of_8.json")
    ret_s4 = read_json("outputs/reports/kenjibench20-step4-winner-retention/summary.json")
    step5 = read_json("outputs/reports/step5-midtrain-prep/summary.json")
    cfg_4b = read_json("configs/runpod_176m_4b.json")
    cfg_s5 = read_json("configs/runpod_176m_midtrain_conv_2b.json")

    return {
        "3_7m_250m": r_3_7,
        "21m_100m": r_21_100,
        "31_6m_100m": r_31_100,
        "54_8m_100m": r_54_100,
        "21m_450m": r_21_450,
        "4b": r_4b,
        "4b_bench": b_4b,
        "kb_v1": kb_v1,
        "kb_s3": kb_s3,
        "bo8_s3": bo8_s3,
        "ret_s3": ret_s3,
        "kb_s4": kb_s4,
        "bo8_s4": bo8_s4,
        "ret_s4": ret_s4,
        "step5": step5,
        "cfg_4b": cfg_4b,
        "cfg_s5": cfg_s5,
    }


def apply_rc_params() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": FT_CHARCOAL,
            "text.color": FT_CHARCOAL,
        }
    )


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    *,
    facecolor: str = BG_WHITE,
    edgecolor: str = FT_WARM_GRAY,
    lw: float = 1.4,
    title_color: str = FT_CHARCOAL,
    title_size: float = 9.6,
    sub_size: float = 8.0,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.35,rounding_size=1.4",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
            parse_math=False,
        )
        ax.text(
            cx,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=FT_MUTED,
            zorder=4,
            parse_math=False,
        )
    else:
        ax.text(
            cx,
            y + h * 0.5,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
            parse_math=False,
        )


def draw_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = FT_CHARCOAL, lw: float = 1.6) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=5,
    )


def plot_architecture_privacy_ft(m: dict[str, Any]) -> Path:
    apply_rc_params()
    s5_manifests = m["step5"]["source_manifests"]
    total_pool_b = sum(v["counts"]["train_total_tokens"] for v in s5_manifests.values()) / 1e9
    bench = m["4b_bench"]
    r4b = m["4b"]
    cost_4b = (r4b["run"]["elapsed_seconds"] / 3600.0) * float(bench["gpu_hourly_usd"])
    cost_s5_2b = next(c["est_usd_elapsed"] for c in m["step5"]["runpod_cost_projections"] if c["tokens_m"] == 2000)

    fig = plt.figure(figsize=(14.0, 8.0), dpi=220)
    fig.patch.set_facecolor(BG_WHITE)
    ax = fig.add_axes([0.025, 0.065, 0.95, 0.785])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Left and Right Zone Enclosures
    cloud_bg = FancyBboxPatch((1.5, 4.0), 42.5, 91.5, boxstyle="round,pad=0.4,rounding_size=2.0", facecolor=FT_TINT_CLOUD, edgecolor=FT_WARM_GRAY, linewidth=1.2, zorder=1)
    local_bg = FancyBboxPatch((54.5, 4.0), 44.0, 91.5, boxstyle="round,pad=0.4,rounding_size=2.0", facecolor=FT_TINT_LOCAL, edgecolor=FT_LIGHT_RED, linewidth=1.2, zorder=1)
    ax.add_patch(cloud_bg)
    ax.add_patch(local_bg)

    ax.text(22.75, 92.2, "CLOUD TRACK · RUNPOD 1× L40S (100% PUBLIC DATA)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=FT_CHARCOAL, zorder=2, parse_math=False)
    ax.text(76.5, 92.2, "LOCAL TRACK · APPLE M4 16GB (PRIVATE + PERSONAL)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=FT_CRIMSON, zorder=2, parse_math=False)

    # Cloud Track Boxes
    draw_box(
        ax, 4.0, 71.5, 37.5, 14.5,
        f"Public Spanish Token Pool ({total_pool_b:.2f}B Tokens, {sum(v['n_shards'] for v in s5_manifests.values())} Shards)",
        "FineWeb2-HQ 3.74B · ChatSubs 630M · MADLAD es-419 540M · Wiki 512M · WildChat 20M · OASST 9M",
        edgecolor=FT_WARM_GRAY, title_size=9.2, sub_size=7.4,
    )
    draw_arrow(ax, 22.75, 71.5, 22.75, 66.2, color=FT_MUTED)

    draw_box(
        ax, 4.0, 52.2, 37.5, 13.5,
        "ByteBPE-8k v2 Tokenizer (Lossless UTF-8, 8,192 Vocab)",
        "Zero <UNK> tokens · Preserves accents, jajaja/hahaha & newlines · 3.82 B/tok web, 2.41 B/tok WA",
        edgecolor=FT_WARM_GRAY, title_size=9.2, sub_size=7.5,
    )
    draw_arrow(ax, 22.75, 52.2, 22.75, 46.8, color=FT_MUTED)

    draw_box(
        ax, 4.0, 32.5, 37.5, 13.8,
        "ModernDecoder 176.2M (Trained From Random Weights)",
        "24 Layers · Width 768 · 12 Attention Heads · SwiGLU 2,048 · RoPE 1,024 · Pre-RMSNorm · Tied Emb",
        edgecolor=FT_CHARCOAL, lw=1.6, title_size=9.2, sub_size=7.4,
    )
    draw_arrow(ax, 22.75, 32.5, 22.75, 27.0, color=FT_CRIMSON, lw=1.8)

    draw_box(
        ax, 4.0, 10.5, 37.5, 16.0,
        f"Two-Stage Cloud WSD Pretraining (${cost_4b:.2f} Done + ~${cost_s5_2b:.2f} Next)",
        f"Step 8 Done: 4.0B tokens ({bench['tokens_per_sec']:,.0f} tok/s, 17.9h) -> Web BPB 1.014, OASST 0.702\n"
        "Step 5/6 Ready: +2.0B conversational WSD (50–60% ChatSubs + 12–15% es-419 + replay)",
        edgecolor=FT_CRIMSON, lw=2.0, title_color=FT_CRIMSON, title_size=9.2, sub_size=7.3,
    )

    # Privacy Firewall Divider
    ax.plot([49.25, 49.25], [3.5, 96.0], color=FT_RED, linestyle="--", linewidth=2.2, zorder=2)
    ax.text(
        49.25, 81.5,
        "PRIVACY\nFIREWALL\n\nZero private/\ndata ever\ntouches cloud",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=FT_RED,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=BG_WHITE, edgecolor=FT_RED, linewidth=1.4),
        zorder=6, parse_math=False,
    )

    # Firewall Crossing Bridge (midpoint from 41.9,18.5 to 56.6,78.5 is 49.25,48.5)
    draw_arrow(ax, 41.9, 18.5, 56.6, 78.5, color=FT_CRIMSON, lw=2.0)
    ax.text(
        49.25, 48.5,
        "Frozen Public\nWeights Only\n(model.pt\nSHA-256 verified)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=FT_CRIMSON,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_WHITE, edgecolor=FT_CRIMSON, linewidth=1.3),
        zorder=6, parse_math=False,
    )

    # Local Track Boxes
    draw_box(
        ax, 57.0, 71.5, 39.0, 14.5,
        "Strict Local Training Data (Zero RAG at Inference)",
        "WhatsApp v3: 3,518 clean (>3h splits, 0 placeholders) + Codex NO-RAG Persona-Synth v2 (396, 46 facts)",
        edgecolor=FT_CRIMSON, lw=1.6, title_color=FT_CRIMSON, title_size=9.1, sub_size=7.3,
    )
    draw_arrow(ax, 76.5, 71.5, 76.5, 66.2, color=FT_CRIMSON)

    draw_box(
        ax, 57.0, 52.2, 39.0, 13.5,
        "Step 3 · Masked Reply SFT (mixed_v3_1_2x Winner)",
        "Loss computed ONLY on <REPLY> + EOS · WA v3 BPB 1.696 · 0.0% WA-40 fails · Best-of-8 pass@1 11.5%",
        edgecolor=FT_WARM_GRAY, lw=1.5, title_size=9.1, sub_size=7.4,
    )
    draw_arrow(ax, 76.5, 52.2, 76.5, 46.8, color=FT_CRIMSON)

    draw_box(
        ax, 57.0, 32.5, 39.0, 13.8,
        "Step 4 · Contrastive Preference Alignment (DPO + NLL)",
        "Repetition -61.5% (26 to 10/200) · pass@1: 11.5% to 19.5%\nKenjiBench Sense 0.767 · 40% ceiling unreachable -> Step 5/6",
        edgecolor=FT_RED, lw=1.9, title_color=FT_RED, title_size=9.1, sub_size=7.3,
    )
    draw_arrow(ax, 66.5, 32.5, 66.5, 27.0, color=FT_MUTED)
    draw_arrow(ax, 86.5, 32.5, 86.5, 27.0, color=FT_MUTED)

    draw_box(
        ax, 57.0, 12.5, 18.8, 14.0,
        "KenjiBench-20 + Bo8",
        "20 tasks × 3 seeds + 25×8\nTier-1 rules + Astra blind judge",
        edgecolor=FT_WARM_GRAY, title_size=8.6, sub_size=7.1,
    )
    draw_box(
        ax, 77.2, 12.5, 18.8, 14.0,
        "Local Playground UI",
        "FastAPI (backend/) +\nNext.js 16 (web/) track",
        edgecolor=FT_WARM_GRAY, title_size=8.6, sub_size=7.1,
    )

    ax.text(
        76.5, 7.2,
        "Final Comparison Benchmark (Kept Last): Qwen2.5-1.5B LoRA on identical local & sealed splits",
        ha="center", va="center", fontsize=8.0, style="italic", color=FT_MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_WHITE, edgecolor=FT_WARM_GRAY, linewidth=1.0),
        zorder=4, parse_math=False,
    )

    fig.add_artist(plt.Line2D([0.028, 0.972], [0.968, 0.968], color=FT_CRIMSON, linewidth=3.4, transform=fig.transFigure))
    fig.text(0.028, 0.927, "Reply Transformer Architecture & Strict Cloud-to-Local Privacy Firewall", fontsize=16.0, fontweight="bold", color=FT_CHARCOAL, parse_math=False)
    fig.text(0.028, 0.893, "From-scratch 176.2M Spanish decoder pretrained strictly on public corpora; personal WhatsApp & Codex persona tuning stays 100% on Mac", fontsize=10.1, color=FT_MUTED, parse_math=False)
    fig.text(0.028, 0.022, "Source: Reply Transformer codebase (modern_decoder.py, configs/runpod_176m_*.json, kenjibench20-step4-pref, step5-midtrain-prep).", fontsize=8.2, color=FT_MUTED, parse_math=False)

    out_path = FIG_DIR / "project_architecture_privacy_ft.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG_WHITE)
    plt.close(fig)
    return out_path


def plot_full_arc_ft(m: dict[str, Any]) -> Path:
    apply_rc_params()

    # Exact scaling metrics
    bpb_3_7 = float(m["3_7m_250m"]["run"]["best_dev_bits_per_utf8_byte"])
    bpb_21_100 = float(m["21m_100m"]["final_public_eval"]["web_dev"]["dev_bits_per_utf8_byte"])
    bpb_31_100 = float(m["31_6m_100m"]["final_public_eval"]["web_dev"]["dev_bits_per_utf8_byte"])
    bpb_54_100 = float(m["54_8m_100m"]["final_public_eval"]["web_dev"]["dev_bits_per_utf8_byte"])
    bpb_21_450 = float(m["21m_450m"]["final_public_eval"]["web_dev"]["dev_bits_per_utf8_byte"])
    curve_4b = m["4b"]["run"]["curve"]
    bpb_176_1b = float(curve_4b[0]["web_256_bpb"])
    bpb_176_4b_256 = float(curve_4b[-1]["web_256_bpb"])
    bpb_176_4b_1024 = float(curve_4b[-1]["web_1024_bpb"])

    scale_rows = [
        ("3.7M\n250M (v1)", bpb_3_7, FT_WARM_GRAY),
        ("21.0M\n100M (v2)", bpb_21_100, FT_WARM_GRAY),
        ("31.6M\n100M (v2)", bpb_31_100, FT_WARM_GRAY),
        ("54.8M\n100M (v2)", bpb_54_100, FT_WARM_GRAY),
        ("21.0M\n450M (v2)", bpb_21_450, FT_LIGHT_RED),
        ("176.2M\n1.0B @256", bpb_176_1b, FT_CRIMSON),
        ("176.2M\n4.0B @256", bpb_176_4b_256, FT_CRIMSON),
        ("176.2M\n4.0B @1024", bpb_176_4b_1024, FT_RED),
    ]

    # Exact strictly comparable post-training milestone progression
    kb_base = m["kb_v1"]["models"]["frozen_base"]
    kb_sft = m["kb_s3"]["models"]["mixed_v3_1_2x"]
    kb_dpo = m["kb_s4"]["models"]["dpo_nll"]
    bo8_sft = m["bo8_s3"]
    bo8_dpo = m["bo8_s4"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.0, 7.4), dpi=220)
    fig.patch.set_facecolor(BG_WHITE)

    # Panel A
    ax_a.set_facecolor(BG_WHITE)
    ax_a.grid(axis="y", color=FT_GRID, linewidth=0.85, zorder=0)
    ax_a.grid(axis="x", visible=False)
    for sp in ("top", "right", "left"):
        ax_a.spines[sp].set_visible(False)
    ax_a.spines["bottom"].set_color(FT_CHARCOAL)
    ax_a.tick_params(axis="y", length=0, labelsize=8.4, colors=FT_MUTED)
    ax_a.tick_params(axis="x", length=3, labelsize=7.6, colors=FT_CHARCOAL)

    x_a = np.arange(len(scale_rows))
    vals_a = [v for _, v, _ in scale_rows]
    cols_a = [c for _, _, c in scale_rows]
    bars_a = ax_a.bar(x_a, vals_a, width=0.58, color=cols_a, zorder=3)
    for bx, v in zip(bars_a, vals_a):
        ax_a.text(bx.get_x() + bx.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=FT_CHARCOAL, parse_math=False)
    ax_a.set_xticks(x_a, [lbl for lbl, _, _ in scale_rows])
    ax_a.set_ylim(0.75, 1.78)
    ax_a.set_ylabel("FineWeb2 ES dev bits/UTF-8 byte (lower is better)", fontsize=8.8, color=FT_CHARCOAL)
    ax_a.set_title("A. From-Scratch Pretraining Scaling Arc (Mac M4 to RunPod 4B)", loc="left", fontsize=11.0, fontweight="bold", pad=10, parse_math=False)
    ax_a.annotate(
        f"-36.7% BPB overall\n({bpb_3_7:.3f} to {bpb_176_4b_1024:.3f})",
        xy=(7, bpb_176_4b_1024 + 0.06),
        xytext=(4.3, 1.56),
        fontsize=8.3,
        fontweight="bold",
        color=FT_CRIMSON,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_WHITE, edgecolor=FT_CRIMSON, linewidth=1.2),
        arrowprops=dict(arrowstyle="->", color=FT_CRIMSON, lw=1.4, connectionstyle="arc3,rad=-0.18"),
    )

    # Panel B: Three clean aligned stages across 4 objective rates/metrics (normalized or clear %)
    ax_b.set_facecolor(BG_WHITE)
    ax_b.grid(axis="y", color=FT_GRID, linewidth=0.85, zorder=0)
    ax_b.grid(axis="x", visible=False)
    for sp in ("top", "right", "left"):
        ax_b.spines[sp].set_visible(False)
    ax_b.spines["bottom"].set_color(FT_CHARCOAL)
    ax_b.tick_params(axis="y", length=0, labelsize=8.4, colors=FT_MUTED)
    ax_b.tick_params(axis="x", length=3, labelsize=8.0, colors=FT_CHARCOAL)

    groups = [
        "WA-40 Hard\nFail Rate (lower)",
        "Tier-1 Clean\n@1 Bo8 (higher)",
        "Acceptable\npass@1 (higher)",
        "Acceptable\npass@8 (higher)",
    ]
    base_vals = [kb_base["wa40"]["failure_rates"]["any_hard_failure"] * 100.0, np.nan, np.nan, np.nan]
    sft_vals = [
        kb_sft["wa40"]["failure_rates"]["any_hard_failure"] * 100.0,
        bo8_sft["tier1_clean_at_1"] * 100.0,
        bo8_sft["pass_at_1_acceptable"]["mean"] * 100.0,
        bo8_sft["pass_at_8_acceptable"] * 100.0,
    ]
    dpo_vals = [
        kb_dpo["wa40"]["failure_rates"]["any_hard_failure"] * 100.0,
        bo8_dpo["tier1_clean_at_1"] * 100.0,
        bo8_dpo["pass_at_1_acceptable"]["mean"] * 100.0,
        bo8_dpo["pass_at_8_acceptable"] * 100.0,
    ]

    x_b = np.arange(len(groups))
    w = 0.25
    b1 = ax_b.bar(x_b - w, [0 if np.isnan(v) else v for v in base_vals], width=w, color=FT_WARM_GRAY, label="Step 8 Frozen Base (4.0B)", zorder=3)
    b2 = ax_b.bar(x_b, sft_vals, width=w, color=FT_CRIMSON, label="Step 3 Masked SFT (mixed_v3_1_2x)", zorder=3)
    b3 = ax_b.bar(x_b + w, dpo_vals, width=w, color=FT_RED, label="Step 4 Preference (DPO+NLL)", zorder=3)

    # Hide zero placeholders on non-Bo8 frozen base bars and annotate cleanly
    for idx, bx in enumerate(b1):
        if np.isnan(base_vals[idx]):
            bx.set_visible(False)
        else:
            ax_b.text(bx.get_x() + bx.get_width() / 2, base_vals[idx] + 1.8, f"{base_vals[idx]:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=FT_MUTED, parse_math=False)

    for bx, v in zip(b2, sft_vals):
        ax_b.text(bx.get_x() + bx.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=FT_CRIMSON, parse_math=False)
    for bx, v in zip(b3, dpo_vals):
        ax_b.text(bx.get_x() + bx.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=FT_RED, parse_math=False)

    ax_b.set_xticks(x_b, groups)
    ax_b.set_ylim(0, 114)
    ax_b.set_ylabel("Percentage of evaluated outputs (%)", fontsize=8.8, color=FT_CHARCOAL)
    ax_b.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.6, loc="upper left")
    ax_b.set_title("B. Post-Training Breakthroughs & Remaining Ceiling", loc="left", fontsize=11.0, fontweight="bold", pad=10, parse_math=False)

    ax_b.text(
        0.97, 0.72,
        f"DPO+NLL Gains vs. Step 3 SFT:\n"
        f"• pass@1: {bo8_sft['pass_at_1_acceptable']['mean']*100:.1f}% to {bo8_dpo['pass_at_1_acceptable']['mean']*100:.1f}%\n"
        f"• Repetition: {bo8_sft['failure_mode_histogram']['repetition']} to {bo8_dpo['failure_mode_histogram']['repetition']}/200 (-61.5%)\n"
        f"• Mean Sense@1: {bo8_sft['mean_sense_at_1']['mean']:.3f} to {bo8_dpo['mean_sense_at_1']['mean']:.3f}\n"
        f"Ceiling: {100 - bo8_dpo['pass_at_8_acceptable']*100:.0f}% unreachable ({bo8_dpo['failure_mode_histogram']['semantic_drift']}/200 drift)",
        transform=ax_b.transAxes, ha="right", va="top", fontsize=7.6, color=FT_CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=FT_TINT_LOCAL, edgecolor=FT_LIGHT_RED, linewidth=1.1),
        parse_math=False,
    )

    fig.add_artist(plt.Line2D([0.045, 0.968], [0.966, 0.966], color=FT_CRIMSON, linewidth=3.4, transform=fig.transFigure))
    fig.text(0.045, 0.926, "Reply Transformer Scaling & Post-Training Progress Trajectory", fontsize=15.8, fontweight="bold", color=FT_CHARCOAL, parse_math=False)
    fig.text(0.045, 0.892, "Pretraining compression dropped 36.7% from Mac sweeps to RunPod 4.0B; SFT & DPO+NLL eliminated hard failures and raised grounded pass@1 to 19.5%", fontsize=9.8, color=FT_MUTED, parse_math=False)
    fig.text(0.045, 0.022, "Source: Verified JSON reports across sweep-3_7m, scratch-*-100m, overnight-450m, runpod-176m-4b-es-v1, kenjibench20-step3-ablation, and kenjibench20-step4-pref.", fontsize=8.0, color=FT_MUTED, parse_math=False)

    plt.subplots_adjust(left=0.068, right=0.968, top=0.825, bottom=0.12, wspace=0.22)
    out_path = FIG_DIR / "project_full_arc_ft.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG_WHITE)
    plt.close(fig)
    return out_path


def build_visual_atlas_pdf(slides: list[tuple[str, str, Path]], out_pdf: Path) -> None:
    apply_rc_params()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    total = len(slides)
    with PdfPages(out_pdf) as pdf:
        for idx, (header, takeaway, img_path) in enumerate(slides, start=1):
            fig = plt.figure(figsize=(11.0, 6.5), dpi=200)
            fig.patch.set_facecolor(BG_WHITE)
            fig.add_artist(plt.Line2D([0.035, 0.965], [0.955, 0.955], color=FT_CRIMSON, linewidth=2.6, transform=fig.transFigure))
            fig.text(0.035, 0.922, f"VISUAL {idx:02d} / {total:02d}  |  {header}", fontsize=11.0, fontweight="bold", color=FT_CRIMSON, parse_math=False)

            ax = fig.add_axes([0.03, 0.085, 0.94, 0.815])
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
            ax.axis("off")

            fig.text(0.035, 0.032, f"Key Takeaway: {takeaway}", fontsize=9.0, fontweight="bold", color=FT_CHARCOAL, parse_math=False)
            pdf.savefig(fig, facecolor=BG_WHITE)
            plt.close(fig)


def write_markdown_briefs(m: dict[str, Any]) -> list[Path]:
    NB_DIR.mkdir(parents=True, exist_ok=True)

    b4 = m["4b_bench"]
    r4 = m["4b"]
    kb_s3_m = m["kb_s3"]["models"]["mixed_v3_1_2x"]
    ret_s3 = m["ret_s3"]["models"]["mixed_v3_1_2x"]
    ret_s4 = m["ret_s4"]["models"]["dpo_nll"]
    bo8_s3 = m["bo8_s3"]
    bo8_s4 = m["bo8_s4"]
    s5 = m["step5"]
    s5_man = s5["source_manifests"]
    s5_bpb = s5["step0_frozen_base_bpb"]

    total_new_tok = (
        s5_man["chatsubs_es_v1"]["counts"]["train_total_tokens"]
        + s5_man["madlad_es419_v1"]["counts"]["train_total_tokens"]
        + s5_man["wildchat_latam_es_v1"]["counts"]["train_total_tokens"]
    )
    total_pool_tok = sum(v["counts"]["train_total_tokens"] for v in s5_man.values())
    total_shards = sum(v["n_shards"] for v in s5_man.values())

    doc1 = """# Brief 1 · Reply Transformer Overview, Architecture & Privacy Firewall

## 1. What This Project Is Trying to Prove
**Reply Transformer** is an end-to-end research and engineering project answering a strict question:

> *Given a Spanish WhatsApp-style conversation and optional writer intent, can a compact **176.2M-parameter causal language model trained completely from random weights** draft natural replies in **Kenji's exact voice** — **without Retrieval-Augmented Generation (RAG)** at inference time?*

Most practical assistant apps inject external user memories into prompts via RAG or wrap a large commercial model. This project deliberately does the opposite to isolate what small-scale pretraining plus clean post-training can bake **directly into neural weights**:
1. **From-Scratch Main Experiment (`176.2M` parameters):** Every weight begins randomly initialized, learns Spanish from public text on RunPod, and then adapts locally on personal WhatsApp conversations + synthetic NO-RAG persona dialogues.
2. **NO-RAG Personal Grounding:** At inference time, there is no database lookup and no `<FACTS>` block. Both conversational rhythm (bubbles, casual Mexican Spanish, omitted inverted punctuation, `hahaha`) and personal identity must come from the parameters themselves.
3. **Final Pretrained Benchmark (`Qwen2.5-1.5B` LoRA):** Fine-tuning an off-the-shelf `1.5B` pretrained model stays strictly deferred as the **final controlled comparison** on identical held-out and sealed test splits once scratch mid-training and post-training finish.

---

## 2. Two-Track Architecture & The Strict Privacy Firewall
A foundational constraint governs every file and GPU minute in the repository: **no private WhatsApp message, contact identifier, or personal Obsidian excerpt may ever leave the owner's MacBook Pro.**

- **Cloud Track (`1× NVIDIA L40S`, 48 GB VRAM on RunPod):**
  - Sees **only public Spanish datasets** (`FineWeb2-HQ ES`, `Wikipedia ES`, `OASST1/2 ES`, and in Step 5 `ChatSubs ES`, `MADLAD-400 es-419`, `WildChat LatAm ES`).
  - Produces public frozen weights (`model.pt`, verified by SHA-256) that cross down onto the local machine.
- **Local Track (Apple M4 MacBook Pro, 16 GB unified memory, MPS BF16 + gradient checkpointing):**
  - Holds `private/` (`0o700`/`0o600`, Git-ignored), private WhatsApp preprocessing (`step9-v2` → `step9-v3_1`), NO-RAG synthetic persona dialogues (`persona-synth-v2`), preference pairs, and final SFT/DPO runs.
  - Also hosts the **Inference Playground UI track** (`backend/` FastAPI + `web/` Next.js 16) for side-by-side checkpoint inspection on CPU/MPS.

---

## 3. Model & Tokenizer Design

### 3.1 Lossless Tokenizer: `byte_bpe_8k_v2`
- **File:** `configs/tokenizers/byte_bpe_8k_v2.json` (`SHA-256 247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f`).
- **Design:** `8,192` tokens total (`BOS = 0`, `EOS = 1`, byte fallback + Spanish BPE merges).
- **Why 8K instead of 32K or 50K?**
  - **Parameter budget efficiency:** Tied input/output embeddings consume only `8,192 × 768 = 6,291,456` parameters (`3.57%` of the `176.2M` model), leaving `96.4%` of parameters inside Transformer reasoning blocks (vs. `38.6M` wasted in a `50K` table).
  - **100% lossless round-trip:** Preserves Spanish diacritics (`qué`, `mañana`), elongated laughter (`hahaha`, `jajaja`), informal typos, emojis, and `\n` bubble separators without a single `<UNK>` token.
  - **Measured compression:** `3.820` UTF-8 bytes/token on formal web Spanish and `2.409` bytes/token on casual WhatsApp Spanish.

### 3.2 Decoder Architecture: `ModernDecoder` (`176,198,400` Params)
Implemented in `src/reply_transformer/modern_decoder.py` (LLaMA-style causal decoder):

| Hyperparameter | Value | Engineering Purpose |
| --- | --- | --- |
| **Layers (`layers`)** | `24` | Deep enough for multi-step phrasing and register switching |
| **Width (`width`)** | `768` | Balanced representational capacity (`64` dims per head) |
| **Attention Heads (`heads`)** | `12` | Multi-Head Attention with causal Flash SDPA (`F.scaled_dot_product_attention`) |
| **Context Window (`context`)** | `1,024` | Extending `256 → 1,024` raised private WhatsApp episode fit by **`+28.32 pp`** (`60.13% → 88.45%`) |
| **Positional Encoding** | **RoPE** (`θ = 10,000.0`) | Relative rotary embeddings computed in FP32 for BF16 precision |
| **Normalization** | **Pre-RMSNorm** (`eps = 1e-6`) | Variance normalized in FP32 prior to attention and MLP blocks |
| **MLP (`ff_width`)** | **SwiGLU** (`2,048`) | Fused `gate_up_proj (768 → 4,096)` + `F.silu(gate) * up` + `down_proj` |
| **Embeddings** | Tied `8,192 × 768` | Shares input token table with output LM head (`6,291,456` params) |

---

## 4. Plain-English Glossary for Understanding Every Metric in This Notebook
- **BPB (`dev_bits_per_utf8_byte`, lower is better):** Tokenizer-agnostic compression metric measuring average bits needed per UTF-8 character. Because different tokenizers split words differently, raw token perplexity isn't comparable across tokenizers—BPB is. Lower BPB = better prediction of unseen Spanish.
- **WSD Schedule (Warmup–Stable–Decay):** Learning rate linearly warms up, holds a high constant plateau for `80%–90%` of training to learn broad features cleanly, then decays via cosine schedule while shifting the data mix toward target domains (`OASST1/2`, subtitles). It lets us save checkpoints at any point cleanly and launch continued mid-training smoothly.
- **Prompt/Reply SFT Masking (`-100`):** During local fine-tuning on `<CONTEXT> ... <INTENT> ... <REPLY> ... <EOS>`, loss on prompt tokens is masked to `-100` so gradients **only** teach the model what Kenji writes after `<REPLY>` and when to emit `EOS` to stop talking.
- **DPO + NLL (`dpo_nll`):** Direct Preference Optimization teaches the model to assign higher probability ratio (relative to the SFT reference model) to a clean chosen reply than a flawed rejected reply, while a `0.5 × NLL` anchor keeps likelihood anchored so language quality doesn't drift.
- **Best-of-8 (`pass@1` vs `pass@8`):** Generating `8` random seeds per prompt separates two distinct failure causes:
  - *If `pass@8` is much higher than `pass@1`*, the model already knows good answers—it just picks bad seeds sometimes (**ranking / calibration problem**, fixable by DPO).
  - *If many prompts fail 0/8 times (`40%` unreachable)*, the base model simply lacks the underlying conversational knowledge (**pretraining domain ceiling**, which motivates Step 5/6!).
"""

    doc2 = f"""# Brief 2 · Pretraining Journey: From Mac M4 Sweeps to RunPod 4.0B Tokens

## 1. Local Apple M4 Scaling & Architecture Screening (`$0` Hardware Sweeps)
Before spending a dollar on cloud GPUs, systematic scaling and architecture ablations were run locally on the Apple M4 using MLX / MPS:

| Prototype Run | Params | Context & Token Budget | FineWeb2 Dev BPB ↓ | OASST1 Dev BPB ↓ | Key Lesson Learned |
| --- | ---: | --- | ---: | ---: | --- |
| Baseline `4L·d256` (`sweep-3_7m`) | `3.7M` | `ctx 128`, `250M` tok (tok v1) | `{m['3_7m_250m']['run']['best_dev_bits_per_utf8_byte']:.4f}` | — | Cosine decay beats constant LR (`1.951 → 1.891 @ 17.4M`) |
| `10L·d384` Reference (`100M`) | `{m['21m_100m']['run']['parameters']:,}` | `ctx 256`, `100M` tok (`v2` tok) | `{m['21m_100m']['final_public_eval']['web_dev']['dev_bits_per_utf8_byte']:.4f}` | `{m['21m_100m']['final_public_eval']['oasst1_dev']['dev_bits_per_utf8_byte']:.4f}` | `ByteBPE-8k v2` fixed round-trip & Spanish efficiency |
| `16L·d384` Depth-First (`100M`) | `{m['31_6m_100m']['run']['parameters']:,}` | `ctx 256`, `100M` tok (`v2` tok) | `{m['31_6m_100m']['final_public_eval']['web_dev']['dev_bits_per_utf8_byte']:.4f}` | `{m['31_6m_100m']['final_public_eval']['oasst1_dev']['dev_bits_per_utf8_byte']:.4f}` | Deeper helps moderately (`-0.0157` web BPB) |
| **`16L·d512` Width+Depth (`100M`)** | **`{m['54_8m_100m']['run']['parameters']:,}`** | `ctx 256`, `100M` tok (`v2` tok) | **`{m['54_8m_100m']['final_public_eval']['web_dev']['dev_bits_per_utf8_byte']:.4f}`** | **`{m['54_8m_100m']['final_public_eval']['oasst1_dev']['dev_bits_per_utf8_byte']:.4f}`** | Scaling width + depth together beat every smaller shape (`-0.0487` web BPB) |
| Overnight `10L·d384` (`450M`) | `{m['21m_450m']['run']['parameters']:,}` | `ctx 256`, `450M` tok (`7.6h` Mac) | `{m['21m_450m']['final_public_eval']['web_dev']['dev_bits_per_utf8_byte']:.4f}` | `{m['21m_450m']['final_public_eval']['oasst1_dev']['dev_bits_per_utf8_byte']:.4f}` | `450M` tok already beats `54.8M @ 100M`, proving data-compute scaling works cleanly |

These runs directly motivated promoting the production scratch shape to **`24L · d768` (`176.2M` parameters)** with **`1,024`-token context** and training on `4.0B` Spanish tokens in the cloud.

---

## 2. Step 8 RunPod Execution (`runpod-176m-4b-es-v1`)

### 2.1 Throughput, Cost Gate & Exact Runtime
- **GPU:** `1× {b4['gpu_name']}` (48 GB VRAM), PyTorch `torch.compile`, `BF16` autocast + FP32 master weights.
- **10-Minute Preflight Cost Guard (`benchmark.json`):** Sustained **`{b4['tokens_per_sec']:,.1f}` tokens/s** at `{b4['peak_mem_allocated_mib']:,.1f} MiB` VRAM, `$1.10/hr` = **`${b4['usd_per_billion_tokens']:.3f}` per billion tokens** (gate required `≥ {b4['min_required_tokens_per_sec']:,.1f}` tok/s and buffered cost `≤ $43.0`; passed at `$21.95` buffered projection).
- **Full `4.0B`-Token Run (`61,036` updates × `65,536` tokens/update):**
  - Active GPU compute time: **`{r4['run']['train_seconds']:,.2f} s` (`{r4['run']['train_seconds']/3600:.2f}` hours)**.
  - Total wall time (including evals & checkpoint saves): **`{r4['run']['elapsed_seconds']:,.2f} s` (`{r4['run']['elapsed_seconds']/3600:.2f}` hours)**.
  - Actual compute spend at `$1.10/hr`: **`~${(r4['run']['elapsed_seconds']/3600)*1.10:.2f}`**, leaving **`~$35`** RunPod balance for later experiments.

### 2.2 Public Pretraining Corpus & Exact Passes ("Epochs")
Step 8 used a **WSD two-stage stream** across `4,260,804,154` unique tokens:

| Public Corpus | Unique Tokens | Stage 1 (`3.6B`) | Stage 2 (`0.4B`) | Actual Drawn | Passes (Epochs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`fineweb2_hq_es`** (Top-10% Spanish web) | `3,740,000,127` | `3,420,000,000` (`95%`) | `320,000,000` (`80%`) | `3,740,170,240` | **`1.0000×`** |
| **`wiki_es`** (Spanish Wikipedia) | `511,813,198` | `176,000,000` (`4.9%`) | `68,000,000` (`17%`) | `243,827,712` | **`0.4764×`** |
| **`oasst1_es`** (OpenAssistant 1 ES) | `3,809,706` | `1,694,952` | `5,084,856` | `6,867,968` | **`1.8028×`** (cap `2.0`) |
| **`oasst2_es`** (OpenAssistant 2 ES) | `5,181,123` | `2,305,048` | `6,915,144` | `9,189,376` | **`1.7736×`** (cap `2.0`) |
| **Total Step 8** | **`4,260,804,154`** | **`3,600,000,000`** | **`400,000,000`** | **`4,000,055,296`** | **`0.94×` avg (~22.7 tok/param)** |

### 2.3 Pretraining Learning Curve (`WSD: peak_lr = 3e-4 → 3e-5`)
| Step | Tokens Seen | LR | Web 256 BPB ↓ | OASST 256 BPB ↓ | Web 1024 BPB ↓ | OASST 1024 BPB ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `15,259` | `1.00B` | `3.0e-4` | `1.1776` | `0.9112` | `1.1239` | `0.8491` |
| `30,518` | `2.00B` | `3.0e-4` | `1.1373` | `0.8699` | `1.0824` | `0.8078` |
| `54,932` | `3.60B` | `3.0e-4` | `1.1138` | `0.8447` | `1.0577` | `0.7813` |
| **`61,036`** | **`4.00B`** | **`3.0e-5`** | **`1.0701`** | **`0.7594`** | **`1.0143`** | **`0.7024`** |

Notice how cleanly the final `400M`-token Stage 2 cosine cooldown dropped `Web 1024 BPB` by `-0.0434` and `OASST 1024 BPB` by **`-0.0789`** in just the final `10%` of training.

---

## 3. Why the Frozen `4.0B` Base Was Strong on Web Spanish — Yet Brittle in Casual Chat
- On `FineWeb2 ES 1024`, the frozen checkpoint (`SHA-256 c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0`) achieved **`1.0143` BPB** (strong formal Spanish grammar and factual fluency) and **`0.7024` BPB** on OpenAssistant QA.
- However, look closely at the corpus proportions: **`99.6%` (`3.984B / 4.000B`)** of pretraining tokens were **formal web articles and encyclopedias**, while only **`0.4%` (`16.06M`)** were dialogue—and even those were stiff AI-assistant Q&A trees, **with 0% casual Mexican dialogue, movies, podcasts, or everyday banter**.
- Consequently, on private WhatsApp dev episodes zero-shot (`326` episodes originally), BPB stood at `1.9021` (and **`2.1334` BPB** on the cleaned `507` Step 9 v3 dev split), passing only `0/4` greedy conversational prompts (`2/4` sampled) and scoring **`90.0%` hard failures** on real WhatsApp prompts (`KenjiBench-20 v1`). That set the stage for Steps 9, 3, and 4 on Mac—and ultimately Step 5/6 conversational mid-training.
"""

    doc3 = f"""# Brief 3 · Local Post-Training: Data Hygiene, Persona-Synth v2, KenjiBench-20 & DPO+NLL

## 1. Root-Cause Diagnosis: Why Initial SFT (`v1`, `v2`, `mixed_v1`) Disappointed
Auditing early post-training checkpoints uncovered **five concrete bottlenecks** holding back Kenji's reply quality on `Mac M4` before fixing them in Steps 1–4:
1. **Japanese Locale Boilerplate (`v1`):** ~74% of initial exports contained WhatsApp localization placeholders (`[image/sticker omitted]` equivalents in Japanese).
2. **Hidden Artifacts Still in `v2` (`3,844` rows):**
   - `639 / 3,844` (`16.6%`) rows still contained redacted URL/phone/email placeholders—making that placeholder token one of the most frequent replies!
   - `841` broken media triggers (e.g., `"mira"` after its image was stripped) left impossible guessing prompts.
   - `48`-hour window grouping caused `1,866` intra-group gaps `> 3` hours, bleeding unrelated days together.
   - `624 / 3,844` (`16.2%`) `≤ 2`-word minimal fillers taught a `176M` model to spam lazy one-word replies.
3. **RAG Mismatch in `persona-synth-v1`:** Injected `<FACTS>...</FACTS>` during SFT (`155` scenarios from `14` facts), so without `<FACTS>` at test time the model failed identity questions.
4. **Undertrained SFT Epochs:** Early runs stopped at `0.47–0.61` epochs due to MPS cache clearing overhead.
5. **Pretraining Domain Ceiling:** Even after cleaning, a `99.6%` encyclopedia/web base struggled with multi-turn casual reasoning (`semantic_drift`).

---

## 2. Clean Data Pipeline: `WhatsApp v3 / v3.1` + Codex NO-RAG `persona-synth-v2`
### 2.1 `WhatsApp v3` (`private/reply-pilot/step9-v3/`) & Aggregate Voice Signature
- Splitting sessions at `> 3 h` gaps, stripping broken media triggers and any redacted-contact placeholders in replies/triggers, and capping `≤ 2`-word fillers at `12.0%` in train produced **`3,518` clean train examples (`47,250` reply tokens, `2,736` substantive `4+`-word replies)** and **`507` clean dev examples (`7,252` reply tokens)** with **zero dev-group overlap**.
- Profiling `3,307` clean train replies extracted Kenji's exact statistical voice profile (zero raw text shared):
  - **Laughter:** `hahaha` / `haha` **`576` occurrences** vs. `jajaja` / `jaja` **`1` occurrence**.
  - **Punctuation & Emoji:** Omits opening `¿` **`99.78%`**, omits opening `¡` **`91.67%`**, omits trailing `.` **`99.79%`**, and uses emojis in only **`0.79%`** of replies.
  - **Bubble Rhythm:** `1` bubble (`47.1%`), `2` bubbles (`33.0%`), `3` bubbles (`13.0%`), `4` bubbles (`4.4%`); median `6` words (`8` words on `4+`-word turns).

### 2.2 Multi-Agent NO-RAG Synthetic Pipeline (`persona-synth-v2`)
- **Fact & Style Extraction (`gpt-6.2-astra`):** Distilled **`46` grounded personal facts** from Kenji's personal notes (vault + Notion) alongside `voice_profile_v3.json`.
- **Dual Generators:** `gpt-6.2-sol` (`225` persona/opinions dialogues) + `gpt-6-luna` (`275` everyday/cold-start/uncertainty dialogues) generated **`500` strictly NO-RAG examples** (`include_facts = False` on `100%`, `include_intent = False` on `85%`).
- **100% Independent Critique (`gpt-6.1-terra`):** Approved `227` + revised `241` = **`468 / 500` (`93.6%` yield)** (`32` rejected); deduplication yielded **`396` train (`6,387` reply tokens) / `37` dev / `35` sealed test**, later clean-verified for `step9-v3_1`.

---

## 3. KenjiBench-20 + Step 3 SFT Ablation (`mixed_v3_1_2x`)
To prevent blind optimism, we built **`KenjiBench-20`**:
- **Tier 1 (Zero-judge objective checks):** Per-split held-out BPB (`WhatsApp v3 507`, `Synth v2 37`, public `web_1024`, `oasst_1024`), `WA-Dev-40` real contexts (zero PII leaked in summary stats), `KB-20` `20` fictional tasks × `3` seeds (`60` generations), hard failure rates (`cap_hit`, `repetition_loop`, `prompt_echo`, `assistant_leak`, `tag_leak`), and stylometric distance (`JS bubble dist`, `KS word count`, `style MAE`).
- **Tier 2 (`gpt-6.2-astra` blind panel):** Evaluates `Sense` (`0–2`), `Voice Fidelity` (`0–2`), `Persona Honesty` (`0–2`), and blinded win shares with `1,000`-bootstrap task-clustered 95% CIs.

In **Step 3 Matched-Budget Ablation (`256` updates, `lr = 3e-5`, `eff_batch = 16`)**:
- **`mixed_v3_1_2x`** (`2×` clean synthetic upsample) outperformed `mixed_v2` (old baseline), `wa_v3_1_only` (`0×` synthetic), and `mixed_v3_1_3x` (`3×` synthetic):
  - **`wa_v3_dev_1024` BPB:** **`{ret_s3['bpb']['wa_v3_dev_1024']['reply_text_bpb']:.4f}`** (improved from `1.7740` in `mixed_v2`)
  - **`synth_v2_dev_1024` BPB:** **`{ret_s3['bpb']['synth_v2_dev_1024']['reply_text_bpb']:.4f}`**
  - **Public retention:** `web_1024 = {ret_s3['bpb']['web_1024']['dev_bits_per_utf8_byte']:.4f}` (`+{ret_s3['bpb']['web_1024_delta_vs_base']:.4f}`), `oasst_1024 = {ret_s3['bpb']['oasst_1024']['dev_bits_per_utf8_byte']:.4f}` (`+{ret_s3['bpb']['oasst_1024_delta_vs_base']:.4f}`)
  - **Hard failures:** **`{kb_s3_m['wa40']['failure_rates']['any_hard_failure']*100:.1f}%`** on `WA-Dev-40` (vs `90.0%` frozen base!), **`{kb_s3_m['kb20']['failure_rates']['any_hard_failure']*100:.2f}%`** on `KB20-60`
  - **Voice match (`WA-Dev-40`):** JS bubble distance `{kb_s3_m['wa40']['stylometrics']['js_bubble_dist']:.4f}`, KS word count `{kb_s3_m['wa40']['stylometrics']['ks_word_count']:.4f}`, `100%` omitted `¿`, `0%` trailing `.`, `100%` `haha` vs `jaja`!

---

## 4. Step 4 Preference Optimization (`DPO+NLL` vs `SimPO+NLL`) & The `40%` Ceiling
Why run preference tuning after SFT? **Step 3's Best-of-8 Decision Gate** (`25 prompts × 8 seeds = 200 rollouts`) revealed a massive **`+{bo8_s3['headroom_pp']:.1f} pp` variance gap**: `mixed_v3_1_2x` had **`pass@1 = {bo8_s3['pass_at_1_acceptable']['mean']*100:.1f}%`** yet **`pass@8 = {bo8_s3['pass_at_8_acceptable']*100:.1f}%`**! The right reply existed in 8 draws—SFT just ranked weak seeds too high.

Running **`160`-update local preference runs (`lr = 1e-5`, `eff_batch = 16` pairs, guarded at `WA BPB ≤ 1.77`)**:
- **`simpo_nll_tuned` (`alpha = 1.5`)** underperformed (`pass` share `32.5%`, `Persona Honesty` dropped to `0.4167`, `Pref Dev Acc` only ~`35%`).
- **`dpo_nll` (`beta = 2.0`, `alpha_nll = 0.5`) DECISIVELY WON:**
  - **Preference Dev Accuracy:** Surged past `80%` cleanly while respecting `WA BPB = {ret_s4['bpb']['wa_v3_dev_1024']['reply_text_bpb']:.4f}` (`< 1.77` guard) and keeping `web_1024 = {ret_s4['bpb']['web_1024']['dev_bits_per_utf8_byte']:.4f}` (`+{ret_s4['bpb']['web_1024_delta_vs_base']:.4f}`).
  - **`KenjiBench-20` 3-Way Blinded Judge:** **`40.0%` win share (`24/60` sole wins)** vs `SimPO+NLL` (`32.5%`) and `Step 3 SFT` (`27.5%`); **`Sense` jumped `0.5500 → {m['kb_s4']['tier2_judge']['per_model']['dpo_nll']['sense']['mean']:.4f}`** (`+39.4%`) and **`Persona Honesty` `0.7500 → {m['kb_s4']['tier2_judge']['per_model']['dpo_nll']['persona_honesty']['mean']:.4f}`**.
  - **Best-of-8 Gate Shift (`mixed_v3_1_2x → dpo_nll`):**
    - **`pass@1` acceptable:** **`{bo8_s3['pass_at_1_acceptable']['mean']*100:.1f}% → {bo8_s4['pass_at_1_acceptable']['mean']*100:.1f}%`** (`+8.0 pp`, `23 → 39 / 200` rollouts)
    - **`Mean Sense@1`:** **`{bo8_s3['mean_sense_at_1']['mean']:.3f} → {bo8_s4['mean_sense_at_1']['mean']:.3f}`**
    - **Repetition loops:** **`{bo8_s3['failure_mode_histogram']['repetition']} → {bo8_s4['failure_mode_histogram']['repetition']} / 200`** (**`-61.5%`**)
    - **`Tier-1 Clean@1`:** **`{bo8_s3['tier1_clean_at_1']*100:.1f}% → {bo8_s4['tier1_clean_at_1']*100:.1f}%`** (`100% @8`)
    - **`WA-40` Hard Fail Rate:** Held at **`{m['kb_s4']['models']['dpo_nll']['wa40']['failure_rates']['any_hard_failure']*100:.1f}%`**!

### The Critical Diagnosis That Unlocked Step 5:
Even after `DPO+NLL`, look at Best-of-8 failures:
- **`pass@8` only moved `56.0% → {bo8_s4['pass_at_8_acceptable']*100:.1f}%`**—leaving **`10 / 25` prompts (`40.0%`) completely unreachable** across all 8 random seeds.
- **`semantic_drift` remained `{bo8_s4['failure_mode_histogram']['semantic_drift']} / 200` (`{bo8_s4['failure_mode_histogram']['semantic_drift']/2:.1f}%`)**.
That proved local post-training had squeezed almost everything out of the `99.6%` encyclopedia base. Fixing semantic drift on casual prompts requires **upgrading the base model itself via public conversational Spanish mid-training (Step 5/6)**.
"""

    doc4 = f"""# Brief 4 · Step 5 Conversational Mid-Training Readiness & Step 6/7 Roadmap

## 1. The Empirical Evidence for Conversational Mid-Training (Domain Gap Proof)
In **Step 5 (`$0` cloud spend)**, we built three new public Spanish conversational/LatAm corpora and benchmarked the **frozen `4.0B` public base model** (`SHA-256 c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0`) across every register:

| Held-Out Domain Split (`ctx = 1,024`) | Measured Base BPB ↓ | Meaning |
| --- | ---: | --- |
| **`OASST1 ES Dev`** (Public AI Q&A) | **`{s5_bpb['oasst_1024_bpb']:.4f}`** | Base already models formal Q&A well |
| **`FineWeb2 ES Dev`** (Public Web Spanish) | **`{s5_bpb['web_1024_bpb']:.4f}`** | Base models written Spanish cleanly |
| **`ChatSubs ES Dev`** (**New** `500` held-out film dialogue scenes) | **`{s5_bpb['chatsubs_dev_1024']['dev_bits_per_utf8_byte']:.4f}`** (`1.4505` incl. EOS) | **+0.419 BPB gap** vs. web Spanish — casual spoken dialogue is drastically harder for the base |
| **`WhatsApp v3 Dev`** (Local-only reference) | **`{s5_bpb['wa_v3_dev_1024_bpb']:.4f}`** | Casual texting syntax is `+1.119 BPB` away from web prose |
| **Composite `selection_conv_1024_bpb`** | **`{s5_bpb['selection_conv_1024_bpb']:.4f}`** | `0.50·ChatSubs + 0.25·OASST + 0.25·Web` checkpoint selector for Step 6 |

Look at what the frozen `4.0B` base actually generates greedily on Step 5's four casual Mexican anchor prompts:
- *"Oye, ¿qué planes tienes para hoy en la tarde?"* → `"¡Hola! Soy Oye, un gusto conocerte. ¿En qué puedo ayudarte hoy?"` (Hallucinates an assistant persona and mistakes *"Oye"* for its name!)
- *"No sé si ir al cine o quedarme en casa viendo una serie."* → Repeats the exact input sentence 3 times in a loop.
- *"¿Cuánto crees que cueste arreglar la pantalla?"* → Writes a Wikipedia/blog definition of computer displays.
- *"Jajaja qué onda contigo wey, cuéntame bien qué pasó."* → Responds as *"Jean-Pierre from France"* in formal essay Spanish.

**Mid-training directly repairs this exact prior before a single local SFT gradient is applied.**

---

## 2. Step 5 Public Corpus Build (`1,189,278,429` New Tokens, `5.45B` Total Pool)
All three new datasets were streamed, normalized, leakage-checked (`0` overlap against `800` FineWeb dev docs, `2,772` OASST dev/test hashes, and `500` ChatSubs dev scenes), and tokenized with `byte_bpe_8k_v2`:

1. **`chatsubs_es_v1` (Zenodo `8220853`, CC BY-NC 4.0):**
   - Scanned `204,061` Spanish subtitle files; carved `500` bucket-0 held-out scenes (`187,468` bucket-0 hashes blocked); deduplicated `67,086` duplicate films & `1,665,853` repeated lines.
   - Output: **`9,934,482` clean conversational scenes** across `134,614` films -> **`{s5_man['chatsubs_es_v1']['counts']['train_total_tokens']:,}` tokens** (`13` shards).
2. **`madlad_es419_v1` (`Ugiat/madlad-400-es_419-sentences`, 14 parquet files):**
   - Filtered Latin American Spanish prose containing **`{s5_man['madlad_es419_v1']['counts']['mx_tld_docs']:,}` `.mx` domain documents**.
   - Output: **`{s5_man['madlad_es419_v1']['counts']['train_docs']:,}` docs** -> **`{s5_man['madlad_es419_v1']['counts']['train_total_tokens']:,}` tokens** (`11` shards).
3. **`wildchat_latam_es_v1` (`david735/wildchat-latam-conversaciones`):**
   - Natural Latin American multi-turn human-AI chats (`Mexico: 2,363`, `Peru: 2,053`, `Argentina: 1,911`, `Venezuela: 1,733`, `Chile: 784`, `Ecuador: 711`, `Bolivia: 316`, `Cuba: 1`; `32` toxic/redacted + `5` bad char docs dropped).
   - Output: **`{s5_man['wildchat_latam_es_v1']['counts']['train_docs']:,}` clean dialogues** -> **`{s5_man['wildchat_latam_es_v1']['counts']['train_total_tokens']:,}` tokens** (`1` shard).

Combined with Step 8's four existing shards (`FineWeb2-HQ 3.74B`, `Wiki ES 511.8M`, `OASST2 5.18M`, `OASST1 3.81M`), the verified public training pool now totals **`{total_pool_tok:,}` tokens (`{total_pool_tok/1e9:.2f}B`, `{total_shards}` shards)**.

---

## 3. Step 6 `2.0B` WSD Mid-Training Recipe & Guarded Cost Plan
- **Config (`configs/runpod_176m_midtrain_conv_2b.json`):** `micro_batch_size = 8`, `grad_accum_steps = 8` (`65,536` tok/update), `peak_lr = 1e-4 → min_lr = 1e-5` (`warmup = 500` steps), `Stage 1 = 1.6B` (`80%`), `Stage 2 Cooldown = 0.4B` (`20%`).
- **Curriculum Shift + Replay Protection:**
  - **Stage 1 (`0 → 1.6B`):** `50%` ChatSubs ES, `15%` MADLAD es-419, `27%` FineWeb2-HQ replay, `5%` Wiki ES, `2%` WildChat LatAm, `1%` OASST1+2.
  - **Stage 2 Cooldown (`1.6B → 2.0B`):** `60%` ChatSubs ES, `12%` MADLAD es-419, `20%` FineWeb2-HQ replay, `3%` Wiki ES, `3%` WildChat LatAm, `2%` OASST1+2.
  - **`max_passes = 2.0` cap** enforced in `StageCurriculumStreamer` so smaller conversational sets never memorize.
- **Trainer & Smoke Verification:** `scripts/train_runpod_cuda.py` now supports `--init-from`, `--save-milestones` (`250M`, `500M`, `1B`, `1.6B`, `2B`), `extra_dev_corpora`, and `selection_conv_1024_bpb`, verified end-to-end locally on MPS (`--init-from` step 2 → `--resume` step 4 with finite losses `2.7856 → 2.8770`).

### RunPod Budget & Staged Gate (`$30.0` Ceiling / `$14.0` Guard)
At L40S historical throughput (`{b4['tokens_per_sec']:,.1f}` tok/s = `$4.573/B` benchmark, `$4.92/B` elapsed):
- **`250M` Early Gate:** `~1.04h`, **`~$1.23`** — verifies `chatsubs_dev_1024_bpb` improves strictly over Step 0 (`1.4331`) while `web_1024_bpb` drift stays `< +0.10`.
- **`1.0B` Milestone (`milestone_1000m`):** `~4.16h`, **`~$4.92`**.
- **`2.0B` Full Target:** `~8.31h`, **`~$9.84`** (well below the `$14.0` training guard and `$30.0` ceiling).

---

## 4. End-to-End Roadmap After Step 5
1. **Step 6 (RunPod Cloud, `~$9.84`):** Launch `1× L40S`, verify `scripts/runpod_midtrain_bootstrap.sh`, run 10-minute cost benchmark guard, run staged `2.0B` WSD continued pretraining (`250M` gate first), pull public checkpoints (`best`, `milestone_250m`, `milestone_1000m`) to Mac, and terminate pod immediately.
2. **Step 7 (Local Mac M4, `$0`):** Re-run the proven **`mixed_v3_1_2x` SFT** + **`dpo_nll` preference tuning** starting from the new conversational base, and measure whether `Best-of-8 pass@1` breaks well past `19.5%` and collapses the `40%` unreachable ceiling (`semantic_drift`) on `KenjiBench-20`.
3. **Final Deferred Experiment (`Qwen2.5-1.5B` LoRA):** Evaluate pretrained `1.5B` LoRA fine-tuning on identical splits and sealed final test sets (`50` WhatsApp episodes + `35` persona-synth-v2 prompts) to directly quantify scratch vs. pretrained trade-offs.
"""

    paths = [
        (NB_DIR / "01_project_story_and_architecture.md", doc1),
        (NB_DIR / "02_scaling_and_step8_pretraining.md", doc2),
        (NB_DIR / "03_posttraining_kenjibench20_and_dpo.md", doc3),
        (NB_DIR / "04_step5_conversational_midtraining_and_roadmap.md", doc4),
    ]
    written: list[Path] = []
    for p, txt in paths:
        p.write_text(txt.strip() + "\n", encoding="utf-8")
        written.append(p)
    return written


def main() -> None:
    m = load_verified_metrics()

    fig_arch = plot_architecture_privacy_ft(m)
    fig_arc = plot_full_arc_ft(m)

    atlas_slides = [
        ("System Architecture & Privacy Firewall", "Zero private data ever touches RunPod; only SHA-verified public weights cross down to Mac M4.", fig_arch),
        ("End-to-End Scaling & Post-Training Trajectory", "BPB fell 36.7% from 3.7M to 4.0B; SFT & DPO+NLL pushed Best-of-8 pass@1 to 19.5% with 0% WA fails.", fig_arc),
        ("Mac M4 Scaling Sweep (3.7M & 11.5M)", "Early MLX runs verified cosine decay and scaling laws cleanly before spending cloud compute.", FIG_DIR / "step4_scaling_sweep_ft.png"),
        ("KenjiBench-20 Baseline Evaluation", "Frozen 4B base fails 90-97% of chat prompts; mixed_v2 SFT doubled sense before v3.1 data cleanup.", FIG_DIR / "kenjibench20_baseline_ft.png"),
        ("Step 3 SFT Ablation & Best-of-8 Gate", "Clean mixed_v3_1_2x cut WA-40 failures to 0.0% and revealed +44.5 pp Best-of-8 headroom (11.5% to 56.0%).", FIG_DIR / "step3_ablation_ft.png"),
        ("Step 4 Preference Tuning (DPO+NLL vs SimPO)", "DPO+NLL lifted pass@1 to 19.5% (-61.5% loops), while 40% unreachable drift proved a base domain ceiling.", FIG_DIR / "step4_pref_ft.png"),
        ("Step 5 Conversational Mid-Training Readiness", "1.19B new clean public dialogue tokens target the 1.433 ChatSubs BPB domain gap for ~$9.84 on L40S.", FIG_DIR / "step5_midtrain_prep_ft.png"),
    ]
    atlas_pdf = NB_DIR / "05_ft_visual_atlas.pdf"
    build_visual_atlas_pdf(atlas_slides, atlas_pdf)
    briefs = write_markdown_briefs(m)

    print("Generated NotebookLM pack:")
    print(f"  - {fig_arch}")
    print(f"  - {fig_arc}")
    print(f"  - {atlas_pdf}")
    for b in briefs:
        print(f"  - {b}")


if __name__ == "__main__":
    main()
