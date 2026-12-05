#!/usr/bin/env python3
"""Plot Step 5 public conversational mid-training readiness dashboard in FT red-and-white style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "outputs/reports/step5-midtrain-prep/summary.json"
OUT_PATH = ROOT / "outputs/figures/step5_midtrain_prep_ft.png"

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

    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    manifests = data["source_manifests"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=200)
    fig.patch.set_facecolor(BG_WHITE)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Unique Public Token Inventory (Millions, sorted) ---
    style_ax(ax_a)
    ax_a.grid(axis="y", visible=False)
    ax_a.grid(axis="x", color=FT_GRID, linewidth=0.85, zorder=0)
    src_rows = [
        ("fineweb2_hq_es", "FineWeb2-HQ ES", FT_WARM_GRAY),
        ("chatsubs_es_v1", "ChatSubs ES (New)", FT_CRIMSON),
        ("madlad_es419_v1", "MADLAD es-419 (New)", FT_RED),
        ("wiki_es", "Wiki ES v2", FT_WARM_GRAY),
        ("wildchat_latam_es_v1", "WildChat LatAm (New)", FT_LIGHT_RED),
        ("oasst2_es", "OASST2 ES", FT_WARM_GRAY),
        ("oasst1_es", "OASST1 ES", FT_WARM_GRAY),
    ]
    labels_a = [lbl for _, lbl, _ in src_rows][::-1]
    vals_a = [manifests[k]["counts"]["train_total_tokens"] / 1e6 for k, _, _ in src_rows][::-1]
    cols_a = [col for _, _, col in src_rows][::-1]
    y_a = np.arange(len(labels_a))
    bars_a = ax_a.barh(y_a, vals_a, height=0.62, color=cols_a, zorder=3)
    for bx, v in zip(bars_a, vals_a):
        lbl_txt = f"{v/1000:.2f}B" if v >= 1000 else f"{v:.1f}M"
        ax_a.text(v + 60, bx.get_y() + bx.get_height() / 2, lbl_txt, va="center", ha="left", fontsize=7.8, fontweight="bold", color=FT_CHARCOAL)
    ax_a.set_yticks(y_a, labels_a)
    ax_a.set_xlim(0, max(vals_a) * 1.18)
    ax_a.set_xlabel("Unique pre-tokenized ByteBPE-8k tokens (Millions)", fontsize=8.8, color=FT_CHARCOAL)
    total_tok_b = sum(manifests[k]["counts"]["train_total_tokens"] for k, _, _ in src_rows) / 1e9
    ax_a.set_title(f"A. Public Spanish Token Inventory ({total_tok_b:.2f}B Total)", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel B: 2.0B Mid-Training Two-Stage WSD Mix (%) ---
    style_ax(ax_b)
    mix_order = [
        ("chatsubs_es_v1", "ChatSubs"),
        ("madlad_es419_v1", "MADLAD\nes-419"),
        ("fineweb2_hq_es", "FineWeb2\n-HQ"),
        ("wiki_es", "Wiki ES"),
        ("wildchat_latam_es_v1", "WildChat\nLatAm"),
        ("oasst1_es", "OASST\n1+2"),
    ]
    x_b = np.arange(len(mix_order))
    s1_vals, s2_vals = [], []
    for key, _ in mix_order:
        if key == "oasst1_es":
            s1_vals.append((manifests["oasst1_es"]["stage1_weight"] + manifests["oasst2_es"]["stage1_weight"]) * 100.0)
            s2_vals.append((manifests["oasst1_es"]["stage2_weight"] + manifests["oasst2_es"]["stage2_weight"]) * 100.0)
        else:
            s1_vals.append(manifests[key]["stage1_weight"] * 100.0)
            s2_vals.append(manifests[key]["stage2_weight"] * 100.0)
    w_b = 0.36
    b_s1 = ax_b.bar(x_b - w_b / 2, s1_vals, width=w_b, color=FT_RED, label="Stage 1 (0–1.6B)", zorder=3)
    b_s2 = ax_b.bar(x_b + w_b / 2, s2_vals, width=w_b, color=FT_CRIMSON, label="Stage 2 Cooldown (1.6–2.0B)", zorder=3)
    for bx in list(b_s1) + list(b_s2):
        h = bx.get_height()
        ax_b.text(bx.get_x() + bx.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=FT_CHARCOAL)
    ax_b.set_xticks(x_b, [lbl for _, lbl in mix_order])
    ax_b.set_ylim(0, 72)
    ax_b.set_ylabel("Curriculum share (%)", fontsize=8.8, color=FT_CHARCOAL)
    ax_b.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.8, loc="upper right")
    ax_b.set_title("B. 2.0B Conversational Mid-Training Mix", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel C: Frozen 4.0B Base Step-0 Domain BPB Gap ---
    style_ax(ax_c)
    s0 = data["step0_frozen_base_bpb"]
    doms_c = [
        ("OASST1 ES\nDev (1024)", s0["oasst_1024_bpb"], FT_WARM_GRAY),
        ("FineWeb2\nDev (1024)", s0["web_1024_bpb"], FT_WARM_GRAY),
        ("ChatSubs ES\nDev (New 1024)", s0["chatsubs_dev_1024"]["dev_bits_per_utf8_byte"], FT_CRIMSON),
        ("WhatsApp v3\nDev (Local Only)", s0["wa_v3_dev_1024_bpb"], FT_RED),
    ]
    x_c = np.arange(len(doms_c))
    vals_c = [v for _, v, _ in doms_c]
    cols_c = [c for _, _, c in doms_c]
    bars_c = ax_c.bar(x_c, vals_c, width=0.52, color=cols_c, zorder=3)
    for bx, v in zip(bars_c, vals_c):
        ax_c.text(bx.get_x() + bx.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=FT_CHARCOAL)
    ax_c.set_xticks(x_c, [lbl for lbl, _, _ in doms_c])
    ax_c.set_ylim(0, max(vals_c) * 1.22)
    ax_c.set_ylabel("Bits per UTF-8 byte (lower is better)", fontsize=8.8, color=FT_CHARCOAL)
    ax_c.set_title("C. Frozen 4.0B Base Domain Gap Before Mid-Training", loc="left", fontsize=11, fontweight="bold", pad=8)

    # --- Panel D: Staged RunPod L40S Cost Curve ---
    style_ax(ax_d)
    costs = data["runpod_cost_projections"]
    ms_x = [c["tokens_m"] for c in costs]
    usd_elap = [c["est_usd_elapsed"] for c in costs]
    usd_bnc = [c["est_usd_bench"] for c in costs]
    ax_d.plot(ms_x, usd_elap, color=FT_CRIMSON, linewidth=2.4, marker="o", markersize=6, label="Historical elapsed ($4.92/B @ L40S)", zorder=4)
    ax_d.plot(ms_x, usd_bnc, color=FT_LIGHT_RED, linewidth=1.7, linestyle="--", marker="s", markersize=4.8, label="Benchmark throughput ($4.57/B)", zorder=3)
    for xpt, ypt in zip(ms_x, usd_elap):
        ax_d.text(xpt, ypt + 0.45, f"${ypt:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=FT_CHARCOAL)
    ax_d.axhline(14.0, color=FT_RED, linestyle=":", linewidth=1.4, label="Step 5/6 training cost guard ($14.0)", zorder=2)
    ax_d.axhline(30.0, color=FT_WARM_GRAY, linestyle="-.", linewidth=1.3, label="Total RunPod ceiling ($30.0)", zorder=2)
    ax_d.set_xticks(ms_x, ["250M\n(Gate)", "500M", "1.0B", "1.6B", "2.0B\n(Target)"])
    ax_d.set_ylim(0, 33.5)
    ax_d.set_xlabel("Additional public mid-training tokens", fontsize=8.8, color=FT_CHARCOAL)
    ax_d.set_ylabel("Estimated cloud spend (USD)", fontsize=8.8, color=FT_CHARCOAL)
    ax_d.legend(frameon=True, facecolor=BG_WHITE, edgecolor=FT_GRID, fontsize=7.3, loc="upper left")
    ax_d.set_title("D. Staged RunPod L40S Cost vs. $14/$30 Guardrails", loc="left", fontsize=11, fontweight="bold", pad=8, parse_math=False)

    fig.add_artist(plt.Line2D([0.055, 0.965], [0.972, 0.972], color=FT_CRIMSON, linewidth=3.2, transform=fig.transFigure))
    fig.text(0.055, 0.935, "Step 5 Conversational Mid-Training Readiness & Domain Gap", fontsize=15.5, fontweight="bold", color=FT_CHARCOAL)
    fig.text(
        0.055,
        0.903,
        "1.19B new clean Spanish dialogue & LatAm tokens sharded + 2.0B WSD curriculum & Step-0 baseline verified locally ($0 cloud spend)",
        fontsize=10.0,
        color=FT_MUTED,
    )
    fig.text(
        0.055,
        0.018,
        "Source: Local ByteBPE-8k shard manifests, Zenodo ChatSubs ES, MADLAD es-419, WildChat LatAm ES, and historical Step 8 L40S benchmark (66.8k tok/s).",
        fontsize=8.0,
        color=FT_MUTED,
    )

    plt.subplots_adjust(left=0.14, right=0.955, top=0.845, bottom=0.09, wspace=0.25, hspace=0.36)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved FT prep chart: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
