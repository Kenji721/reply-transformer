"use client";

import { useState } from "react";
import {
  BEST_OF_8_ROWS,
  BPB_COMPARISON,
  KB20_RANKINGS,
  LIVE_DEPLOYMENT_CHECKS,
  MIDTRAIN_DELTAS,
  SCALING_PROGRESSION,
  SEALED_RANKINGS,
  SFT_COMPARISON,
} from "@/lib/benchmarks";

type TabId = "bpb" | "judging" | "sampling" | "deployment";

const TABS: Array<{ id: TabId; label: string; badge: string }> = [
  { id: "bpb", label: "Held-Out BPB & Scaling", badge: "6 checkpoints" },
  { id: "judging", label: "Blind 4-Way Judging", badge: "KB-20 & Sealed" },
  { id: "sampling", label: "Pass@1 vs. Best-of-8", badge: "200 draws" },
  { id: "deployment", label: "Live Verification", badge: "Modal L4" },
];

/** Compute a normalized inverse width percentage so lower BPB yields a wider progress bar. */
function bpbBarWidth(value: number, minVal = 0.85, maxVal = 2.25): number {
  const clamped = Math.min(Math.max(value, minVal), maxVal);
  const score = 1 - (clamped - minVal) / (maxVal - minVal);
  return Math.round(18 + score * 82);
}

/** Render a compact badge distinguishing owned scratch checkpoints from external references. */
function FamilyBadge({ family }: { family: "scratch" | "external" }) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-[10px] ${
        family === "scratch"
          ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)] text-[var(--olive-ink)]"
          : "border-[var(--amber-border)] bg-[var(--amber-bg)] text-[var(--amber-ink)]"
      }`}
    >
      {family === "scratch" ? "Scratch 176.2M" : "External 1.54B ref"}
    </span>
  );
}

/** Interactive tabbed explorer presenting held-out likelihood, blind judge rankings, pass@8 scaling, and live Modal L4 checks. */
export default function BenchmarkExplorer() {
  const [activeTab, setActiveTab] = useState<TabId>("bpb");

  return (
    <section
      aria-labelledby="benchmark-explorer-heading"
      className="space-y-6"
    >
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            Interactive Evaluation Explorer
          </p>
          <h2
            id="benchmark-explorer-heading"
            className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]"
          >
            Full Quantitative Evidence Across Views
          </h2>
        </div>

        <div
          role="tablist"
          aria-label="Benchmark views"
          className="flex flex-wrap gap-1.5 rounded-2xl border border-[var(--border)] bg-[var(--bg-recessed)] p-1.5"
        >
          {TABS.map((tab) => {
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                id={`benchmark-tab-${tab.id}`}
                type="button"
                role="tab"
                aria-selected={selected}
                aria-controls={`benchmark-panel-${tab.id}`}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs font-medium transition cursor-pointer ${
                  selected
                    ? "bg-[var(--olive)] text-white shadow-2xs"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)] hover:bg-[var(--bg-surface)]/70"
                }`}
              >
                <span>{tab.label}</span>
                <span
                  className={`font-mono text-[10px] rounded-full px-1.5 py-0.5 ${
                    selected
                      ? "bg-white/15 text-white"
                      : "bg-[var(--bg-surface)] text-[var(--ink-subtle)] border border-[var(--border)]"
                  }`}
                >
                  {tab.badge}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {activeTab === "bpb" && (
        <div
          id="benchmark-panel-bpb"
          role="tabpanel"
          aria-labelledby="benchmark-tab-bpb"
          className="space-y-6"
        >
          {/* Reference BPB Comparison with Inline Visual Bars */}
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                Tokenizer-Agnostic Held-Out Likelihood (Bits per Byte ↓)
              </h3>
              <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                Normalized per UTF-8 byte · wider bar = lower BPB (better fit)
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums border-collapse">
                <thead>
                  <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                    <th className="py-3 px-4 font-semibold">Checkpoint</th>
                    <th className="py-3 px-4 font-semibold">Origin</th>
                    <th className="py-3 px-4 font-semibold">WA v3 Dev (507) ↓</th>
                    <th className="py-3 px-4 font-semibold">Synth v2 Dev (37) ↓</th>
                    <th className="py-3 px-4 font-semibold">Sealed Test (35) ↓</th>
                  </tr>
                </thead>
                <tbody>
                  {BPB_COMPARISON.map((row) => (
                    <tr
                      key={row.model}
                      className={`border-b last:border-b-0 border-[var(--border)] ${
                        row.bestWa || row.bestSealed
                          ? "bg-[var(--bg-olive-wash)]/40"
                          : ""
                      }`}
                    >
                      <td className="py-3 px-4 font-medium text-[var(--ink)]">
                        {row.model}
                      </td>
                      <td className="py-3 px-4">
                        <FamilyBadge family={row.family} />
                      </td>
                      <td className="py-3 px-4 font-mono">
                        <div className="flex items-center gap-2.5">
                          <span
                            className={`w-14 ${
                              row.bestWa
                                ? "font-semibold text-[var(--olive-ink)]"
                                : "text-[var(--ink)]"
                            }`}
                          >
                            {row.wa}
                          </span>
                          <div className="hidden sm:block h-1.5 w-24 rounded-full bg-[var(--bg-recessed)] overflow-hidden">
                            <div
                              className={`h-full rounded-full ${
                                row.family === "scratch"
                                  ? "bg-[var(--olive)]"
                                  : "bg-[var(--amber-ink)]/70"
                              }`}
                              style={{ width: `${bpbBarWidth(row.waNum, 1.5, 2.2)}%` }}
                            />
                          </div>
                        </div>
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--ink)]">
                        {row.synth}
                      </td>
                      <td className="py-3 px-4 font-mono">
                        <div className="flex items-center gap-2.5">
                          <span
                            className={`w-14 ${
                              row.bestSealed
                                ? "font-semibold text-[var(--olive-ink)]"
                                : "text-[var(--ink)]"
                            }`}
                          >
                            {row.sealed}
                          </span>
                          <div className="hidden sm:block h-1.5 w-24 rounded-full bg-[var(--bg-recessed)] overflow-hidden">
                            <div
                              className={`h-full rounded-full ${
                                row.family === "scratch"
                                  ? "bg-[var(--olive)]"
                                  : "bg-[var(--amber-ink)]/70"
                              }`}
                              style={{
                                width: `${bpbBarWidth(row.sealedNum, 0.85, 1.5)}%`,
                              }}
                            />
                          </div>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-start">
            {/* Scaling Progression Matrix */}
            <div className="lg:col-span-2 rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
              <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50">
                <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                  From-Scratch Scaling &amp; Stage Progression (BPB ↓)
                </h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs tabular-nums border-collapse">
                  <thead>
                    <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                      <th className="py-2.5 px-3 font-semibold">Scale · Tokens</th>
                      <th className="py-2.5 px-3 font-semibold">Ctx / Vocab</th>
                      <th className="py-2.5 px-3 font-semibold">Web 800</th>
                      <th className="py-2.5 px-3 font-semibold">OASST 1,370</th>
                      <th className="py-2.5 px-3 font-semibold">ChatSubs 500</th>
                      <th className="py-2.5 px-3 font-semibold">WA 507</th>
                      <th className="py-2.5 px-3 font-semibold">Sealed 35</th>
                    </tr>
                  </thead>
                  <tbody>
                    {SCALING_PROGRESSION.map((row) => (
                      <tr
                        key={row.stage}
                        className={`border-b last:border-b-0 border-[var(--border)] ${
                          row.highlight
                            ? "bg-[var(--bg-olive-wash)]/55 font-semibold"
                            : ""
                        }`}
                      >
                        <td className="py-2.5 px-3 font-mono text-[var(--ink)] whitespace-nowrap">
                          {row.stage}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[var(--ink-muted)] whitespace-nowrap">
                          {row.ctxVocab}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[var(--ink)]">
                          {row.web}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[var(--ink)]">
                          {row.oasst}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[var(--ink)]">
                          {row.chatsubs}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[var(--olive-ink)]">
                          {row.wa}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[var(--olive-ink)]">
                          {row.sealed}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="px-4 py-2.5 border-t border-[var(--border)] bg-[var(--bg-canvas)]/50 text-[11px] text-[var(--ink-muted)]">
                Earlier 2K-vocab pilots scored{" "}
                <span className="font-mono text-[var(--ink)]">1.6707</span>{" "}
                (3.72M @ 100M tokens) and{" "}
                <span className="font-mono text-[var(--ink)]">1.7764</span>{" "}
                vs.{" "}
                <span className="font-mono text-[var(--ink)]">1.8246</span>{" "}
                (11.53M vs. 3.72M @ 25M tokens) on their own pilot dev split.
              </p>
            </div>

            {/* Mid-Training Spoken Shift Summary */}
            <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
              <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50">
                <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                  +4.4B Mid-Training Delta
                </h3>
              </div>
              <div className="divide-y divide-[var(--border)]">
                {MIDTRAIN_DELTAS.map((item) => (
                  <div key={item.split} className="p-4 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[var(--ink)]">
                        {item.split}
                      </span>
                      <span className="font-mono text-xs font-semibold text-[var(--olive-ink)]">
                        {item.delta}
                      </span>
                    </div>
                    <div className="font-mono text-[11px] text-[var(--ink-muted)]">
                      {item.before} → {item.after} BPB
                    </div>
                    <p className="text-[11px] text-[var(--ink-subtle)]">
                      {item.note}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {activeTab === "judging" && (
        <div
          id="benchmark-panel-judging"
          role="tabpanel"
          aria-labelledby="benchmark-tab-judging"
          className="grid grid-cols-1 lg:grid-cols-2 gap-6"
        >
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
            <div className="space-y-1">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                KenjiBench-20 · 60 Comparisons (20 Tasks × 3 Seeds)
              </p>
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                Exact 35.83% blind tie with 8.8× larger Qwen2.5-1.5B LoRA
              </h3>
            </div>

            <div className="space-y-3.5">
              {KB20_RANKINGS.map((row) => (
                <div
                  key={row.name}
                  className={`rounded-xl border p-4 space-y-2 ${
                    row.accent
                      ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)]/55"
                      : "border-[var(--border)] bg-[var(--bg-canvas)]/55"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-[var(--ink)]">
                        {row.name}
                      </span>
                      <FamilyBadge family={row.family} />
                    </div>
                    <span className="font-mono text-xs font-semibold tabular-nums text-[var(--olive-ink)]">
                      {row.share.toFixed(2)}% win
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-[var(--bg-surface)] border border-[var(--border)] overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        row.family === "scratch"
                          ? "bg-[var(--olive)]"
                          : "bg-[var(--amber-ink)]/75"
                      }`}
                      style={{ width: `${row.share}%` }}
                    />
                  </div>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-[var(--ink-muted)]">
                    <span>Sense {row.sense}</span>
                    <span>Voice {row.voice}</span>
                    <span>Persona {row.persona}</span>
                    <span>MAE {row.mae}</span>
                    <span>WA-40 fail {row.wa40Fail}</span>
                  </div>
                  {row.note && (
                    <p className="text-[11px] text-[var(--ink-muted)]">
                      {row.note}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
            <div className="space-y-1">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                Single-Use Sealed Test · 35 Untouched Synthetic Cases
              </p>
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                Near-even 1v1 (51.43% vs. 48.57%) &amp; Scratch persona lead
              </h3>
            </div>

            <div className="space-y-3.5">
              {SEALED_RANKINGS.map((row) => (
                <div
                  key={row.name}
                  className={`rounded-xl border p-4 space-y-2 ${
                    row.accent
                      ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)]/55"
                      : "border-[var(--border)] bg-[var(--bg-canvas)]/55"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-[var(--ink)]">
                        {row.name}
                      </span>
                      <FamilyBadge family={row.family} />
                    </div>
                    <span className="font-mono text-xs font-semibold tabular-nums text-[var(--olive-ink)]">
                      {row.share.toFixed(2)}% win
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-[var(--bg-surface)] border border-[var(--border)] overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        row.family === "scratch"
                          ? "bg-[var(--olive)]"
                          : "bg-[var(--amber-ink)]/75"
                      }`}
                      style={{ width: `${row.share}%` }}
                    />
                  </div>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-[var(--ink-muted)]">
                    <span>Sense {row.sense}</span>
                    <span>Voice {row.voice}</span>
                    <span>Persona {row.persona}</span>
                    <span>MAE {row.mae}</span>
                  </div>
                  <p className="text-[11px] text-[var(--ink-muted)]">
                    {row.note}
                  </p>
                </div>
              ))}
            </div>
          </article>
        </div>
      )}

      {activeTab === "sampling" && (
        <div
          id="benchmark-panel-sampling"
          role="tabpanel"
          aria-labelledby="benchmark-tab-sampling"
          className="space-y-6"
        >
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div>
                <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                  Best-of-8 Sampling Diagnostic · 25 Prompts × 8 Draws (200 Replies Each)
                </p>
                <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                  From 27.5% pass@1 (95% CI 15.0%–41.0%) to 68.0% pass@8 (+20.0 pp over Qwen LoRA)
                </h3>
              </div>
              <span className="font-mono text-xs text-[var(--ink-muted)]">
                55 / 200 single draws · 17 / 25 prompts solved
              </span>
            </div>

            <div className="space-y-4">
              {BEST_OF_8_ROWS.map((row) => (
                <div
                  key={row.label}
                  className={`rounded-xl border p-4 space-y-3 ${
                    row.highlight
                      ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)]/55"
                      : "border-[var(--border)] bg-[var(--bg-canvas)]/55"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs sm:text-sm font-semibold text-[var(--ink)]">
                        {row.label}
                      </span>
                      <FamilyBadge family={row.family} />
                    </div>
                    <div className="flex flex-wrap gap-3 font-mono text-[11px] text-[var(--ink-muted)]">
                      <span>Prompts solved: {row.fraction}</span>
                      <span>Sense {row.sense}</span>
                      <span>{row.failures}</span>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] font-mono">
                        <span className="text-[var(--ink-muted)]">pass@1</span>
                        <span className="font-semibold text-[var(--ink)]">
                          {row.pass1.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-[var(--bg-surface)] border border-[var(--border)] overflow-hidden">
                        <div
                          className="h-full rounded-full bg-[var(--olive-moss)]"
                          style={{ width: `${row.pass1}%` }}
                        />
                      </div>
                    </div>
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] font-mono">
                        <span className="text-[var(--ink-muted)]">pass@8</span>
                        <span className="font-semibold text-[var(--olive-ink)]">
                          {row.pass8.toFixed(1)}% ({row.fraction})
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-[var(--bg-surface)] border border-[var(--border)] overflow-hidden">
                        <div
                          className="h-full rounded-full bg-[var(--olive)]"
                          style={{ width: `${row.pass8}%` }}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </article>

          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50">
              <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                Why We Stopped SFT at Epoch 1 (256 Updates vs. 512 Overfit Check)
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums border-collapse">
                <thead>
                  <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                    <th className="py-3 px-4 font-semibold">Supervised Run</th>
                    <th className="py-3 px-4 font-semibold">Updates</th>
                    <th className="py-3 px-4 font-semibold">WA v3 Dev BPB ↓</th>
                    <th className="py-3 px-4 font-semibold">Synth v2 Dev BPB ↓</th>
                  </tr>
                </thead>
                <tbody>
                  {SFT_COMPARISON.map((row) => (
                    <tr
                      key={row.run}
                      className={`border-b last:border-b-0 border-[var(--border)] ${
                        row.highlight
                          ? "bg-[var(--bg-olive-wash)]/45 font-semibold"
                          : ""
                      }`}
                    >
                      <td className="py-3 px-4 text-[var(--ink)]">{row.run}</td>
                      <td className="py-3 px-4 font-mono text-[var(--ink-muted)]">
                        {row.updates}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                        {row.wa}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                        {row.synth}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {activeTab === "deployment" && (
        <div
          id="benchmark-panel-deployment"
          role="tabpanel"
          aria-labelledby="benchmark-tab-deployment"
          className="space-y-4"
        >
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {LIVE_DEPLOYMENT_CHECKS.map((item) => (
              <article
                key={item.label}
                className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2"
              >
                <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                  {item.label}
                </p>
                <div className="font-serif text-2xl font-medium text-[var(--ink)] tabular-nums">
                  {item.value}
                </div>
                <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
                  {item.detail}
                </p>
              </article>
            ))}
          </div>

          <p className="rounded-2xl border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] px-5 py-4 text-xs leading-relaxed text-[var(--olive-ink)]">
            <strong className="font-semibold">Serving clarification:</strong>{" "}
            All deployed endpoints run our{" "}
            <span className="font-mono font-semibold">176,198,400</span>
            -parameter from-scratch Transformer (with{" "}
            <span className="font-mono">final</span> selected by default and 3
            earlier project checkpoints selectable for comparison).{" "}
            <span className="font-mono">Qwen2.5-1.5B</span> LoRA is shown
            strictly as an offline diagnostic comparator and is never served in
            production.
          </p>
        </div>
      )}
    </section>
  );
}
