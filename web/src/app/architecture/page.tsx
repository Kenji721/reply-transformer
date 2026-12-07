import Link from "next/link";
import type { Metadata } from "next";
import TransformerDiagram from "@/components/TransformerDiagram";
import {
  ArrowRightIcon,
  CpuIcon,
  LayersIcon,
  SlidersIcon,
  SparklesIcon,
} from "@/components/Icons";

export const metadata: Metadata = {
  title: "Architecture · Reply Transformer",
  description:
    "Decoder architecture, data engineering, optimization schedules, and serving topology for the 176.2M-parameter Spanish reply transformer.",
};

const HEADLINE_KPIS = [
  {
    label: "Total Parameters",
    value: "176,198,400",
    sub: "~176.2M · 24 layers · d_model = 768",
  },
  {
    label: "Attention & MLP",
    value: "12 Heads · 2,048",
    sub: "64 head_dim · SwiGLU · RoPE θ = 10,000",
  },
  {
    label: "Public Pre/Mid-Train",
    value: "8.4B Tokens",
    sub: "4.0B L40S pretrain + 4.4B H100 mid-train",
  },
  {
    label: "Byte-BPE Vocabulary",
    value: "8,192 Tokens",
    sub: "100% UTF-8 lossless · 1,024 ctx",
  },
];

const PARAM_BREAKDOWN = [
  {
    component: "Token Embedding (tied with LM head)",
    shape: "8,192 × 768",
    params: "6,291,456",
    share: "3.57%",
  },
  {
    component: "24× Causal Self-Attention (qkv_proj + o_proj)",
    shape: "24 × 2,359,296",
    params: "56,623,104",
    share: "32.14%",
  },
  {
    component: "24× SwiGLU FFN (gate_up_proj + down_proj)",
    shape: "24 × 4,718,592",
    params: "113,246,208",
    share: "64.27%",
  },
  {
    component: "49× RMSNorm (24×2 block + 1 final)",
    shape: "49 × 768",
    params: "37,632",
    share: "0.02%",
  },
];

const STAGE1_CORPUS = [
  {
    source: "FineWeb2-HQ ES",
    drawn: "3.74B",
    weight: "1.0000×",
    role: "Top-10% Spanish web prose",
  },
  {
    source: "Wikipedia ES",
    drawn: "243.8M",
    weight: "0.4764×",
    role: "Encyclopedic articles",
  },
  {
    source: "OASST1 ES",
    drawn: "6.87M",
    weight: "1.8028×",
    role: "Assistant dialogue",
  },
  {
    source: "OASST2 ES",
    drawn: "9.19M",
    weight: "1.7736×",
    role: "Assistant dialogue",
  },
];

const STAGE2_POOL = [
  {
    source: "ChatSubs ES",
    volume: "629.7M tokens",
    scale: "9.93M film scenes",
    role: "Casual spoken turns",
  },
  {
    source: "MADLAD es-419",
    volume: "539.8M tokens",
    scale: "182.8K .mx docs",
    role: "Latin American registers",
  },
  {
    source: "WildChat LatAm",
    volume: "19.8M tokens",
    scale: "9,872 dialogues",
    role: "Multi-turn intent shifts",
  },
  {
    source: "Step 8 Replay Pool",
    volume: "Balanced in 5.45B",
    scale: "Web + Wiki + OASST",
    role: "Retain Spanish fluency",
  },
];

const VOICE_STATS = [
  { label: "hahaha vs jaja", value: "576 : 1", detail: "Dominant laugh spelling" },
  { label: "Omitted opening ¿", value: "99.78%", detail: "Question phrasing style" },
  { label: "Omitted final .", value: "99.79%", detail: "Bubble-ending punctuation" },
  { label: "Emoji rate", value: "0.79%", detail: "Minimal emoji footprint" },
];

const BUBBLE_CADENCE = [
  { bubbles: "1 bubble", share: 47.1 },
  { bubbles: "2 bubbles", share: 33.0 },
  { bubbles: "3 bubbles", share: 13.0 },
  { bubbles: "4 bubbles", share: 4.4 },
];

const OPTIMIZATION_MATRIX = [
  {
    stage: "Pretraining (4.0B)",
    hardware: "1× NVIDIA L40S",
    schedule: "WSD: 0 → 3e−4 → 3e−5",
    budget: "61,036 updates · 65,536 tok/step",
    notes: "BF16 + FP32 master · AdamW wd = 0.1 (2D only)",
  },
  {
    stage: "Mid-Training (+4.4B)",
    hardware: "1× NVIDIA H100",
    schedule: "Resumed WSD on conv pool",
    budget: "67,139 updates",
    notes: "BF16 + FP32 master · ChatSubs 1.4330 → 1.1378",
  },
  {
    stage: "Masked SFT (v3.1 2×)",
    hardware: "Apple M4 MPS",
    schedule: "lr = 3e−5 · wd = 0.05",
    budget: "256 updates (1 ep) · eff batch 16",
    notes: "Loss on <REPLY>+EOS only (prompt masked −100)",
  },
  {
    stage: "Preference DPO+NLL",
    hardware: "Apple M4 MPS",
    schedule: "lr = 1e−5 · β = 2.0, α_nll = 0.5",
    budget: "Best step 64 (1,297 train pairs)",
    notes: "83.11% pref dev acc · 0.0% WA-40 hard fails",
  },
  {
    stage: "Qwen2.5-1.5B LoRA",
    hardware: "Apple M4 MLX",
    schedule: "lr = 3e−4 · r = 16, scale = 2.0",
    budget: "256 updates · upper 16/28 blocks",
    notes: "10.55M trainable (0.6835%) · grad_norm_max 10.10",
  },
];

const DYNAMICS_CARDS = [
  {
    title: "WSD Schedule & Residual Scaling",
    badge: "Pretraining",
    body: "Linear warmup over 1,000 steps (65.5M tokens), a constant 3e−4 plateau across 90% of the run (3.60B tokens), and cosine cooldown to 3e−5 over the final 400M tokens. Output projections (o_proj, down_proj) scale initialization std by 0.02 / √(2L), and 1D RMSNorm weights are exempt from weight decay.",
  },
  {
    title: "The Epoch-1 SFT Stopping Point",
    badge: "Generalization",
    body: "Extending midtrain4p4b SFT to two full epochs (512 updates) reached 1.5972 WA BPB at step 256 before rebounding to 1.6509 WA and 1.0559 Synth by step 512. Stopping after one matched epoch (256 updates) preserved 1.6038 WA BPB and 0.9508 Synth BPB.",
  },
  {
    title: "DPO+NLL Margin + Anchor Balance",
    badge: "Alignment",
    body: "Pairing Direct Preference Optimization (β = 2.0) with a chosen-reply likelihood anchor (α_nll = 0.5) pushed held-out preference accuracy from 5.41% to 83.11% by step 64 and eliminated WA-40 structural hard failures (0.0%) while keeping WA v3 BPB bounded at 1.6909.",
  },
  {
    title: "Stabilizing Qwen2.5-1.5B MLX LoRA",
    badge: "Comparison",
    body: "Restricting adapters (rank 16, dropout 0.05) to the top 16 of 28 blocks and lowering LoRA scale from 32.0 to 2.0 improved WA v3 dev BPB (1.6558 → 1.6376) with bounded gradients (grad_norm_max = 10.0979, 0 steps > 100, 4,542.9 MiB peak Metal memory, reload_verified = true).",
  },
];

export default function ArchitecturePage() {
  return (
    <main className="mx-auto max-w-[1440px] px-4 sm:px-6 lg:px-8 py-8 sm:py-12 space-y-14">
      {/* Header & Headline KPIs */}
      <header className="space-y-8">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="space-y-3 max-w-3xl">
            <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
              Technical Reference · From-Scratch Transformer
            </p>
            <h1 className="font-serif text-4xl sm:text-5xl font-medium tracking-tight text-[var(--ink)] leading-[1.08]">
              Inside the Reply Transformer
            </h1>
            <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
              Every architectural choice, dataset ratio, optimization schedule,
              and serving boundary behind the{" "}
              <strong className="font-semibold text-[var(--ink)]">
                176.2M-parameter
              </strong>{" "}
              Mexican Spanish conversational decoder trained from random weights.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <Link
              href="/training"
              className="inline-flex items-center gap-2 rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] hover:bg-[var(--bg-olive-wash)]/70 px-4 py-2 text-xs font-semibold text-[var(--olive-ink)] transition"
            >
              <span>Training Story</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
            <Link
              href="/benchmarks"
              className="inline-flex items-center gap-2 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-recessed)]/70 px-4 py-2 text-xs font-semibold text-[var(--ink)] transition"
            >
              <span>Benchmarks</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
            <Link
              href="/"
              className="inline-flex items-center gap-2 rounded-full bg-[var(--olive)] hover:bg-[var(--olive-deep)] px-4 py-2 text-xs font-medium text-white transition shadow-2xs"
            >
              <span>Open Playground</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {HEADLINE_KPIS.map((kpi) => (
            <article
              key={kpi.label}
              className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 shadow-2xs space-y-2"
            >
              <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]">
                {kpi.label}
              </div>
              <div className="font-serif text-2xl sm:text-3xl font-medium tabular-nums text-[var(--ink)]">
                {kpi.value}
              </div>
              <p className="text-xs text-[var(--ink-muted)] leading-relaxed">
                {kpi.sub}
              </p>
            </article>
          ))}
        </div>
      </header>

      {/* 01 · Model Architecture */}
      <section className="space-y-6 pt-8 border-t border-[var(--border)]">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            01 · Model Architecture
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            ModernDecoder &amp; Lossless Byte-BPE
          </h2>
          <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
            Built in{" "}
            <code className="font-mono text-xs text-[var(--ink)]">
              modern_decoder.py
            </code>{" "}
            with 24 Pre-RMSNorm decoder blocks, RoPE positional rotations, causal
            Flash SDPA, SwiGLU feed-forward projections, and a tied{" "}
            <span className="tabular-nums">8,192</span>-entry Byte-BPE
            vocabulary.
          </p>
        </div>

        <TransformerDiagram />

        {/* Parameter Accounting Table */}
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
              Exact Parameter Accounting
            </h3>
            <span className="font-mono text-[11px] text-[var(--olive-ink)] bg-[var(--bg-olive-wash)] border border-[var(--olive-border)] px-2.5 py-0.5 rounded-full">
              176,198,400 Total Weights
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                  <th className="py-3 px-4 font-semibold">Module Group</th>
                  <th className="py-3 px-4 font-semibold">Dimensions</th>
                  <th className="py-3 px-4 font-semibold">Parameters</th>
                  <th className="py-3 px-4 font-semibold">Model Share</th>
                </tr>
              </thead>
              <tbody>
                {PARAM_BREAKDOWN.map((row) => (
                  <tr
                    key={row.component}
                    className="border-b border-[var(--border)]"
                  >
                    <td className="py-3 px-4 font-medium text-[var(--ink)]">
                      {row.component}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink-muted)]">
                      {row.shape}
                    </td>
                    <td className="py-3 px-4 font-mono font-semibold text-[var(--ink)]">
                      {row.params}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                      {row.share}
                    </td>
                  </tr>
                ))}
                <tr className="bg-[var(--bg-olive-wash)]/45 font-semibold">
                  <td className="py-3 px-4 text-[var(--ink)]">
                    Total (ModernDecoder)
                  </td>
                  <td className="py-3 px-4 font-mono text-[var(--ink-muted)]">
                    24 layers · 1,024 ctx
                  </td>
                  <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                    176,198,400
                  </td>
                  <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                    100.00%
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* 3 Design Rationale Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]">
              <LayersIcon className="w-4 h-4 text-[var(--olive)]" />
              <span>Width vs. Depth Scaling (100M Screening)</span>
            </div>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              In 100M-token prototype ablations, web BPB dropped from{" "}
              <span className="font-mono font-medium text-[var(--ink)]">
                1.4295
              </span>{" "}
              (10L × 384d) to{" "}
              <span className="font-mono font-medium text-[var(--ink)]">
                1.4138
              </span>{" "}
              (16L × 384d) and{" "}
              <span className="font-mono font-medium text-[var(--ink)]">
                1.3809
              </span>{" "}
              (16L × 512d), showing wider hidden state gains that motivated the{" "}
              <span className="font-mono font-medium text-[var(--ink)]">
                24L × 768d
              </span>{" "}
              production shape.
            </p>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]">
              <SparklesIcon className="w-4 h-4 text-[var(--olive)]" />
              <span>Context Window (256 → 1,024)</span>
            </div>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              Expanding native context from 256 to 1,024 tokens lifted the share
              of complete WhatsApp conversation episodes fitting without
              truncation from{" "}
              <span className="font-mono font-medium text-[var(--ink)]">
                60.13%
              </span>{" "}
              to{" "}
              <span className="font-mono font-medium text-[var(--ink)]">
                88.45%
              </span>{" "}
              (+28.32 pp across 8,872 candidates).
            </p>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]">
              <CpuIcon className="w-4 h-4 text-[var(--olive)]" />
              <span>Lossless 8,192-Token Byte-BPE</span>
            </div>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              <code className="font-mono text-[var(--ink)]">
                byte_bpe_8k_v2.json
              </code>{" "}
              (BOS = 0, EOS = 1) round-trips 100% of UTF-8 text without{" "}
              <code className="font-mono">&lt;UNK&gt;</code>, compressing{" "}
              <span className="font-mono font-medium text-[var(--ink)]">
                3.820
              </span>{" "}
              bytes/tok on web Spanish and{" "}
              <span className="font-mono font-medium text-[var(--ink)]">
                2.409
              </span>{" "}
              bytes/tok on WhatsApp while capping embedding cost at 3.57%.
            </p>
          </article>
        </div>
      </section>

      {/* 02 · Data Engineering */}
      <section className="space-y-6 pt-8 border-t border-[var(--border)]">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            02 · Data Engineering
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            8.4B Public Corpus Stream, WhatsApp v3 &amp; Persona Mixes
          </h2>
          <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
            Training progressed from general Spanish grammar to spoken regional
            dialogue, followed by cleaned real WhatsApp turns, synthetic persona
            scenarios, and pairwise preferences.
          </p>
        </div>

        {/* Side-by-Side Public Corpus Tables */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                Stage 1 · Pretraining Stream (4.0B Drawn)
              </h3>
              <span className="font-mono text-[11px] text-[var(--olive-ink)] bg-[var(--bg-olive-wash)] border border-[var(--olive-border)] px-2 py-0.5 rounded-full">
                99.6% formal · 0.4% dialogue
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums border-collapse">
                <thead>
                  <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                    <th className="py-3 px-4 font-semibold">Source</th>
                    <th className="py-3 px-4 font-semibold">Tokens Drawn</th>
                    <th className="py-3 px-4 font-semibold">Epochs</th>
                    <th className="py-3 px-4 font-semibold">Role</th>
                  </tr>
                </thead>
                <tbody>
                  {STAGE1_CORPUS.map((row) => (
                    <tr
                      key={row.source}
                      className="border-b last:border-b-0 border-[var(--border)]"
                    >
                      <td className="py-3 px-4 font-medium text-[var(--ink)]">
                        {row.source}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--ink)]">
                        {row.drawn}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                        {row.weight}
                      </td>
                      <td className="py-3 px-4 text-[var(--ink-muted)]">
                        {row.role}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                Stage 2 · Mid-Training Pool (4.4B / 5.45B)
              </h3>
              <span className="font-mono text-[11px] text-[var(--olive-ink)] bg-[var(--bg-olive-wash)] border border-[var(--olive-border)] px-2 py-0.5 rounded-full">
                LatAm + Spoken Shift
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums border-collapse">
                <thead>
                  <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                    <th className="py-3 px-4 font-semibold">Source</th>
                    <th className="py-3 px-4 font-semibold">Volume</th>
                    <th className="py-3 px-4 font-semibold">Coverage</th>
                    <th className="py-3 px-4 font-semibold">Role</th>
                  </tr>
                </thead>
                <tbody>
                  {STAGE2_POOL.map((row) => (
                    <tr
                      key={row.source}
                      className="border-b last:border-b-0 border-[var(--border)]"
                    >
                      <td className="py-3 px-4 font-medium text-[var(--ink)]">
                        {row.source}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--ink)]">
                        {row.volume}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                        {row.scale}
                      </td>
                      <td className="py-3 px-4 text-[var(--ink-muted)]">
                        {row.role}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Supervised & Preference Datasets */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                WhatsApp v3 &amp; v3.1 2× SFT Mix
              </h3>
              <span className="font-mono text-[10px] uppercase tracking-[0.12em] rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] px-2.5 py-0.5 text-[var(--olive-ink)]">
                4,142 SFT Rows
              </span>
            </div>
            <p className="text-xs sm:text-sm leading-relaxed text-[var(--ink-muted)]">
              Splitting threads on gaps exceeding 3 hours, stripping broken
              media triggers and placeholder strings, and capping ≤2-word
              fillers at <span className="font-mono text-[var(--ink)]">12.0%</span>{" "}
              produced <span className="font-mono text-[var(--ink)]">3,518</span>{" "}
              train (<span className="font-mono">47,250</span> reply tokens) and{" "}
              <span className="font-mono text-[var(--ink)]">507</span> dev (
              <span className="font-mono">7,252</span> tokens) in v3. The v3.1
              2× training mix paired{" "}
              <span className="font-mono text-[var(--ink)]">3,374</span> cleaned
              WhatsApp rows with{" "}
              <span className="font-mono text-[var(--ink)]">2 × 384</span>{" "}
              synthetic rows (<span className="font-mono">4,142</span> total,{" "}
              <span className="font-mono">22.1%</span> synthetic reply-token
              share).
            </p>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                Synthetic Persona &amp; Preference Pairs
              </h3>
              <span className="font-mono text-[10px] uppercase tracking-[0.12em] rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] px-2.5 py-0.5 text-[var(--ink-muted)]">
                1,445 Pref Pairs
              </span>
            </div>
            <p className="text-xs sm:text-sm leading-relaxed text-[var(--ink-muted)]">
              For{" "}
              <code className="font-mono text-xs text-[var(--ink)]">
                persona-synth-v2
              </code>
              , 46 personal facts seeded 500 scenarios; strict review retained{" "}
              <span className="font-mono text-[var(--ink)]">93.6%</span>,
              yielding <span className="font-mono text-[var(--ink)]">396</span>{" "}
              training examples,{" "}
              <span className="font-mono text-[var(--ink)]">37</span>{" "}
              development examples, and{" "}
              <span className="font-mono text-[var(--ink)]">35</span> untouched
              single-use sealed test examples. Preference tuning used{" "}
              <code className="font-mono text-xs">pref_v2</code>:{" "}
              <span className="font-mono text-[var(--ink)]">1,297</span> train
              and <span className="font-mono text-[var(--ink)]">148</span> dev
              pairs contrasting reference turns against on-policy failures and
              context mismatches.
            </p>
          </article>
        </div>

        {/* Measured Voice Signature Panel */}
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                Aggregate Conversational Profile · 3,307 Clean Replies
              </p>
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                Target Voice Signature &amp; Multi-Bubble Cadence
              </h3>
            </div>
            <span className="font-mono text-xs text-[var(--ink-muted)]">
              Median 6 words overall (8 words on 4+ word replies)
            </span>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {VOICE_STATS.map((item) => (
              <div
                key={item.label}
                className="rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/70 p-4 space-y-1"
              >
                <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)]">
                  {item.label}
                </div>
                <div className="font-serif text-2xl font-medium tabular-nums text-[var(--olive-ink)]">
                  {item.value}
                </div>
                <div className="text-[11px] text-[var(--ink-muted)]">
                  {item.detail}
                </div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-1">
            {BUBBLE_CADENCE.map((row) => (
              <div key={row.bubbles} className="space-y-1.5">
                <div className="flex items-center justify-between text-xs tabular-nums">
                  <span className="font-medium text-[var(--ink)]">
                    {row.bubbles}
                  </span>
                  <span className="font-mono text-[var(--ink-muted)]">
                    {row.share.toFixed(1)}%
                  </span>
                </div>
                <div className="h-2 rounded-full bg-[var(--bg-recessed)] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[var(--olive)]"
                    style={{ width: `${row.share}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* 03 · Optimization & Training Dynamics */}
      <section className="space-y-6 pt-8 border-t border-[var(--border)]">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            03 · Optimization &amp; Training Dynamics
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            Schedules, Precision &amp; Alignment Safeguards
          </h2>
          <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
            Each stage balanced optimization stability against limited private
            reply volume, moving from RunPod BF16 throughput down to guarded
            local MPS and MLX updates.
          </p>
        </div>

        {/* Optimization Matrix Table */}
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50 flex items-center gap-2">
            <SlidersIcon className="w-4 h-4 text-[var(--olive)]" />
            <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
              Five-Regime Optimization Matrix
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                  <th className="py-3 px-4 font-semibold">Regime</th>
                  <th className="py-3 px-4 font-semibold">Hardware</th>
                  <th className="py-3 px-4 font-semibold">LR &amp; Objective</th>
                  <th className="py-3 px-4 font-semibold">Update Budget</th>
                  <th className="py-3 px-4 font-semibold">Key Outcome / Guard</th>
                </tr>
              </thead>
              <tbody>
                {OPTIMIZATION_MATRIX.map((row) => (
                  <tr
                    key={row.stage}
                    className="border-b last:border-b-0 border-[var(--border)]"
                  >
                    <td className="py-3 px-4 font-semibold text-[var(--ink)] whitespace-nowrap">
                      {row.stage}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink-muted)] whitespace-nowrap">
                      {row.hardware}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                      {row.schedule}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink)]">
                      {row.budget}
                    </td>
                    <td className="py-3 px-4 text-[var(--ink-muted)]">
                      {row.notes}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* 4 Engineering Dynamics Cards */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {DYNAMICS_CARDS.map((card) => (
            <article
              key={card.title}
              className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                  {card.title}
                </h3>
                <span className="shrink-0 font-mono text-[10px] uppercase tracking-[0.12em] rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] px-2.5 py-0.5 text-[var(--olive-ink)]">
                  {card.badge}
                </span>
              </div>
              <p className="text-xs sm:text-sm leading-relaxed text-[var(--ink-muted)]">
                {card.body}
              </p>
            </article>
          ))}
        </div>
      </section>

      {/* 04 · Serving Topology & Training Story CTA */}
      <section className="space-y-6 pt-8 border-t border-[var(--border)]">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            04 · Serving Topology
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            Browser-to-GPU Request Path
          </h2>
          <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
            Interactive requests flow from the Next.js playground through a
            same-origin API route to Modal&apos;s BF16 FastAPI inference worker.
          </p>
        </div>

        <ol
          aria-label="Request path"
          className="grid overflow-hidden rounded-2xl border border-[var(--border)] bg-[var(--border)] gap-px md:grid-cols-3"
        >
          {[
            [
              "Browser Playground",
              "Formats multi-bubble WhatsApp turns with sampling settings (temperature, top-p, max tokens, seed).",
            ],
            [
              "Vercel · Next.js /api/proxy",
              "Forwards authenticated requests server-side to the active inference backend without exposing worker secrets.",
            ],
            [
              "Modal · FastAPI BF16",
              "Runs KV-cached autoregressive decoding via forward_cached (max_containers = 1, scaledown_window = 180s).",
            ],
          ].map(([name, description], idx) => (
            <li key={name} className="bg-[var(--bg-surface)] p-5 space-y-2">
              <div className="flex items-center justify-between font-serif text-xl font-medium text-[var(--ink)]">
                <span>{name}</span>
                {idx < 2 && (
                  <ArrowRightIcon className="w-4 h-4 rotate-90 md:rotate-0 text-[var(--olive)]" />
                )}
              </div>
              <p className="text-xs sm:text-sm leading-relaxed text-[var(--ink-muted)]">
                {description}
              </p>
            </li>
          ))}
        </ol>

        <aside className="rounded-2xl border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
              Next Chapter
            </p>
            <h3 className="font-serif text-2xl font-medium text-[var(--olive-ink)]">
              Follow the full training narrative &amp; Qwen2.5-1.5B head-to-head
            </h3>
            <p className="text-xs sm:text-sm text-[var(--olive-deep)]">
              Pretraining → Mid-training → Post-training → Blinded KenjiBench-20,
              Sealed Test, and Best-of-8 diagnostics.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <Link
              href="/training"
              className="shrink-0 inline-flex items-center gap-2 rounded-full border border-[var(--olive-border)] bg-[var(--bg-surface)] hover:bg-[var(--bg-canvas)] px-5 py-2.5 text-xs font-semibold text-[var(--olive-ink)] transition"
            >
              <span>Open Training Story</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
            <Link
              href="/benchmarks"
              className="shrink-0 inline-flex items-center gap-2 rounded-full bg-[var(--olive)] hover:bg-[var(--olive-deep)] px-5 py-2.5 text-xs font-semibold text-white transition shadow-2xs"
            >
              <span>Explore Benchmarks</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
          </div>
        </aside>
      </section>
    </main>
  );
}
