import Link from "next/link";
import type { Metadata } from "next";
import { ArrowRightIcon, SparklesIcon } from "@/components/Icons";

export const metadata: Metadata = {
  title: "Training & Benchmarks · Reply Transformer",
  description:
    "Four-chapter story of training the 176.2M Spanish reply transformer from scratch: pretraining, conversational mid-training, post-training, and Qwen2.5-1.5B benchmarks.",
};

const CHAPTERS = [
  {
    id: "pretraining",
    num: "Chapter 01",
    name: "Pretraining",
    title: "Teaching Spanish from zero",
    summary: "4.0B tokens on L40S built fluent prose — and exposed a 90% dialogue gap.",
  },
  {
    id: "midtraining",
    num: "Chapter 02",
    name: "Mid-Training",
    title: "Bridging the dialogue gap",
    summary: "+4.4B spoken & LatAm tokens on H100 cut ChatSubs BPB by 0.295.",
  },
  {
    id: "post-training",
    num: "Chapter 03",
    name: "Post-Training",
    title: "Shaping voice & stopping drift",
    summary: "Clean v3.1 data, Epoch-1 SFT stop, DPO+NLL, and matched Qwen LoRA.",
  },
  {
    id: "benchmarking",
    num: "Chapter 04",
    name: "Benchmarking",
    title: "Head-to-head & sealed test",
    summary: "176.2M scratch tied KenjiBench-20 and dominated Best-of-8 (68% vs 48%).",
  },
] as const;

const PRETRAIN_CURVE = [
  { step: "15,259", tokens: "1.00B", lr: "3.0e−4", web: "1.1239", oasst: "0.8491" },
  { step: "30,518", tokens: "2.00B", lr: "3.0e−4", web: "1.0824", oasst: "0.8078" },
  { step: "54,932", tokens: "3.60B", lr: "3.0e−4", web: "1.0577", oasst: "0.7813" },
  { step: "61,036", tokens: "4.00B", lr: "3.0e−5", web: "1.0143", oasst: "0.7024", final: true },
];

const MIDTRAIN_DELTAS = [
  { split: "ChatSubs ES Dev", before: "1.4330", after: "1.1378", delta: "−0.2952 BPB", note: "Major spoken-turn gain" },
  { split: "Web Spanish Dev", before: "1.0143", after: "1.0039", delta: "−0.0104 BPB", note: "Replay preserved fluency" },
  { split: "OASST1 ES Dev", before: "0.7024", after: "0.7099", delta: "+0.0075 BPB", note: "Held within noise" },
  { split: "WhatsApp v3 Dev", before: "2.1334", after: "2.1398", delta: "+0.0064 BPB", note: "Needs SFT for speaker voice" },
];

const SFT_COMPARISON = [
  { run: "Scratch 4.0B → v3.1 2× SFT", updates: "256 (1 ep)", wa: "1.6957", synth: "1.0490", highlight: false },
  { run: "Scratch 8.4B → Epoch 1 (selected)", updates: "256 (1 ep)", wa: "1.6038", synth: "0.9508", highlight: true },
  { run: "Scratch 8.4B → Epoch 2 (overfit check)", updates: "512 (2 ep)", wa: "1.6509", synth: "1.0559", highlight: false },
  { run: "Qwen2.5-1.5B → LoRA (scale = 2.0)", updates: "256 (1 ep)", wa: "1.6376", synth: "0.9473", highlight: false },
];

const BPB_COMPARISON = [
  { model: "Frozen base (4.0B · 176.2M)", wa: "2.1334", synth: "1.3862", sealed: "1.4080", bestWa: false, bestSealed: false },
  { model: "Mid-train base (8.4B · 176.2M)", wa: "2.1398", synth: "1.3703", sealed: "1.3806", bestWa: false, bestSealed: false },
  { model: "Mid-train SFT (8.4B · 176.2M)", wa: "1.6038", synth: "0.9508", sealed: "0.9828", bestWa: true, bestSealed: false },
  { model: "Final scratch DPO (8.4B · 176.2M)", wa: "1.6909", synth: "1.0653", sealed: "1.0748", bestWa: false, bestSealed: false },
  { model: "Qwen2.5-1.5B Base (0-shot · 1.54B)", wa: "1.9362", synth: "1.2120", sealed: "1.2089", bestWa: false, bestSealed: false },
  { model: "Qwen2.5-1.5B LoRA (256u · 1.54B)", wa: "1.6376", synth: "0.9473", sealed: "0.9223", bestWa: false, bestSealed: true },
];

const KB20_RANKINGS = [
  {
    name: "Final Scratch DPO (176.2M)",
    share: 35.83,
    sense: "0.917",
    voice: "1.333",
    persona: "0.750",
    mae: "0.0094",
    wa40Fail: "0.0%",
    accent: true,
  },
  {
    name: "Qwen2.5-1.5B LoRA (1.54B)",
    share: 35.83,
    sense: "0.950",
    voice: "1.367",
    persona: "1.250",
    mae: "0.0415",
    wa40Fail: "0.0%",
    accent: true,
  },
  {
    name: "Mid-Train SFT (176.2M)",
    share: 28.33,
    sense: "0.850",
    voice: "1.467",
    persona: "0.750",
    mae: "0.0363",
    wa40Fail: "2.5%",
    accent: false,
  },
  {
    name: "Qwen2.5-1.5B Base (0-shot)",
    share: 0.0,
    sense: "0.300",
    voice: "0.000",
    persona: "0.333",
    mae: "0.2717",
    wa40Fail: "75.0%",
    accent: false,
  },
];

const SEALED_RANKINGS = [
  {
    name: "Qwen2.5-1.5B LoRA (1.54B)",
    share: 45.71,
    sense: "1.086",
    voice: "1.429",
    persona: "1.000",
    mae: "0.0171",
    note: "51.43% pairwise vs. scratch",
    accent: false,
  },
  {
    name: "Final Scratch DPO (176.2M)",
    share: 34.29,
    sense: "0.886",
    voice: "1.314",
    persona: "1.053",
    mae: "0.0100",
    note: "48.57% pairwise · lowest MAE · highest persona",
    accent: true,
  },
  {
    name: "Mid-Train SFT (176.2M)",
    share: 20.0,
    sense: "0.571",
    voice: "1.229",
    persona: "0.842",
    mae: "0.0171",
    note: "0.0% sealed hard failures",
    accent: false,
  },
  {
    name: "Qwen2.5-1.5B Base (0-shot)",
    share: 0.0,
    sense: "0.171",
    voice: "0.029",
    persona: "0.579",
    mae: "0.2602",
    note: "80.0% sealed hard failures",
    accent: false,
  },
];

const BEST_OF_8_ROWS = [
  {
    label: "Final Scratch DPO (8.4B · 176.2M)",
    pass1: 27.5,
    pass8: 68.0,
    fraction: "17 / 25",
    sense: "1.070 → 1.84",
    failures: "71 drift · 26 hallucination",
    highlight: true,
  },
  {
    label: "Previous Scratch DPO (4.0B · 176.2M)",
    pass1: 19.5,
    pass8: 60.0,
    fraction: "15 / 25",
    sense: "0.915 → 1.72",
    failures: "87 drift · 23 hallucination",
    highlight: false,
  },
  {
    label: "Qwen2.5-1.5B LoRA (1.54B)",
    pass1: 16.0,
    pass8: 48.0,
    fraction: "12 / 25",
    sense: "0.950 → 1.64",
    failures: "88 drift · 34 hallucination",
    highlight: false,
  },
];

export default function TrainingPage() {
  return (
    <main className="mx-auto max-w-6xl px-4 sm:px-6 lg:px-8 py-8 sm:py-12 space-y-14">
      {/* Hero + Interactive Chapter Index */}
      <header className="space-y-8">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="space-y-3 max-w-3xl">
            <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
              Training Story &amp; Benchmarks · ModernDecoder
            </p>
            <h1 className="font-serif text-4xl sm:text-5xl font-medium tracking-tight text-[var(--ink)] leading-[1.08]">
              From Spanish Prose to a WhatsApp Reply
            </h1>
            <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
              Four billion tokens taught a random-weight decoder how Spanish
              sentences work — yet ask it to answer a casual WhatsApp message,
              and it kept rambling like a web article. Here is how conversational
              mid-training, data surgical cleanup, DPO+NLL, and a head-to-head
              against{" "}
              <code className="font-mono text-xs text-[var(--ink)]">
                Qwen2.5-1.5B
              </code>{" "}
              LoRA closed the gap.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <Link
              href="/architecture"
              className="inline-flex items-center gap-2 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-recessed)]/70 px-4 py-2 text-xs font-medium text-[var(--ink)] transition"
            >
              <span>Architecture Spec</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
            <Link
              href="/"
              className="inline-flex items-center gap-2 rounded-full bg-[var(--olive)] hover:bg-[var(--olive-deep)] px-4 py-2 text-xs font-medium text-white transition shadow-2xs"
            >
              <span>Try Live Playground</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>

        <nav
          aria-label="Jump to training chapter"
          className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5"
        >
          {CHAPTERS.map((ch) => (
            <Link
              key={ch.id}
              href={`#${ch.id}`}
              className="group rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--olive-border)] hover:bg-[var(--bg-olive-wash)]/55 p-4 transition space-y-1.5"
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                  {ch.num}
                </span>
                <ArrowRightIcon className="w-3.5 h-3.5 text-[var(--ink-subtle)] group-hover:text-[var(--olive)] transition" />
              </div>
              <div className="font-serif text-xl font-medium text-[var(--ink)]">
                {ch.name}
              </div>
              <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
                {ch.summary}
              </p>
            </Link>
          ))}
        </nav>
      </header>

      {/* Chapter 01 · Pretraining */}
      <section
        id="pretraining"
        className="scroll-mt-24 space-y-6 pt-8 border-t border-[var(--border)]"
      >
        <header className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            Chapter 01 · Pretraining
          </p>
          <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]">
            Teaching Spanish from zero
          </h2>
          <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
            Starting from Gaussian random weights on a single NVIDIA L40S,{" "}
            <strong className="font-semibold text-[var(--ink)]">
              61,036 optimizer updates
            </strong>{" "}
            consumed{" "}
            <strong className="font-semibold text-[var(--ink)]">
              4.0B public tokens
            </strong>{" "}
            under a Warmup–Stable–Decay learning rate schedule. By cooldown, web
            text bits-per-byte fell smoothly to{" "}
            <span className="font-mono font-medium text-[var(--ink)]">
              1.0143
            </span>
            .
          </p>
        </header>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
          {[
            ["4.0B Tokens", "61,036 updates × 65,536 tok"],
            ["17.52 Hours", "~$19.67 on 1× L40S"],
            ["66,819.4 tok/s", "$4.573/B preflight rate"],
            ["1.0143 / 0.7024", "Web & OASST BPB @ 1024"],
          ].map(([val, sub]) => (
            <div
              key={val}
              className="rounded-xl border border-[var(--border)] bg-[var(--bg-surface)] p-4 space-y-1"
            >
              <div className="font-serif text-xl sm:text-2xl font-medium tabular-nums text-[var(--ink)]">
                {val}
              </div>
              <div className="text-xs text-[var(--ink-muted)]">{sub}</div>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-start">
          <div className="lg:col-span-2 rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50">
              <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                Pretraining Milestone Learning Curve (ctx = 1,024 · Lower BPB
                is Better)
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums border-collapse">
                <thead>
                  <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                    <th className="py-3 px-4 font-semibold">Step</th>
                    <th className="py-3 px-4 font-semibold">Tokens Seen</th>
                    <th className="py-3 px-4 font-semibold">LR</th>
                    <th className="py-3 px-4 font-semibold">Web BPB ↓</th>
                    <th className="py-3 px-4 font-semibold">OASST BPB ↓</th>
                  </tr>
                </thead>
                <tbody>
                  {PRETRAIN_CURVE.map((row) => (
                    <tr
                      key={row.step}
                      className={`border-b last:border-b-0 border-[var(--border)] ${
                        row.final ? "bg-[var(--bg-olive-wash)]/45 font-semibold" : ""
                      }`}
                    >
                      <td className="py-3 px-4 font-mono text-[var(--ink)]">
                        {row.step}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--ink)]">
                        {row.tokens}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--ink-muted)]">
                        {row.lr}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                        {row.web}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                        {row.oasst}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <aside className="rounded-2xl border border-[var(--amber-border)] bg-[var(--amber-bg)] p-5 space-y-2.5 text-[var(--amber-ink)]">
            <p className="font-mono text-[10px] uppercase tracking-[0.14em] font-semibold">
              Turning Point · The Dialogue Gap
            </p>
            <h3 className="font-serif text-xl font-medium">
              99.6% formal prose ≠ texting
            </h3>
            <p className="text-xs sm:text-sm leading-relaxed">
              Because FineWeb2-HQ and Wikipedia made up 99.6% of the stream,
              frozen 4.0B base scored{" "}
              <span className="font-mono font-semibold">1.4330 BPB</span> on
              ChatSubs,{" "}
              <span className="font-mono font-semibold">2.1334 BPB</span> on
              WhatsApp v3, and triggered{" "}
              <span className="font-mono font-semibold">90.0%</span> hard
              failures on WA-40 — predicting paragraphs instead of ending short
              conversational turns.
            </p>
          </aside>
        </div>
      </section>

      {/* Chapter 02 · Mid-Training */}
      <section
        id="midtraining"
        className="scroll-mt-24 space-y-6 pt-8 border-t border-[var(--border)]"
      >
        <header className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            Chapter 02 · Mid-Training
          </p>
          <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]">
            Bridging the dialogue gap
          </h2>
          <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
            Early post-training on the 4.0B base plateaued at{" "}
            <span className="font-mono text-[var(--ink)]">19.5% pass@1</span>{" "}
            and{" "}
            <span className="font-mono text-[var(--ink)]">60.0% pass@8</span>{" "}
            (87/200 semantic-drift failures and 40% prompts unreachable across 8
            samples). Resuming the base weights on{" "}
            <strong className="font-semibold text-[var(--ink)]">
              1× NVIDIA H100
            </strong>{" "}
            for{" "}
            <strong className="font-semibold text-[var(--ink)]">
              +4.4B conversational tokens
            </strong>{" "}
            (67,139 updates across ChatSubs ES, MADLAD es-419, WildChat LatAm,
            and replay) built a conversational foundation before any personal
            fine-tuning began.
          </p>
        </header>

        <figure className="rounded-2xl border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] p-5 sm:p-6 space-y-3">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <figcaption className="font-serif text-2xl font-medium text-[var(--olive-ink)]">
              8.4B public tokens before supervised fine-tuning
            </figcaption>
            <span className="font-mono text-xs text-[var(--olive-deep)]">
              ~47.7 tokens / parameter total public exposure
            </span>
          </div>
          <div
            aria-hidden="true"
            className="flex h-3.5 overflow-hidden rounded-full bg-[var(--bg-surface)] p-0.5 border border-[var(--olive-border)]"
          >
            <span
              className="rounded-l-full bg-[var(--olive)]"
              style={{ flex: 4 }}
            />
            <span
              className="rounded-r-full bg-[var(--olive-moss)]/55"
              style={{ flex: 4.4 }}
            />
          </div>
          <div className="flex flex-wrap justify-between gap-4 font-mono text-xs text-[var(--olive-ink)]">
            <span>Stage 1 · 4.0B Formal Spanish Web (L40S)</span>
            <span>Stage 2 · +4.4B Conversational &amp; LatAm (H100)</span>
          </div>
        </figure>

        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50">
            <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
              Held-Out BPB Before vs. After +4.4B Conversational Mid-Training
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                  <th className="py-3 px-4 font-semibold">Held-Out Split</th>
                  <th className="py-3 px-4 font-semibold">4.0B Base</th>
                  <th className="py-3 px-4 font-semibold">8.4B Base</th>
                  <th className="py-3 px-4 font-semibold">Delta</th>
                  <th className="py-3 px-4 font-semibold">Takeaway</th>
                </tr>
              </thead>
              <tbody>
                {MIDTRAIN_DELTAS.map((row, idx) => (
                  <tr
                    key={row.split}
                    className={`border-b last:border-b-0 border-[var(--border)] ${
                      idx === 0 ? "bg-[var(--bg-olive-wash)]/45" : ""
                    }`}
                  >
                    <td className="py-3 px-4 font-medium text-[var(--ink)]">
                      {row.split}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink-muted)]">
                      {row.before}
                    </td>
                    <td className="py-3 px-4 font-mono font-semibold text-[var(--ink)]">
                      {row.after}
                    </td>
                    <td className="py-3 px-4 font-mono font-semibold text-[var(--olive-ink)]">
                      {row.delta}
                    </td>
                    <td className="py-3 px-4 text-[var(--ink-muted)]">
                      {row.note}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Chapter 03 · Post-Training */}
      <section
        id="post-training"
        className="scroll-mt-24 space-y-6 pt-8 border-t border-[var(--border)]"
      >
        <header className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            Chapter 03 · Post-Training
          </p>
          <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]">
            Shaping voice and stopping drift
          </h2>
          <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
            Post-training transformed the generic dialogue base into a Mexican
            Spanish multi-bubble speaker — first by fixing dataset noise, then
            by locking an empirical one-epoch SFT budget, and finally by
            aligning replies via{" "}
            <code className="font-mono text-xs text-[var(--ink)]">DPO+NLL</code>.
          </p>
        </header>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2">
            <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
              Beat 1 · Dataset Cleanup
            </div>
            <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
              Removing conversation noise
            </h3>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              Auditing v2 caught{" "}
              <span className="font-mono text-[var(--ink)]">16.6%</span> rows
              with placeholder tokens (639/3,844),{" "}
              <span className="font-mono text-[var(--ink)]">841</span> broken
              media triggers, and 48h session bleed. Cleaning those and adding
              synthetic{" "}
              <code className="font-mono">persona-synth-v2</code> dialogues
              helped the weights carry conversational style and persona
              directly.
            </p>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2">
            <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
              Beat 2 · Epoch-1 Stop
            </div>
            <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
              Mid-training + 256 SFT steps
            </h3>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              On the 8.4B base, one matched epoch (256 updates) dropped WhatsApp
              v3 BPB to{" "}
              <span className="font-mono font-semibold text-[var(--ink)]">
                1.6038
              </span>{" "}
              (vs. 1.6957 on the old 4.0B base). Pushing to epoch 2 (512 steps)
              rebounded to{" "}
              <span className="font-mono text-[var(--ink)]">1.6509</span> WA /{" "}
              <span className="font-mono text-[var(--ink)]">1.0559</span> Synth.
            </p>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2">
            <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
              Beat 3 · DPO+NLL &amp; Qwen LoRA
            </div>
            <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
              Alignment &amp; pretrained baseline
            </h3>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              Across 1,445 preference pairs,{" "}
              <code className="font-mono">DPO+NLL</code> step 64 hit{" "}
              <span className="font-mono font-semibold text-[var(--ink)]">
                83.11%
              </span>{" "}
              dev accuracy and{" "}
              <span className="font-mono font-semibold text-[var(--ink)]">
                0.0%
              </span>{" "}
              WA-40 failures (WA BPB 1.6909). As the final comparison,{" "}
              <code className="font-mono">Qwen2.5-1.5B</code> LoRA (10.55M
              trainable / 1.54B total) ran the same 256 SFT updates on MLX.
            </p>
          </article>
        </div>

        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50">
            <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
              Matched v3.1 2× Supervised Checkpoints (Lower BPB is Better)
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                  <th className="py-3 px-4 font-semibold">Run</th>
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
                      row.highlight ? "bg-[var(--bg-olive-wash)]/45 font-semibold" : ""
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
      </section>

      {/* Chapter 04 · Benchmarking */}
      <section
        id="benchmarking"
        className="scroll-mt-24 space-y-8 pt-8 border-t border-[var(--border)]"
      >
        <header className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            Chapter 04 · Benchmarking
          </p>
          <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]">
            The head-to-head and the sealed test
          </h2>
          <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
            An <strong className="font-semibold text-[var(--ink)]">8.8×</strong>{" "}
            size gap separated the 176.2M scratch decoder from 1.54B Qwen2.5.
            Because Byte-BPE and Qwen have different vocabularies,{" "}
            <strong className="font-semibold text-[var(--ink)]">
              bits-per-byte
            </strong>{" "}
            normalizes likelihood over exact UTF-8 bytes, while anonymized
            4-way judging scores generated replies directly.
          </p>
        </header>

        {/* Reference BPB Table */}
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50">
            <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
              Tokenizer-Agnostic Held-Out Likelihood (Bits per Byte ↓)
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                  <th className="py-3 px-4 font-semibold">Checkpoint</th>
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
                    <td
                      className={`py-3 px-4 font-mono ${
                        row.bestWa
                          ? "font-semibold text-[var(--olive-ink)]"
                          : "text-[var(--ink)]"
                      }`}
                    >
                      {row.wa}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink)]">
                      {row.synth}
                    </td>
                    <td
                      className={`py-3 px-4 font-mono ${
                        row.bestSealed
                          ? "font-semibold text-[var(--olive-ink)]"
                          : "text-[var(--ink)]"
                      }`}
                    >
                      {row.sealed}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Side-by-Side Blinded Judge Cards */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
            <div className="space-y-1">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                KenjiBench-20 · 60 Items (20 Tasks × 3 Seeds)
              </p>
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                A 35.83% tie on anonymized 4-way judging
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
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[var(--ink)]">
                      {row.name}
                    </span>
                    <span className="font-mono text-xs font-semibold tabular-nums text-[var(--olive-ink)]">
                      {row.share.toFixed(2)}% win
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-[var(--bg-surface)] border border-[var(--border)] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-[var(--olive)]"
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
                </div>
              ))}
            </div>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
            <div className="space-y-1">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                Single-Use Sealed Test · 35 Untouched Items
              </p>
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                Near-even 1v1 (51.4% vs 48.6%) &amp; Scratch style lead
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
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[var(--ink)]">
                      {row.name}
                    </span>
                    <span className="font-mono text-xs font-semibold tabular-nums text-[var(--olive-ink)]">
                      {row.share.toFixed(2)}% win
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-[var(--bg-surface)] border border-[var(--border)] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-[var(--olive)]"
                      style={{ width: `${row.share}%` }}
                    />
                  </div>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-[var(--ink-muted)]">
                    <span>Sense {row.sense}</span>
                    <span>Voice {row.voice}</span>
                    <span>Persona {row.persona}</span>
                    <span>MAE {row.mae}</span>
                  </div>
                  <div className="text-[11px] text-[var(--ink-muted)]">
                    {row.note}
                  </div>
                </div>
              ))}
            </div>
          </article>
        </div>

        {/* Visual Best-of-8 Panel */}
        <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                Best-of-8 Sampling Diagnostic · 25 Prompts × 8 Draws (200
                Replies Each)
              </p>
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                Improved pass@8 from 60.0% to 68.0% and led Qwen LoRA by +20.0 pp
              </h3>
            </div>
            <span className="font-mono text-xs text-[var(--ink-muted)]">
              27.5% pass@1 · 68.0% pass@8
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
                  <span className="text-xs sm:text-sm font-semibold text-[var(--ink)]">
                    {row.label}
                  </span>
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

        {/* Closing Takeaway Banner */}
        <aside className="rounded-2xl border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] p-6 space-y-4 text-[var(--olive-ink)]">
          <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
            <SparklesIcon className="w-4 h-4" />
            <span>What to Expect in Live Chat</span>
          </div>
          <h3 className="font-serif text-2xl sm:text-3xl font-medium">
            Why one-shot bio questions still feel tight — and where the model
            shines
          </h3>
          <p className="text-xs sm:text-sm leading-relaxed text-[var(--olive-deep)] max-w-4xl">
            At 176.2M parameters, Best-of-8 shows the knowledge is inside the
            weights (<span className="font-mono font-semibold">68.0%</span>{" "}
            prompts pass across 8 samples, peak{" "}
            <span className="font-mono font-semibold">1.84</span> sense@8), yet
            a single greedy/sampled draw passes{" "}
            <span className="font-mono font-semibold">27.5%</span> of open
            prompts — which is why freeform biography probes can feel close to
            the earlier DPO checkpoint. Casual Mexican WhatsApp turns (check-ins,
            confirming plans, schedule changes, quick status replies) land in the
            exact regime practiced across mid-training and post-training.
          </p>
          <div className="flex flex-wrap gap-3 pt-1">
            <Link
              href="/"
              className="inline-flex items-center gap-2 rounded-full bg-[var(--olive)] hover:bg-[var(--olive-deep)] px-5 py-2 text-xs font-semibold text-white transition"
            >
              <span>Try Updated Playground Presets</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
            <Link
              href="/architecture"
              className="inline-flex items-center gap-2 rounded-full border border-[var(--olive-border)] bg-[var(--bg-surface)] hover:bg-[var(--bg-canvas)] px-5 py-2 text-xs font-semibold text-[var(--olive-ink)] transition"
            >
              <span>Inspect Model Architecture</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
          </div>
        </aside>
      </section>
    </main>
  );
}
