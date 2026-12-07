import Link from "next/link";
import type { Metadata } from "next";
import BenchmarkEpisodes from "@/components/BenchmarkEpisodes";
import BenchmarkExplorer from "@/components/BenchmarkExplorer";
import { ArrowRightIcon, SparklesIcon } from "@/components/Icons";
import { EVAL_PROTOCOLS, MODEL_COMPARATORS } from "@/lib/benchmarks";

export const metadata: Metadata = {
  title: "Benchmarks · Reply Transformer",
  description:
    "How and against what we evaluated the 176.2M-parameter Spanish reply transformer: tokenizer-agnostic BPB, WA-40 hard failures, KenjiBench-20 blind judging, Sealed-35, and Best-of-8.",
};

const KPI_CARDS = [
  {
    eyebrow: "WA-40 Reliability Gate",
    value: "0 / 40 (0.0%)",
    detail: "Hard failures on Final Scratch DPO vs. 1/40 (2.5%) on SFT & 75.0% on Qwen Base",
    accent: true,
  },
  {
    eyebrow: "KenjiBench-20 Blind 4-Way",
    value: "35.83% = 35.83%",
    detail: "Tied 1st place vs. 8.8× larger Qwen2.5-1.5B LoRA across 60 blind comparisons",
    accent: true,
  },
  {
    eyebrow: "WhatsApp v3 Dev Fit",
    value: "1.6038 BPB",
    detail: "Mid-Train SFT beat Qwen2.5-1.5B LoRA (1.6376) per UTF-8 byte; Final DPO is 1.6909",
    accent: false,
  },
  {
    eyebrow: "Best-of-8 Sampling",
    value: "68.0% vs. 48.0%",
    detail: "17 / 25 solved prompts vs. 12 / 25 for Qwen LoRA (+20.0 pp; 27.5% pass@1)",
    accent: false,
  },
];

export default function BenchmarksPage() {
  return (
    <main className="mx-auto max-w-6xl px-4 sm:px-6 lg:px-8 py-8 sm:py-12 space-y-14">
      {/* 1 · Hero Header + KPI Summary */}
      <header className="space-y-8">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="space-y-3 max-w-3xl">
            <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
              Evaluation Suite &amp; External Reference · ModernDecoder
            </p>
            <h1 className="font-serif text-4xl sm:text-5xl font-medium tracking-tight text-[var(--ink)] leading-[1.08]">
              Benchmarks: How &amp; Against What We Evaluated
            </h1>
            <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
              Evaluating a{" "}
              <strong className="font-semibold text-[var(--ink)]">
                176,198,400-parameter
              </strong>{" "}
              from-scratch Transformer requires separating language-modeling
              fit, reliability, and style from tokenizer differences. Every
              checkpoint is measured via UTF-8{" "}
              <strong className="font-semibold text-[var(--ink)]">
                bits-per-byte (BPB)
              </strong>
              , anonymized 4-way judging, and 8-sample latent pass rates —
              benchmarked internally across stages and externally against{" "}
              <code className="font-mono text-xs text-[var(--ink)]">
                Qwen2.5-1.5B
              </code>{" "}
              LoRA (non-deployed reference).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <Link
              href="#episodes"
              className="inline-flex items-center gap-2 rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] hover:bg-[var(--bg-olive-wash)]/70 px-4 py-2 text-xs font-semibold text-[var(--olive-ink)] transition"
            >
              <span>Sample Episodes</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
            <Link
              href="/training"
              className="inline-flex items-center gap-2 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:bg-[var(--bg-recessed)]/70 px-4 py-2 text-xs font-medium text-[var(--ink)] transition"
            >
              <span>Training Story</span>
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

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
          {KPI_CARDS.map((card) => (
            <div
              key={card.eyebrow}
              className={`rounded-2xl border p-4 space-y-1.5 ${
                card.accent
                  ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)]/55"
                  : "border-[var(--border)] bg-[var(--bg-surface)]"
              }`}
            >
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                {card.eyebrow}
              </p>
              <div className="font-serif text-2xl font-medium tabular-nums text-[var(--ink)]">
                {card.value}
              </div>
              <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
                {card.detail}
              </p>
            </div>
          ))}
        </div>
      </header>

      {/* 2 · How We Evaluated */}
      <section className="scroll-mt-24 space-y-6 pt-8 border-t border-[var(--border)]">
        <header className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            Methodology · Five Complementary Suites
          </p>
          <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]">
            How We Evaluated Every Checkpoint
          </h2>
          <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
            No single score captures both probabilistic fluency and casual
            multi-bubble texting. Combining likelihood, failure gating, blind
            pairwise ranking, and multi-draw diagnostics exposes exact tradeoffs
            between SFT, DPO, and the 1.54B reference.
          </p>
        </header>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {EVAL_PROTOCOLS.map((protocol) => (
            <article
              key={protocol.id}
              className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2.5 flex flex-col justify-between"
            >
              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
                    {protocol.direction}
                  </span>
                  <span className="rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] px-2 py-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                    {protocol.sample}
                  </span>
                </div>
                <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                  {protocol.name}
                </h3>
                <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
                  {protocol.purpose}
                </p>
              </div>
              <p className="pt-2 border-t border-[var(--border)] font-mono text-[11px] text-[var(--olive-ink)]">
                {protocol.headline}
              </p>
            </article>
          ))}
        </div>
      </section>

      {/* 3 · Interactive Benchmark Explorer */}
      <div className="pt-8 border-t border-[var(--border)]">
        <BenchmarkExplorer />
      </div>

      {/* 4 · Sample Fictional Benchmark Episodes & Full 20 Questions */}
      <div id="episodes" className="scroll-mt-24 pt-8 border-t border-[var(--border)]">
        <BenchmarkEpisodes />
      </div>

      {/* 4 · Against What We Evaluated + Honest Limitations */}
      <section className="scroll-mt-24 space-y-6 pt-8 border-t border-[var(--border)]">
        <header className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            Comparator Matrix &amp; Serving Scope
          </p>
          <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]">
            Against What We Evaluated
          </h2>
          <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
            Four from-scratch checkpoints chart progress across pretraining,
            conversational mid-training, SFT, and DPO+NLL — all selectable in
            the playground. Two{" "}
            <code className="font-mono text-xs text-[var(--ink)]">
              Qwen2.5-1.5B
            </code>{" "}
            variants serve strictly as an external pretraining reference and are{" "}
            <strong className="font-semibold text-[var(--ink)]">
              never deployed
            </strong>
            .
          </p>
        </header>

        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                  <th className="py-3 px-4 font-semibold">Model</th>
                  <th className="py-3 px-4 font-semibold">Parameters</th>
                  <th className="py-3 px-4 font-semibold">Role</th>
                  <th className="py-3 px-4 font-semibold">Training Recipe</th>
                  <th className="py-3 px-4 font-semibold">Key Outcome</th>
                </tr>
              </thead>
              <tbody>
                {MODEL_COMPARATORS.map((row) => (
                  <tr
                    key={row.name}
                    className={`border-b last:border-b-0 border-[var(--border)] ${
                      row.isDefault
                        ? "bg-[var(--bg-olive-wash)]/45"
                        : row.isExternal
                          ? "bg-[var(--amber-bg)]/35"
                          : ""
                    }`}
                  >
                    <td className="py-3 px-4 font-semibold text-[var(--ink)] whitespace-nowrap">
                      {row.name}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink-muted)] whitespace-nowrap">
                      {row.params}
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap">
                      <span
                        className={`inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                          row.isExternal
                            ? "border-[var(--amber-border)] bg-[var(--amber-bg)] text-[var(--amber-ink)]"
                            : "border-[var(--olive-border)] bg-[var(--bg-olive-wash)] text-[var(--olive-ink)]"
                        }`}
                      >
                        {row.role}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-[var(--ink-muted)]">
                      {row.recipe}
                    </td>
                    <td className="py-3 px-4 text-[var(--ink)]">
                      {row.summary}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Honest Limitations & Domain Mismatch */}
        <aside className="rounded-2xl border border-[var(--amber-border)] bg-[var(--amber-bg)] p-6 space-y-4 text-[var(--amber-ink)]">
          <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.14em] font-semibold">
            <SparklesIcon className="w-4 h-4" />
            <span>Honest Limitations &amp; Domain Gap</span>
          </div>
          <h3 className="font-serif text-2xl font-medium">
            What benchmarks expose — and where open chat still falls short
          </h3>
          <p className="text-xs sm:text-sm leading-relaxed max-w-4xl">
            At <span className="font-mono font-semibold">176.2M</span>{" "}
            parameters, the project did not reach 100% reliable open-ended chat:
            single-sample acceptance is{" "}
            <span className="font-mono font-semibold">27.5%</span> (vs.{" "}
            <span className="font-mono font-semibold">68.0%</span> Best-of-8),
            the sealed set consists of{" "}
            <span className="font-mono font-semibold">35</span> synthetic cases,
            and WhatsApp logs introduce irregular spelling and programmatic
            episode-boundary noise. Crucially, pretraining on{" "}
            <span className="font-mono font-semibold">8.4B</span> public tokens
            reflects web prose and scripted subtitles rather than real
            texting vocabulary — visible in compression dropping from{" "}
            <span className="font-mono font-semibold">3.820</span> bytes/token
            on web to <span className="font-mono font-semibold">2.409</span> on
            WhatsApp, with SFT contributing{" "}
            <span className="font-mono font-semibold">53,962</span> reply
            tokens.
          </p>
          <div className="flex flex-wrap gap-3 pt-1">
            <Link
              href="/"
              className="inline-flex items-center gap-2 rounded-full bg-[var(--olive)] hover:bg-[var(--olive-deep)] px-5 py-2 text-xs font-semibold text-white transition"
            >
              <span>Test Live Presets in Playground</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
            <Link
              href="/architecture"
              className="inline-flex items-center gap-2 rounded-full border border-[var(--amber-border)] bg-[var(--bg-surface)] hover:bg-white px-5 py-2 text-xs font-semibold text-[var(--ink)] transition"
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
