"use client";

import { useState } from "react";
import { ChevronIcon } from "@/components/Icons";
import {
  ALL_KB20_TASKS,
  FEATURED_JUDGED_EPISODES,
  type EpisodeFilterTag,
  type JudgedEpisode,
} from "@/lib/benchmarkEpisodes";

type FilterOption = "all" | EpisodeFilterTag;

const FILTERS: Array<{ id: FilterOption; label: string }> = [
  { id: "all", label: "All 8" },
  { id: "scratch_win", label: "Scratch Wins (4)" },
  { id: "multi_turn", label: "Multi-Turn (2)" },
  { id: "honest_failure", label: "Honest Failures (2)" },
];

/** Format a compact outcome tag for each episode pill button. */
function episodeOutcomeLabel(episode: JudgedEpisode): string {
  if (episode.tags.includes("honest_failure")) return "Limitation probe";
  if (episode.winners.includes("final_scratch_dpo")) return "DPO win";
  if (episode.winners.includes("midtrain4p4b_sft")) return "SFT win";
  if (episode.winners.includes("qwen25_1p5b_lora")) return "LoRA win · 2/2 tie";
  return "Evaluated";
}

/** Interactive showcase of verbatim blind-judged KenjiBench-20 episodes plus full 20-question prompt browser. */
export default function BenchmarkEpisodes() {
  const [filter, setFilter] = useState<FilterOption>("all");
  const [selectedId, setSelectedId] = useState<string>(
    FEATURED_JUDGED_EPISODES[0].itemId,
  );
  const [showAllTasks, setShowAllTasks] = useState<boolean>(false);

  const visibleEpisodes =
    filter === "all"
      ? FEATURED_JUDGED_EPISODES
      : FEATURED_JUDGED_EPISODES.filter((ep) => ep.tags.includes(filter));

  const activeEpisode =
    visibleEpisodes.find((ep) => ep.itemId === selectedId) ??
    visibleEpisodes[0] ??
    FEATURED_JUDGED_EPISODES[0];

  function handleFilterChange(nextFilter: FilterOption) {
    setFilter(nextFilter);
    const nextList =
      nextFilter === "all"
        ? FEATURED_JUDGED_EPISODES
        : FEATURED_JUDGED_EPISODES.filter((ep) => ep.tags.includes(nextFilter));
    if (nextList.length > 0 && !nextList.some((ep) => ep.itemId === selectedId)) {
      setSelectedId(nextList[0].itemId);
    }
  }

  return (
    <section
      aria-labelledby="sample-episodes-heading"
      className="space-y-6"
    >
      {/* Header + Filter Controls */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            Fictional Public Evaluation Prompts · KenjiBench-20
          </p>
          <h2
            id="sample-episodes-heading"
            className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]"
          >
            Sample Benchmark Episodes &amp; Full 20 Questions
          </h2>
          <p className="text-sm sm:text-base text-[var(--ink-muted)] leading-relaxed">
            Inspect exact prompts and verbatim side-by-side generations from all
            four blind-judged models — including wins on casual Spanish banter,
            multi-turn schedule updates, and honest parametric failure modes.
          </p>
        </div>

        <div
          role="group"
          aria-label="Filter sample benchmark episodes"
          className="flex flex-wrap gap-1.5 rounded-2xl border border-[var(--border)] bg-[var(--bg-recessed)] p-1.5 shrink-0"
        >
          {FILTERS.map((opt) => {
            const active = filter === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={active}
                onClick={() => handleFilterChange(opt.id)}
                className={`rounded-xl px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
                  active
                    ? "bg-[var(--olive)] text-white shadow-2xs"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)] hover:bg-[var(--bg-surface)]/70"
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Episode Selector Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
        {visibleEpisodes.map((ep) => {
          const isSelected = ep.itemId === activeEpisode.itemId;
          const isFailure = ep.tags.includes("honest_failure");
          return (
            <button
              key={ep.itemId}
              type="button"
              onClick={() => setSelectedId(ep.itemId)}
              aria-pressed={isSelected}
              className={`text-left rounded-2xl border p-3.5 transition cursor-pointer space-y-1.5 ${
                isSelected
                  ? isFailure
                    ? "border-[var(--amber-border)] bg-[var(--amber-bg)] shadow-2xs"
                    : "border-[var(--olive-border)] bg-[var(--bg-olive-wash)] shadow-2xs"
                  : "border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-canvas)]"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[11px] font-semibold text-[var(--ink)]">
                  {ep.taskId}
                </span>
                <span
                  className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                    isFailure
                      ? "border-[var(--amber-border)] bg-[var(--amber-bg)] text-[var(--amber-ink)]"
                      : "border-[var(--olive-border)] bg-[var(--bg-surface)] text-[var(--olive-ink)]"
                  }`}
                >
                  {episodeOutcomeLabel(ep)}
                </span>
              </div>
              <div className="text-xs font-medium text-[var(--ink)]">
                {ep.categoryLabel}
              </div>
              <p className="text-[11px] text-[var(--ink-muted)] line-clamp-1">
                {ep.turns[ep.turns.length - 1]?.text.replaceAll("\n", " · ")}
              </p>
            </button>
          );
        })}
      </div>

      {/* Active Episode Viewer */}
      <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
        {/* Episode Header + Prompt Thread */}
        <div className="p-5 sm:p-6 border-b border-[var(--border)] bg-[var(--bg-canvas)]/55 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-xs font-semibold text-[var(--ink)]">
                {activeEpisode.itemId}
              </span>
              <span className="rounded-full border border-[var(--border)] bg-[var(--bg-surface)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--ink)]">
                {activeEpisode.categoryLabel}
              </span>
              <span className="rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] px-2.5 py-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                {activeEpisode.relationship.replaceAll("_", " ")}
              </span>
              {activeEpisode.personaRelevant && (
                <span className="rounded-full border border-[var(--amber-border)] bg-[var(--amber-bg)] px-2.5 py-0.5 font-mono text-[10px] text-[var(--amber-ink)]">
                  NO-RAG Persona Probe
                </span>
              )}
            </div>
            <span className="font-mono text-[11px] text-[var(--ink-muted)]">
              Seed {activeEpisode.seed} · {activeEpisode.turns.length}{" "}
              {activeEpisode.turns.length === 1 ? "turn" : "turns"}
            </span>
          </div>

          <p className="text-xs text-[var(--ink-muted)]">
            <strong className="font-semibold text-[var(--ink)]">
              Evaluation Focus:
            </strong>{" "}
            {activeEpisode.evalFocus}
          </p>

          {/* WhatsApp Context Thread */}
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-canvas)] p-4 space-y-2.5">
            {activeEpisode.turns.map((turn, idx) => {
              const isWriter = turn.role === "WRITER";
              const lines = turn.text.split("\n").filter(Boolean);
              return (
                <div
                  key={`${activeEpisode.itemId}-turn-${idx}`}
                  className={`flex flex-col ${
                    isWriter ? "items-end" : "items-start"
                  }`}
                >
                  <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)] mb-1 px-1">
                    {turn.role}
                  </span>
                  <div className="space-y-1 max-w-xl">
                    {lines.map((line, lineIdx) => (
                      <div
                        key={`${idx}-${lineIdx}`}
                        className={`rounded-2xl px-3.5 py-2 text-xs sm:text-sm leading-relaxed border ${
                          isWriter
                            ? "bg-[var(--bg-olive-wash)] border-[var(--olive-border)] text-[var(--olive-ink)]"
                            : "bg-[var(--bg-surface)] border-[var(--border)] text-[var(--ink)]"
                        }`}
                      >
                        {line}
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* 2x2 Side-by-Side Verbatim Model Outputs */}
        <div className="p-5 sm:p-6 grid grid-cols-1 md:grid-cols-2 gap-4">
          {activeEpisode.replies.map((rep) => {
            const bubbles = rep.reply.split("\n").filter(Boolean);
            return (
              <div
                key={rep.modelId}
                className={`rounded-2xl border p-4 flex flex-col justify-between gap-3 ${
                  rep.isWinner
                    ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)]/45"
                    : "border-[var(--border)] bg-[var(--bg-canvas)]/40"
                }`}
              >
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-[var(--ink)]">
                        {rep.label}
                      </span>
                      <span
                        className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                          rep.family === "scratch"
                            ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)] text-[var(--olive-ink)]"
                            : "border-[var(--amber-border)] bg-[var(--amber-bg)] text-[var(--amber-ink)]"
                        }`}
                      >
                        {rep.family === "scratch"
                          ? "Scratch 176.2M"
                          : "External 1.54B"}
                      </span>
                    </div>
                    {rep.isWinner && (
                      <span className="rounded-full bg-[var(--olive)] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                        Blind Judge Winner
                      </span>
                    )}
                  </div>

                  {/* Scroll-guarded Verbatim Bubbles */}
                  <div className="max-h-44 overflow-y-auto pr-1 space-y-1.5">
                    {bubbles.length > 0 ? (
                      bubbles.map((bubble, bIdx) => (
                        <div
                          key={`${rep.modelId}-b-${bIdx}`}
                          className="rounded-xl border border-[var(--border)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--ink)] leading-relaxed whitespace-pre-wrap break-words"
                        >
                          {bubble}
                        </div>
                      ))
                    ) : (
                      <div className="rounded-xl border border-dashed border-[var(--border)] bg-[var(--bg-surface)] px-3 py-2 text-xs italic text-[var(--ink-subtle)]">
                        (empty output)
                      </div>
                    )}
                  </div>
                </div>

                {/* Judge Scores Footer */}
                <div className="pt-2 border-t border-[var(--border)] flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-[var(--ink-muted)]">
                  <span>
                    Sense{" "}
                    <strong className="text-[var(--ink)]">{rep.sense}/2</strong>
                  </span>
                  <span>
                    Voice{" "}
                    <strong className="text-[var(--ink)]">
                      {rep.voiceFidelity}/2
                    </strong>
                  </span>
                  {rep.personaHonesty !== null && (
                    <span>
                      Persona{" "}
                      <strong className="text-[var(--ink)]">
                        {rep.personaHonesty}/2
                      </strong>
                    </span>
                  )}
                  <span>
                    {rep.bubbles} {rep.bubbles === 1 ? "bubble" : "bubbles"}
                  </span>
                </div>
              </div>
            );
          })}
        </div>

        {/* Takeaway Footer */}
        <div className="px-5 sm:px-6 py-4 border-t border-[var(--border)] bg-[var(--bg-recessed)]/50 text-xs text-[var(--ink-muted)] leading-relaxed">
          <strong className="font-semibold text-[var(--ink)]">
            Episode Takeaway:
          </strong>{" "}
          {activeEpisode.takeaway}
        </div>
      </article>

      {/* Collapsible Full 20-Task Question Bank */}
      <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
        <button
          type="button"
          aria-expanded={showAllTasks}
          aria-controls="kb20-full-question-bank"
          onClick={() => setShowAllTasks((prev) => !prev)}
          className="w-full px-5 py-4 flex items-center justify-between gap-4 text-left hover:bg-[var(--bg-canvas)]/70 transition cursor-pointer"
        >
          <div className="space-y-0.5">
            <div className="text-xs sm:text-sm font-semibold text-[var(--ink)]">
              Browse All 20 KenjiBench-20 Benchmark Questions
            </div>
            <p className="text-xs text-[var(--ink-muted)]">
              Complete public fictional suite ({ALL_KB20_TASKS.length} categories
              tested across 3 random seeds = 60 items). Private WA-Dev-40 logs
              are withheld for privacy.
            </p>
          </div>
          <ChevronIcon
            className={`w-4 h-4 text-[var(--ink-muted)] shrink-0 transition-transform duration-200 ${
              showAllTasks ? "rotate-180" : ""
            }`}
          />
        </button>

        {showAllTasks && (
          <div
            id="kb20-full-question-bank"
            className="border-t border-[var(--border)] p-5 bg-[var(--bg-canvas)]/45 space-y-4"
          >
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              {ALL_KB20_TASKS.map((task) => (
                <article
                  key={task.taskId}
                  className="rounded-xl border border-[var(--border)] bg-[var(--bg-surface)] p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-[11px] font-semibold text-[var(--olive-ink)]">
                        {task.taskId}
                      </span>
                      <span className="text-xs font-semibold text-[var(--ink)]">
                        {task.categoryLabel}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <span className="rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] px-2 py-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                        {task.relationship.replaceAll("_", " ")}
                      </span>
                      {task.personaRelevant && (
                        <span className="rounded-full border border-[var(--amber-border)] bg-[var(--amber-bg)] px-2 py-0.5 font-mono text-[10px] text-[var(--amber-ink)]">
                          Persona
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    {task.turns.map((turn, tIdx) => (
                      <div
                        key={`${task.taskId}-t-${tIdx}`}
                        className={`rounded-lg px-2.5 py-1.5 text-xs border whitespace-pre-line ${
                          turn.role === "WRITER"
                            ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)]/55 text-[var(--olive-ink)]"
                            : "border-[var(--border)] bg-[var(--bg-canvas)] text-[var(--ink)]"
                        }`}
                      >
                        <span className="font-mono text-[10px] font-semibold mr-1.5 opacity-75">
                          {turn.role}:
                        </span>
                        {turn.text}
                      </div>
                    ))}
                  </div>

                  <p className="text-[11px] text-[var(--ink-muted)] leading-relaxed">
                    {task.evalFocus}
                  </p>
                </article>
              ))}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
