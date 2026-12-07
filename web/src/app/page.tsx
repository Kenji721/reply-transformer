"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { useConnection } from "@/components/Navbar";
import { UnauthorizedError, postChat, postCompare } from "@/lib/api";
import type { ChatResponse, ChatTurn, ModelInfo } from "@/types/api";
import {
  ArrowRightIcon,
  CheckIcon,
  ChevronIcon,
  CpuIcon,
  LayersIcon,
  PlusIcon,
  RefreshIcon,
  SendIcon,
  SlidersIcon,
  SparklesIcon,
  XIcon,
} from "@/components/Icons";

type ProbeCard = {
  category: string;
  text: string;
  bubbles?: string[];
};

const SPANISH_PROBES: ProbeCard[] = [
  { category: "Casual Check-in", text: "Qué onda we, cómo andas?" },
  {
    category: "Confirming Time",
    text: "Oye a qué hora quedamos siempre? A las 7 o a las 8?",
  },
  {
    category: "Weekend Plans",
    text: "Oye nos vemos mañana para comer tacos o qué?",
  },
  {
    category: "Mid-chat Change · 2 Bubbles",
    text: "Nos vemos a las 6 en el parque / mejor a las 7 por tráfico",
    bubbles: [
      "Nos vemos a las 6 en el parque",
      "No espera mejor a las 7 porque hay mucho tráfico",
    ],
  },
  {
    category: "Project Status",
    text: "Cómo vas con el proyecto? Ya casi terminas?",
  },
  { category: "Right Now", text: "Qué andas haciendo ahorita?" },
];

const MAX_BUBBLE_CHARS = 2000;
const MAX_BUBBLES_PER_TURN = 4;
const MAX_TURNS = 40;
const MAX_INTENT_CHARS = 1000;
const MAX_SYSTEM_PROMPT_CHARS = 2000;
const MAX_FACTS_CHARS = 4000;
const MAX_REQUEST_BYTES = 60_000;
const MAX_COMPARE_MODELS = 6;
const MAX_SAFE_SEED = 2_147_483_647;

const DEFAULT_SYSTEM_PROMPT =
  "- Soy Kenji.\n- Vivo en México y estudio ciencia de datos.\n- Me gusta entrenar en el gym y trabajar en proyectos de IA.";

const TEMPERATURE_PRESETS = [
  { label: "Focused", value: 0.4 },
  { label: "Balanced", value: 0.7 },
  { label: "Expressive", value: 0.95 },
];

type Exchange = {
  contact: ChatTurn;
  replies: ChatResponse[];
  chosen: string;
};

function inferStageBadge(model: ModelInfo): string | null {
  if (model.stage && model.stage.trim()) return model.stage.trim();
  const id = model.model_id.toLowerCase();
  if (id.includes("final")) return "Final";
  if (id.includes("dpo") || id.includes("simpo") || id.includes("pref")) {
    return "Preference";
  }
  if (id.includes("sft") || id.includes("mixed")) return "SFT";
  if (id.includes("mid")) return "Mid-Train";
  if (id.includes("base")) return "Base";
  return null;
}

function SliderControl({
  label,
  value,
  displayValue,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  displayValue?: string;
  min: number;
  max: number;
  step: number;
  onChange: (next: number) => void;
}) {
  return (
    <label className="block space-y-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-[var(--ink)]">{label}</span>
        <output className="font-mono text-[11px] tabular-nums text-[var(--olive-ink)] bg-[var(--bg-olive-wash)] border border-[var(--olive-border)] px-1.5 py-0.5 rounded">
          {displayValue ?? value}
        </output>
      </div>
      <input
        type="range"
        className="olive-range"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}

export default function Playground() {
  const { base, token, health, healthStatus, configure, onUnauthorized } =
    useConnection();

  const [history, setHistory] = useState<Exchange[]>([]);
  const [draft, setDraft] = useState("");
  const [chips, setChips] = useState<string[]>([]);

  const [compare, setCompare] = useState(false);
  const [selectedModel, setSelectedModel] = useState("");
  const [compareModels, setCompareModels] = useState<string[]>([]);

  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(0.9);
  const [maxTokens, setMaxTokens] = useState(128);
  const [seedInput, setSeedInput] = useState("");

  const [systemPrompt, setSystemPrompt] = useState(DEFAULT_SYSTEM_PROMPT);
  const [intent, setIntent] = useState("");
  const [facts, setFacts] = useState("");
  const [useLocalFacts, setUseLocalFacts] = useState(false);

  const [controlsOpen, setControlsOpen] = useState(true);
  const [error, setError] = useState("");
  const [pending, setPending] = useState<ChatTurn | null>(null);

  const composerRef = useRef<HTMLTextAreaElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (typeof window !== "undefined") {
      setControlsOpen(window.innerWidth >= 1024);
    }
  }, []);

  useEffect(() => {
    if (history.length || pending) {
      bottomRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [history, pending]);

  const allModels = useMemo(() => health?.models ?? [], [health]);
  const availableModels = useMemo(
    () => allModels.filter((m) => m.available),
    [allModels],
  );
  const modelMap = useMemo(() => {
    const map = new Map<string, ModelInfo>();
    for (const m of allModels) map.set(m.model_id, m);
    return map;
  }, [allModels]);

  useEffect(() => {
    if (!availableModels.length) return;
    setSelectedModel((prev) => {
      if (prev && availableModels.some((m) => m.model_id === prev)) {
        return prev;
      }
      if (
        health?.default_model &&
        availableModels.some((m) => m.model_id === health.default_model)
      ) {
        return health.default_model;
      }
      return availableModels[0].model_id;
    });

    setCompareModels((prev) => {
      const valid = prev.filter((id) =>
        availableModels.some((m) => m.model_id === id),
      );
      if (valid.length > 0) return valid;
      return availableModels.slice(0, 4).map((m) => m.model_id);
    });
  }, [availableModels, health?.default_model]);

  const activeSingleId =
    availableModels.find((m) => m.model_id === selectedModel)?.model_id ??
    availableModels[0]?.model_id ??
    "";

  const activeCompareIds = compareModels.filter((id) =>
    availableModels.some((m) => m.model_id === id),
  );

  const activeSingleInfo = activeSingleId
    ? modelMap.get(activeSingleId)
    : undefined;

  function toggleCompareModel(modelId: string) {
    if (pending) return;
    if (compareModels.includes(modelId)) {
      if (compareModels.length <= 1) return;
      setCompareModels((prev) => prev.filter((id) => id !== modelId));
      return;
    }
    const validSelected = compareModels.filter((id) =>
      availableModels.some((m) => m.model_id === id),
    );
    if (validSelected.length >= MAX_COMPARE_MODELS) {
      setError(`You can compare at most ${MAX_COMPARE_MODELS} models at once.`);
      return;
    }
    setError("");
    setCompareModels((prev) => [...prev, modelId]);
  }

  function addBubble() {
    if (pending) return;
    const text = draft.trim();
    if (!text) {
      setError("A bubble cannot be empty or whitespace-only.");
      return;
    }
    if (draft.length > MAX_BUBBLE_CHARS) {
      setError(`Each bubble must be at most ${MAX_BUBBLE_CHARS} characters.`);
      return;
    }
    if (chips.length >= MAX_BUBBLES_PER_TURN) {
      setError(`A turn can contain at most ${MAX_BUBBLES_PER_TURN} bubbles.`);
      return;
    }
    setError("");
    setChips((prev) => [...prev, text]);
    setDraft("");
    composerRef.current?.focus();
  }

  function clearConversation() {
    if (pending) return;
    setHistory([]);
    setChips([]);
    setDraft("");
    setError("");
  }

  function applyProbe(probe: ProbeCard) {
    if (pending) return;
    if (probe.bubbles && probe.bubbles.length > 1) {
      if (probe.bubbles.length > MAX_BUBBLES_PER_TURN) return;
      setChips(probe.bubbles.slice(0, -1));
      setDraft(probe.bubbles[probe.bubbles.length - 1]);
      composerRef.current?.focus();
      return;
    }
    setChips([]);
    setDraft(probe.text);
    composerRef.current?.focus();
  }

  async function sendTurn() {
    if (pending) return;
    const bubbles = [...chips, ...(draft.trim() ? [draft.trim()] : [])];
    if (!bubbles.length || bubbles.some((bubble) => !bubble.trim())) {
      setError("A bubble cannot be empty or whitespace-only.");
      return;
    }
    if (draft.length > MAX_BUBBLE_CHARS || bubbles.some((bubble) => bubble.length > MAX_BUBBLE_CHARS)) {
      setError(`Each bubble must be at most ${MAX_BUBBLE_CHARS} characters.`);
      return;
    }
    if (bubbles.length > MAX_BUBBLES_PER_TURN) {
      setError(`A turn can contain at most ${MAX_BUBBLES_PER_TURN} bubbles.`);
      return;
    }
    if (compare) {
      if (activeCompareIds.length === 0) return;
      if (activeCompareIds.length > MAX_COMPARE_MODELS) {
        setError(`You can compare at most ${MAX_COMPARE_MODELS} models at once.`);
        return;
      }
    }

    const trimmedSeed = seedInput.trim();
    let parsedSeed: number | undefined;
    if (trimmedSeed !== "") {
      const n = Number(trimmedSeed);
      if (
        !/^\d+$/.test(trimmedSeed) ||
        !Number.isSafeInteger(n) ||
        n < 0 ||
        n > MAX_SAFE_SEED
      ) {
        setError(
          `Seed must be a whole number between 0 and ${MAX_SAFE_SEED}, or left blank.`,
        );
        return;
      }
      parsedSeed = n;
    }

    const contact: ChatTurn = { role: "CONTACT", bubbles };
    const turns: ChatTurn[] = history
      .flatMap(({ contact: pastContact, replies, chosen }): ChatTurn[] => {
        const picked =
          replies.find((r) => r.model_id === chosen) ?? replies[0];
        const cleanWriter = (picked?.reply_bubbles ?? [])
          .map((b) => b.trim())
          .filter(Boolean);
        if (!cleanWriter.length) {
          return [pastContact];
        }
        const boundedWriter =
          cleanWriter.length <= 12
            ? cleanWriter
            : [...cleanWriter.slice(0, 11), cleanWriter.slice(11).join("\n")];
        return [
          pastContact,
          {
            role: "WRITER",
            bubbles: boundedWriter,
          },
        ];
      })
      .concat(contact)
      .slice(-MAX_TURNS)
      .map((turn) => ({
        ...turn,
        // Preserve the displayed history while bounding outbound bubble text.
        bubbles: turn.bubbles.map((bubble) =>
          Array.from(bubble).slice(0, MAX_BUBBLE_CHARS).join(""),
        ),
      }));

    const baseReq = {
      turns,
      temperature,
      top_p: topP,
      max_new_tokens: maxTokens,
      ...(parsedSeed !== undefined ? { seed: parsedSeed } : {}),
      ...(systemPrompt.trim() ? { system_prompt: systemPrompt.trim() } : {}),
      intent,
      facts,
      include_local_facts: !!health?.local_facts_enabled && useLocalFacts,
    };

    const reqPayload = compare
      ? { ...baseReq, model_ids: activeCompareIds }
      : { ...baseReq, model_id: activeSingleId || "final" };

    if (new TextEncoder().encode(JSON.stringify(reqPayload)).length > MAX_REQUEST_BYTES) {
      setError("Request exceeds the 60 KB payload limit. Shorten the prompt or clear conversation history.");
      return;
    }

    setPending(contact);
    setError("");

    try {
      const replies = compare
        ? (await postCompare(base, reqPayload, token)).results
        : [await postChat(base, reqPayload, token)];

      if (!replies.length) {
        throw new Error("Inference server returned no replies.");
      }

      const defaultChosen =
        replies.find((r) => r.model_id === activeSingleId)?.model_id ??
        replies[0].model_id;

      setHistory((prev) => [
        ...prev,
        {
          contact,
          replies,
          chosen: defaultChosen,
        },
      ]);
      setChips([]);
      setDraft("");
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        if (err.source === "proxy") {
          onUnauthorized("proxy");
          return;
        }
        setError(
          `Backend rejected credentials: ${err.message}. Check your endpoint X-API-Key or server token.`,
        );
        return;
      }
      setError(err instanceof Error ? err.message : "Inference failed.");
    } finally {
      setPending(null);
    }
  }

  const canSend =
    !pending &&
    (chips.length > 0 || draft.trim().length > 0) &&
    (!compare || activeCompareIds.length > 0);

  return (
    <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8 space-y-6">
      {/* Compact Hero Header Strip */}
      <section className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-5 border-b border-[var(--border)]">
        <div className="space-y-1.5 max-w-2xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--ink-subtle)]">
            Interactive Evaluation · From-Scratch Spanish Decoder
          </p>
          <h1 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]">
            Conversational Playground
          </h1>
          <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
            Evaluate multi-bubble Mexican Spanish replies from our 176.2M-parameter
            Transformer trained from scratch.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <div
            role="group"
            aria-label="Evaluation mode"
            className="inline-flex items-center rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] p-1"
          >
            <button
              type="button"
              onClick={() => setCompare(false)}
              className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition cursor-pointer ${
                !compare
                  ? "bg-[var(--olive)] text-white shadow-xs"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              Single Model
            </button>
            <button
              type="button"
              onClick={() => setCompare(true)}
              className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition cursor-pointer ${
                compare
                  ? "bg-[var(--olive)] text-white shadow-xs"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              Compare Checkpoints
            </button>
          </div>

          <button
            type="button"
            aria-expanded={controlsOpen}
            aria-controls="playground-controls"
            onClick={() => setControlsOpen((prev) => !prev)}
            className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] px-3.5 py-2 text-xs font-medium text-[var(--ink)] shadow-2xs transition cursor-pointer"
          >
            <SlidersIcon className="w-3.5 h-3.5 text-[var(--olive)]" />
            <span>Controls</span>
          </button>
        </div>
      </section>

      {/* Offline Guidance Banner */}
      {!health && (
        <section
          aria-label="Inference server status"
          className="rounded-2xl border border-[var(--amber-border)] bg-[var(--amber-bg)] px-5 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4"
        >
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-[var(--amber-ink)]" />
              <h2 className="text-sm font-semibold text-[var(--amber-ink)]">
                {healthStatus === "connecting"
                  ? "Inference backend is warming up"
                  : "Inference backend is currently offline"}
              </h2>
            </div>
            <p className="text-xs leading-relaxed text-[var(--amber-ink)]/90 max-w-2xl">
              If this deployment points to a serverless GPU worker, a cold start
              can take a moment, or your local FastAPI server may be stopped.
              You can configure a custom endpoint or inspect the full research
              results while the worker warms up.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={configure}
              className="rounded-xl border border-[var(--amber-border)] bg-[var(--bg-surface)] hover:bg-white px-3.5 py-2 text-xs font-medium text-[var(--ink)] transition cursor-pointer"
            >
              Configure Endpoint
            </button>
            <Link
              href="/architecture"
              className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--amber-border)] bg-[var(--bg-surface)] hover:bg-white px-3.5 py-2 text-xs font-medium text-[var(--ink)] transition"
            >
              <span>Explore Architecture</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
            <Link
              href="/benchmarks"
              className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--olive)] hover:bg-[var(--olive-deep)] px-3.5 py-2 text-xs font-medium text-white transition"
            >
              <span>View Benchmarks</span>
              <ArrowRightIcon className="w-3.5 h-3.5" />
            </Link>
          </div>
        </section>
      )}

      {/* Workspace */}
      <div
        className={`grid gap-6 items-start ${
          controlsOpen ? "lg:grid-cols-[310px_minmax(0,1fr)]" : "grid-cols-1"
        }`}
      >
        {/* Left Controls Rail */}
        {controlsOpen && (
          <aside
            id="playground-controls"
            className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 shadow-2xs space-y-6"
          >
            <fieldset disabled={!!pending} className="space-y-6 min-w-0">
              {/* Model Selection */}
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]">
                    {compare ? "Checkpoints to Compare" : "Active Checkpoint"}
                  </h2>
                  {availableModels.length > 0 && (
                    <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                      {compare
                        ? `${activeCompareIds.length}/${availableModels.length} selected`
                        : `${availableModels.length} ready`}
                    </span>
                  )}
                </div>

                {!availableModels.length ? (
                  <div className="rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-recessed)]/50 p-3.5 text-xs text-[var(--ink-muted)]">
                    {health
                      ? "No model checkpoints are currently available on the server."
                      : "Connect to an inference server to list available model checkpoints."}
                  </div>
                ) : !compare ? (
                  <div
                    role="radiogroup"
                    aria-label="Active checkpoint"
                    className="space-y-2"
                  >
                    {availableModels.map((m) => {
                      const isSelected = m.model_id === activeSingleId;
                      const stage = inferStageBadge(m);
                      return (
                        <label
                          key={m.model_id}
                          className={`block w-full text-left rounded-xl border p-3 transition cursor-pointer focus-within:ring-2 focus-within:ring-[var(--olive)]/40 ${
                            isSelected
                              ? "border-[var(--olive)] bg-[var(--bg-olive-wash)]/75 shadow-2xs"
                              : "border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
                          }`}
                        >
                          <input
                            type="radio"
                            name="active-checkpoint"
                            value={m.model_id}
                            checked={isSelected}
                            onChange={() => setSelectedModel(m.model_id)}
                            className="sr-only"
                          />
                          <div className="flex items-start justify-between gap-2">
                            <span className="text-xs font-semibold text-[var(--ink)] leading-snug">
                              {m.label}
                            </span>
                            {stage && (
                              <span
                                className={`shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-medium border ${
                                  isSelected
                                    ? "border-[var(--olive-border)] bg-[var(--bg-surface)] text-[var(--olive-ink)]"
                                    : "border-[var(--border)] bg-[var(--bg-recessed)] text-[var(--ink-muted)]"
                                }`}
                              >
                                {stage}
                              </span>
                            )}
                          </div>
                          {m.description && (
                            <p className="mt-1 text-[11px] leading-relaxed text-[var(--ink-muted)]">
                              {m.description}
                            </p>
                          )}
                          <div className="mt-2 flex items-center justify-between gap-2 font-mono text-[10px] text-[var(--ink-subtle)]">
                            <span className="truncate">{m.model_id}</span>
                            {m.sha256_short && (
                              <span className="rounded bg-[var(--bg-recessed)] px-1.5 py-0.5 text-[var(--ink-muted)]">
                                {m.sha256_short}
                              </span>
                            )}
                          </div>
                        </label>
                      );
                    })}
                  </div>
                ) : (
                  <div className="space-y-2">
                    {availableModels.map((m) => {
                      const checked = activeCompareIds.includes(m.model_id);
                      const isOnlyChecked =
                        checked && activeCompareIds.length <= 1;
                      const stage = inferStageBadge(m);
                      return (
                        <label
                          key={m.model_id}
                          className={`flex items-start gap-2.5 rounded-xl border p-3 transition cursor-pointer ${
                            checked
                              ? "border-[var(--olive)] bg-[var(--bg-olive-wash)]/70"
                              : "border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={isOnlyChecked}
                            onChange={() => toggleCompareModel(m.model_id)}
                            className="mt-0.5 h-4 w-4 rounded border-[var(--border-strong)] accent-[var(--olive)]"
                          />
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-xs font-semibold text-[var(--ink)] truncate">
                                {m.label}
                              </span>
                              {stage && (
                                <span className="shrink-0 rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                                  {stage}
                                </span>
                              )}
                            </div>
                            <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[10px] text-[var(--ink-subtle)]">
                              <span className="truncate">{m.model_id}</span>
                              {m.sha256_short && <span>{m.sha256_short}</span>}
                            </div>
                          </div>
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* System Prompt Preset */}
              <div className="pt-5 border-t border-[var(--border)] space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="rt-system-prompt"
                    className="font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]"
                  >
                    System Prompt
                  </label>
                  <div className="flex items-center gap-1">
                    {systemPrompt.trim() !== "" &&
                      systemPrompt !== DEFAULT_SYSTEM_PROMPT && (
                        <span className="rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] px-2 py-0.5 font-mono text-[10px] text-[var(--olive-ink)]">
                          Custom
                        </span>
                      )}
                    <button
                      type="button"
                      onClick={() => setSystemPrompt(DEFAULT_SYSTEM_PROMPT)}
                      className={`rounded-full border px-2 py-0.5 font-mono text-[10px] transition cursor-pointer ${
                        systemPrompt === DEFAULT_SYSTEM_PROMPT
                          ? "border-[var(--olive)] bg-[var(--bg-olive-wash)] text-[var(--olive-ink)] font-semibold"
                          : "border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)] hover:text-[var(--ink)]"
                      }`}
                    >
                      Default
                    </button>
                    <button
                      type="button"
                      onClick={() => setSystemPrompt("")}
                      className={`rounded-full border px-2 py-0.5 font-mono text-[10px] transition cursor-pointer ${
                        !systemPrompt.trim()
                          ? "border-[var(--olive)] bg-[var(--bg-olive-wash)] text-[var(--olive-ink)] font-semibold"
                          : "border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)] hover:text-[var(--ink)]"
                      }`}
                    >
                      Off
                    </button>
                  </div>
                </div>

                <textarea
                  id="rt-system-prompt"
                  rows={3}
                  maxLength={MAX_SYSTEM_PROMPT_CHARS}
                  value={systemPrompt}
                  onChange={(e) => setSystemPrompt(e.target.value)}
                  placeholder="Optional persona grounding at top of <CONTEXT> (click Default to restore)"
                  className="w-full rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/60 px-3 py-2 text-xs leading-relaxed text-[var(--ink)] placeholder:text-[var(--ink-subtle)] focus:outline-none focus:border-[var(--olive)] focus:ring-2 focus:ring-[var(--olive)]/20"
                />

                <p className="text-[11px] leading-relaxed text-[var(--ink-muted)]">
                  Pinned at the top of{" "}
                  <code className="font-mono text-[var(--ink)]">
                    &lt;CONTEXT&gt;
                  </code>
                  . Short factual bullets work best on this from-scratch decoder.
                </p>
              </div>

              {/* Sampling & Decoding */}
              <div className="pt-5 border-t border-[var(--border)] space-y-4">
                <h2 className="font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]">
                  Sampling &amp; Decoding
                </h2>

                <div className="grid grid-cols-3 gap-1.5">
                  {TEMPERATURE_PRESETS.map((preset) => {
                    const active = Math.abs(temperature - preset.value) < 0.001;
                    return (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() => setTemperature(preset.value)}
                        className={`rounded-lg border px-2 py-1.5 text-[11px] font-medium transition cursor-pointer ${
                          active
                            ? "border-[var(--olive)] bg-[var(--bg-olive-wash)] text-[var(--olive-ink)]"
                            : "border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)] hover:text-[var(--ink)] hover:border-[var(--border-strong)]"
                        }`}
                      >
                        {preset.label} ({preset.value})
                      </button>
                    );
                  })}
                </div>

                <SliderControl
                  label="Temperature"
                  value={temperature}
                  displayValue={temperature.toFixed(2)}
                  min={0.05}
                  max={1.5}
                  step={0.05}
                  onChange={setTemperature}
                />

                <SliderControl
                  label="Top-p"
                  value={topP}
                  displayValue={topP.toFixed(2)}
                  min={0.1}
                  max={1.0}
                  step={0.01}
                  onChange={setTopP}
                />

                <SliderControl
                  label="Max tokens"
                  value={maxTokens}
                  min={16}
                  max={256}
                  step={1}
                  onChange={setMaxTokens}
                />

                <div>
                  <label
                    htmlFor="rt-seed-input"
                    className="flex items-center justify-between text-xs font-medium text-[var(--ink)] mb-1.5"
                  >
                    <span>Seed</span>
                    <span className="font-normal text-[var(--ink-subtle)]">
                      Optional
                    </span>
                  </label>
                  <input
                    id="rt-seed-input"
                    type="number"
                    min={0}
                    max={MAX_SAFE_SEED}
                    step={1}
                    value={seedInput}
                    onChange={(e) => setSeedInput(e.target.value)}
                    placeholder="Random"
                    className="w-full rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/60 px-3 py-2 font-mono text-xs text-[var(--ink)] placeholder:text-[var(--ink-subtle)] focus:outline-none focus:border-[var(--olive)] focus:ring-2 focus:ring-[var(--olive)]/20"
                  />
                </div>
              </div>

              {/* Collapsible Advanced Prompt Framing */}
              <details className="pt-5 border-t border-[var(--border)] group">
                <summary className="flex items-center justify-between cursor-pointer list-none text-xs font-medium text-[var(--ink)]">
                  <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--ink-subtle)] group-open:text-[var(--ink)]">
                    Advanced Prompt Framing
                  </span>
                  <ChevronIcon className="w-4 h-4 text-[var(--ink-subtle)] transition-transform group-open:rotate-180" />
                </summary>

                <div className="mt-3 space-y-3">
                  <p className="text-[11px] leading-relaxed text-[var(--ink-muted)] rounded-xl border border-[var(--border)] bg-[var(--bg-recessed)]/55 p-2.5">
                    Optional tag controls for probing{" "}
                    <code className="font-mono">&lt;INTENT&gt;</code> or{" "}
                    <code className="font-mono">&lt;FACTS&gt;</code> conditioning
                    directly alongside the conversation.
                  </p>

                  <div>
                    <label
                      htmlFor="rt-intent-input"
                      className="block text-xs font-medium text-[var(--ink)] mb-1"
                    >
                      &lt;INTENT&gt;
                    </label>
                    <input
                      id="rt-intent-input"
                      type="text"
                      maxLength={MAX_INTENT_CHARS}
                      value={intent}
                      onChange={(e) => setIntent(e.target.value)}
                      placeholder="Optional response intent"
                      className="w-full rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/60 px-3 py-2 text-xs text-[var(--ink)] placeholder:text-[var(--ink-subtle)] focus:outline-none focus:border-[var(--olive)]"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="rt-facts-input"
                      className="block text-xs font-medium text-[var(--ink)] mb-1"
                    >
                      &lt;FACTS&gt;
                    </label>
                    <textarea
                      id="rt-facts-input"
                      rows={3}
                      maxLength={MAX_FACTS_CHARS}
                      value={facts}
                      onChange={(e) => setFacts(e.target.value)}
                      placeholder="Optional conditioning facts"
                      className="w-full rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/60 px-3 py-2 text-xs text-[var(--ink)] placeholder:text-[var(--ink-subtle)] focus:outline-none focus:border-[var(--olive)]"
                    />
                  </div>

                  {health?.local_facts_enabled && (
                    <label className="flex items-start gap-2 rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/60 p-2.5 text-xs text-[var(--ink)] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={useLocalFacts}
                        onChange={(e) => setUseLocalFacts(e.target.checked)}
                        className="mt-0.5 h-4 w-4 rounded accent-[var(--olive)]"
                      />
                      <span>Use server local profile &lt;FACTS&gt;</span>
                    </label>
                  )}
                </div>
              </details>

              <div className="pt-4 border-t border-[var(--border)]">
                <button
                  type="button"
                  onClick={clearConversation}
                  disabled={!history.length && !chips.length && !draft && !error}
                  className="w-full inline-flex items-center justify-center gap-2 rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/70 hover:border-[var(--border-strong)] hover:bg-[var(--bg-recessed)] disabled:opacity-45 disabled:cursor-not-allowed px-3.5 py-2.5 text-xs font-medium text-[var(--ink)] transition cursor-pointer"
                >
                  <RefreshIcon className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
                  <span>Clear Conversation</span>
                </button>
              </div>
            </fieldset>
          </aside>
        )}

        {/* Main Conversation Stage Card */}
        <section className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] shadow-2xs overflow-hidden flex flex-col min-w-0">
          {/* Card Top Bar */}
          <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-canvas)]/55 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 min-w-0">
              <CpuIcon className="w-4 h-4 text-[var(--olive)] shrink-0" />
              <span className="text-sm font-medium text-[var(--ink)] truncate">
                {compare
                  ? `Comparing ${activeCompareIds.length || availableModels.length} checkpoints`
                  : activeSingleInfo?.label ??
                    (activeSingleId || "No model selected")}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <span className="rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] px-2.5 py-0.5 font-mono text-[10px] font-medium text-[var(--ink-muted)]">
                KV-Cached
              </span>
              {history.length > 0 && (
                <button
                  type="button"
                  onClick={clearConversation}
                  disabled={!!pending}
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] disabled:opacity-45 disabled:cursor-not-allowed px-2.5 py-0.5 text-[11px] font-medium text-[var(--ink-muted)] hover:text-[var(--ink)] transition cursor-pointer"
                >
                  <XIcon className="w-3 h-3" />
                  <span>Clear</span>
                </button>
              )}
            </div>
          </div>

          {/* Transcript */}
          <div
            aria-live="polite"
            className="p-5 sm:p-6 min-h-[380px] max-h-[62vh] overflow-y-auto space-y-6 bg-[var(--bg-surface)]"
          >
            {!history.length && !pending && (
              <div className="py-4 sm:py-6 max-w-2xl mx-auto space-y-6">
                <div className="text-center space-y-2">
                  <div className="inline-flex items-center gap-1.5 rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] px-3 py-1 text-[11px] font-medium text-[var(--olive-ink)]">
                    <SparklesIcon className="w-3.5 h-3.5" />
                    <span>Mexican Spanish Multi-Bubble Evaluation</span>
                  </div>
                  <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
                    Test casual Mexican Spanish &amp; multi-bubble timing
                  </h2>
                  <p className="text-xs sm:text-sm text-[var(--ink-muted)] leading-relaxed">
                    Select a natural WhatsApp probe below to populate the
                    composer, or type your own multi-bubble turn in Spanish.
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {SPANISH_PROBES.map((probe) => (
                    <button
                      key={probe.text}
                      type="button"
                      onClick={() => applyProbe(probe)}
                      className="text-left rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/55 hover:border-[var(--olive-border)] hover:bg-[var(--bg-olive-wash)]/55 p-3.5 transition group cursor-pointer"
                    >
                      <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)] group-hover:text-[var(--olive)]">
                        {probe.category}
                      </div>
                      <div className="mt-1 text-sm font-medium text-[var(--ink)]">
                        {probe.text}
                      </div>
                    </button>
                  ))}
                </div>

                {availableModels.length >= 2 && !compare && (
                  <div className="flex justify-center pt-1">
                    <button
                      type="button"
                      onClick={() => setCompare(true)}
                      className="inline-flex items-center gap-2 rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] hover:bg-[var(--olive-border)]/50 px-4 py-2 text-xs font-medium text-[var(--olive-ink)] transition cursor-pointer"
                    >
                      <LayersIcon className="w-3.5 h-3.5" />
                      <span>
                        Compare side-by-side across {availableModels.length}{" "}
                        checkpoints →
                      </span>
                    </button>
                  </div>
                )}
              </div>
            )}

            {history.map(({ contact, replies, chosen }, turnIdx) => (
              <article key={turnIdx} className="space-y-4">
                {/* CONTACT bubbles */}
                <div className="flex flex-col items-start space-y-1.5">
                  <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)] px-1">
                    Contact
                  </span>
                  {contact.bubbles.map((bubble, bIdx) => (
                    <div
                      key={bIdx}
                      className="max-w-[85%] sm:max-w-[75%] rounded-2xl rounded-bl-sm bg-[var(--bg-recessed)] border border-[var(--border)]/70 px-4 py-2.5 text-sm leading-relaxed text-[var(--ink)] whitespace-pre-wrap break-words"
                    >
                      {bubble}
                    </div>
                  ))}
                </div>

                {/* WRITER reply: Single vs Compare */}
                {replies.length === 1 ? (
                  (() => {
                    const r = replies[0];
                    return (
                      <div className="flex flex-col items-end space-y-1.5">
                        <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)] px-1">
                          Writer · {modelMap.get(r.model_id)?.label ?? r.model_id}
                        </span>
                        {r.reply_bubbles.map((bubble, bIdx) => (
                          <div
                            key={bIdx}
                            className="max-w-[85%] sm:max-w-[75%] rounded-2xl rounded-br-sm bg-[var(--olive)] px-4 py-2.5 text-sm leading-relaxed text-white shadow-2xs whitespace-pre-wrap break-words"
                          >
                            {bubble}
                          </div>
                        ))}
                        <p className="font-mono text-[11px] tabular-nums text-[var(--ink-subtle)] px-1 pt-0.5">
                          {r.model_id} · {r.reply_bubbles.length}{" "}
                          {r.reply_bubbles.length === 1 ? "bubble" : "bubbles"}{" "}
                          · {r.tokens} tokens · {r.stop} · {r.latency_ms} ms
                        </p>
                      </div>
                    );
                  })()
                ) : (
                  <div className="space-y-2">
                    <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)] px-1">
                      Checkpoint Comparison · {replies.length} responses
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                      {replies.map((r) => {
                        const info = modelMap.get(r.model_id);
                        const stage = info ? inferStageBadge(info) : null;
                        const isChosen = chosen === r.model_id;
                        const isLatestTurn = turnIdx === history.length - 1;
                        return (
                          <div
                            key={r.model_id}
                            className={`rounded-xl border p-4 bg-[var(--bg-surface)] flex flex-col justify-between gap-3 transition ${
                              isChosen
                                ? "border-[var(--olive)] ring-1 ring-[var(--olive)]/20"
                                : "border-[var(--border)]"
                            }`}
                          >
                            <div className="space-y-2.5">
                              <div className="flex items-center justify-between gap-2 pb-2 border-b border-[var(--border)]">
                                <span className="text-xs font-semibold text-[var(--ink)] truncate">
                                  {info?.label ?? r.model_id}
                                </span>
                                {stage && (
                                  <span className="shrink-0 rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] px-2 py-0.5 font-mono text-[10px] text-[var(--olive-ink)]">
                                    {stage}
                                  </span>
                                )}
                              </div>

                              <div className="flex flex-col items-end space-y-1.5">
                                {r.reply_bubbles.map((bubble, bIdx) => (
                                  <div
                                    key={bIdx}
                                    className="max-w-full rounded-2xl rounded-br-sm bg-[var(--bg-olive-wash)] border border-[var(--olive-border)]/70 px-3.5 py-2 text-sm leading-relaxed text-[var(--olive-ink)] whitespace-pre-wrap break-words"
                                  >
                                    {bubble}
                                  </div>
                                ))}
                              </div>
                            </div>

                            <div className="space-y-2 pt-1">
                              <p className="font-mono text-[10px] tabular-nums text-[var(--ink-subtle)]">
                                {r.model_id} · {r.reply_bubbles.length}{" "}
                                {r.reply_bubbles.length === 1
                                  ? "bubble"
                                  : "bubbles"}{" "}
                                · {r.tokens} tok · {r.stop} · {r.latency_ms} ms
                              </p>

                              {isLatestTurn && (
                                <button
                                  type="button"
                                  disabled={!!pending}
                                  aria-pressed={isChosen}
                                  onClick={() =>
                                    setHistory((prev) =>
                                      prev.map((item, idx) =>
                                        idx === turnIdx
                                          ? { ...item, chosen: r.model_id }
                                          : item,
                                      ),
                                    )
                                  }
                                  className={`w-full inline-flex items-center justify-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
                                    isChosen
                                      ? "bg-[var(--olive)] text-white"
                                      : "border border-[var(--olive-border)] bg-[var(--bg-olive-wash)]/70 text-[var(--olive-ink)] hover:bg-[var(--bg-olive-wash)]"
                                  }`}
                                >
                                  {isChosen && (
                                    <CheckIcon className="w-3.5 h-3.5" />
                                  )}
                                  <span>
                                    {isChosen
                                      ? "Selected for next turn"
                                      : "Use for next turn"}
                                  </span>
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </article>
            ))}

            {pending && (
              <div className="space-y-4">
                <div className="flex flex-col items-start space-y-1.5">
                  <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)] px-1">
                    Contact
                  </span>
                  {pending.bubbles.map((bubble, idx) => (
                    <div
                      key={idx}
                      className="max-w-[85%] sm:max-w-[75%] rounded-2xl rounded-bl-sm bg-[var(--bg-recessed)] border border-[var(--border)]/70 px-4 py-2.5 text-sm leading-relaxed text-[var(--ink)] whitespace-pre-wrap break-words"
                    >
                      {bubble}
                    </div>
                  ))}
                </div>

                <div className="flex flex-col items-end space-y-1.5">
                  <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)] px-1">
                    Generating…
                  </span>
                  <div className="inline-flex items-center gap-1.5 rounded-2xl rounded-br-sm bg-[var(--bg-olive-wash)] border border-[var(--olive-border)] px-4 py-3">
                    <span className="w-2 h-2 rounded-full bg-[var(--olive)] rt-dot-1" />
                    <span className="w-2 h-2 rounded-full bg-[var(--olive)] rt-dot-2" />
                    <span className="w-2 h-2 rounded-full bg-[var(--olive)] rt-dot-3" />
                  </div>
                  {(!health || healthStatus === "connecting") && (
                    <p className="max-w-[85%] text-xs text-[var(--ink-muted)]">
                      Waking GPU backend (first request may take ~15–25 s)…
                    </p>
                  )}
                </div>
              </div>
            )}

            <div ref={bottomRef} />
          </div>

          {/* Multi-Bubble Composer */}
          <fieldset
            disabled={!!pending}
            className="border-t border-[var(--border)] bg-[var(--bg-canvas)]/45 p-4 sm:p-5 space-y-3"
          >
            {chips.length > 0 && (
              <div className="flex flex-wrap items-center gap-2">
                {chips.map((chip, idx) => (
                  <button
                    key={`${chip}-${idx}`}
                    type="button"
                    aria-label={`Remove bubble ${idx + 1}`}
                    onClick={() =>
                      setChips((prev) => prev.filter((_, j) => j !== idx))
                    }
                    className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-strong)] bg-[var(--bg-recessed)] hover:bg-[var(--border)]/60 px-3 py-1 text-xs text-[var(--ink)] transition cursor-pointer"
                  >
                    <span className="max-w-[240px] truncate">{chip}</span>
                    <span aria-hidden="true" className="text-[var(--ink-subtle)]">
                      ×
                    </span>
                  </button>
                ))}
              </div>
            )}

            <div>
              <label
                htmlFor="rt-composer"
                className="sr-only"
              >
                Contact turn message
              </label>
              <textarea
                id="rt-composer"
                ref={composerRef}
                rows={2}
                value={draft}
                maxLength={MAX_BUBBLE_CHARS}
                disabled={!!pending || chips.length >= MAX_BUBBLES_PER_TURN}
                placeholder={
                  chips.length >= MAX_BUBBLES_PER_TURN
                    ? `Maximum ${MAX_BUBBLES_PER_TURN} incoming bubbles queued — send turn or remove a chip.`
                    : "Write a message in Mexican Spanish…"
                }
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    if (e.shiftKey) addBubble();
                    else void sendTurn();
                  }
                }}
                className="w-full rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-sm text-[var(--ink)] placeholder:text-[var(--ink-subtle)] focus:outline-none focus:border-[var(--olive)] focus:ring-2 focus:ring-[var(--olive)]/20 resize-y"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-[11px] text-[var(--ink-subtle)]">
                Press <kbd className="font-mono px-1 py-0.5 rounded border border-[var(--border)] bg-[var(--bg-surface)]">Enter</kbd> to send ·{" "}
                <kbd className="font-mono px-1 py-0.5 rounded border border-[var(--border)] bg-[var(--bg-surface)]">Shift+Enter</kbd> to queue bubble ({chips.length}/{MAX_BUBBLES_PER_TURN})
              </p>

              <div className="flex items-center gap-2 ml-auto">
                <button
                  type="button"
                  disabled={!draft.trim() || chips.length >= MAX_BUBBLES_PER_TURN}
                  onClick={addBubble}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] hover:border-[var(--olive-border)] hover:bg-[var(--bg-olive-wash)]/40 disabled:opacity-45 disabled:cursor-not-allowed px-3.5 py-2 text-xs font-medium text-[var(--ink)] transition cursor-pointer"
                >
                  <PlusIcon className="w-3.5 h-3.5 text-[var(--olive)]" />
                  <span>Add bubble</span>
                </button>
                <button
                  type="button"
                  disabled={!canSend}
                  onClick={() => void sendTurn()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--olive)] hover:bg-[var(--olive-deep)] disabled:opacity-45 disabled:cursor-not-allowed px-4 py-2 text-xs font-medium text-white shadow-xs transition cursor-pointer"
                >
                  <SendIcon className="w-3.5 h-3.5" />
                  <span>Send Turn</span>
                </button>
              </div>
            </div>

            {error && (
              <div
                role="alert"
                className="rounded-xl border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3.5 py-2.5 text-xs text-[var(--danger-ink)]"
              >
                {error}
              </div>
            )}
          </fieldset>
        </section>
      </div>
    </main>
  );
}
