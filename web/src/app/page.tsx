"use client";
import { useEffect, useRef, useState } from "react";
import { useConnection } from "@/components/Navbar";
import { postChat, postCompare } from "@/lib/api";
import type { ChatTurn, ChatResponse } from "@/types/api";

const prompts = [
  "Hola, ¿quién eres?",
  "¿Cuál es tu sueño?",
  "¿A qué te dedicas?",
  "¿Qué haces normalmente los fines de semana?",
  "¿Qué música te gusta escuchar?",
  "¿Nos vemos este sábado para caminar?",
];
type Exchange = { contact: ChatTurn; replies: ChatResponse[]; chosen: string };
function Slider({
  label,
  value,
  min,
  max,
  step,
  change,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  change: (n: number) => void;
}) {
  return (
    <label>
      {label}
      <output>{value}</output>
      <input
        type="range"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => change(+e.target.value)}
      />
    </label>
  );
}
export default function Playground() {
  const { base, health, configure } = useConnection();
  const [history, setHistory] = useState<Exchange[]>([]);
  const [draft, setDraft] = useState(""),
    [chips, setChips] = useState<string[]>([]);
  const [model, setModel] = useState("mixed_v1"),
    [compare, setCompare] = useState(false);
  const [temp, setTemp] = useState(0.7),
    [top, setTop] = useState(0.9),
    [tokens, setTokens] = useState(128);
  const [intent, setIntent] = useState(""),
    [facts, setFacts] = useState(""),
    [local, setLocal] = useState(false);
  const [open, setOpen] = useState(false),
    [error, setError] = useState("");
  const [pending, setPending] = useState<ChatTurn | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (history.length || pending)
      bottom.current?.scrollIntoView({ block: "nearest" });
  }, [history, pending]);
  const available = health?.models.filter((m) => m.available) || [];
  const selected = available.some((m) => m.model_id === model)
    ? model
    : available[0]?.model_id;
  function add() {
    if (draft.trim() && chips.length < 4) {
      setChips([...chips, draft.trim()]);
      setDraft("");
    }
  }
  async function send() {
    const bubbles = [...chips, ...(draft.trim() ? [draft.trim()] : [])];
    if (!bubbles.length || bubbles.length > 4 || pending || !selected) return;
    const contact: ChatTurn = { role: "CONTACT", bubbles };
    const turns = history
      .flatMap(({ contact, replies, chosen }): ChatTurn[] => [
        contact,
        {
          role: "WRITER",
          bubbles: replies.find((r) => r.model_id === chosen)!.reply_bubbles,
        },
      ])
      .concat(contact);
    const req = {
      turns,
      temperature: temp,
      top_p: top,
      max_new_tokens: tokens,
      intent,
      facts,
      include_local_facts: !!health?.local_facts_enabled && local,
    };
    setPending(contact);
    setError("");
    try {
      const replies = compare
        ? (
            await postCompare(base, {
              ...req,
              model_ids: available.map((m) => m.model_id),
            })
          ).results
        : [await postChat(base, { ...req, model_id: selected })];
      if (!replies.length) throw new Error("Server returned no replies.");
      setHistory([
        ...history,
        {
          contact,
          replies,
          chosen: (replies.find((r) => r.model_id === selected) || replies[0])
            .model_id,
        },
      ]);
      setChips([]);
      setDraft("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Inference failed.");
    } finally {
      setPending(null);
    }
  }
  return (
    <main>
      <div className="title">
        <h1>Chat Playground</h1>
        <button
          aria-expanded={open}
          aria-controls="controls"
          onClick={() => setOpen(!open)}
        >
          Model controls
        </button>
      </div>
      {!health && (
        <div className="notice">
          Inference server offline.{" "}
          <button onClick={configure}>Configure endpoint</button>
        </div>
      )}
      <div className={open ? "workspace expanded" : "workspace"}>
        {open && (
          <aside id="controls">
            <fieldset disabled={!!pending}>
              <legend>Generation settings</legend>
              <label>
                Mode
                <select
                  value={compare ? "compare" : "single"}
                  onChange={(e) => setCompare(e.target.value === "compare")}
                >
                  <option value="single">Single Chat</option>
                  <option value="compare">Compare All Models</option>
                </select>
              </label>
              <label>
                Model
                <select
                  disabled={compare}
                  value={selected || ""}
                  onChange={(e) => setModel(e.target.value)}
                >
                  {!selected && <option value="">No available models</option>}
                  {health?.models.map((m) => (
                    <option
                      key={m.model_id}
                      value={m.model_id}
                      disabled={!m.available}
                    >
                      {m.label}
                    </option>
                  ))}
                </select>
              </label>
              <Slider
                label="Temperature"
                value={temp}
                min={0.05}
                max={1.5}
                step={0.05}
                change={setTemp}
              />
              <Slider
                label="Top-p"
                value={top}
                min={0.1}
                max={1}
                step={0.01}
                change={setTop}
              />
              <Slider
                label="Max tokens"
                value={tokens}
                min={16}
                max={256}
                step={1}
                change={setTokens}
              />
              <label>
                Intent &lt;INTENT&gt;
                <input
                  value={intent}
                  onChange={(e) => setIntent(e.target.value)}
                />
              </label>
              <label>
                Custom facts &lt;FACTS&gt;
                <textarea
                  value={facts}
                  onChange={(e) => setFacts(e.target.value)}
                />
              </label>
              {health?.local_facts_enabled && (
                <label>
                  <input
                    type="checkbox"
                    checked={local}
                    onChange={(e) => setLocal(e.target.checked)}
                  />{" "}
                  Use server local profile &lt;FACTS&gt;
                </label>
              )}
              <button
                onClick={() => {
                  setHistory([]);
                  setDraft("");
                  setChips([]);
                  setError("");
                }}
              >
                Clear Chat
              </button>
            </fieldset>
          </aside>
        )}
        <section className="panel">
          <div className="bar">
            <h2>Conversation</h2>
            <span>{compare ? "Compare all models" : selected || model}</span>
          </div>
          <div className="transcript" aria-live="polite">
            {!history.length && !pending && (
              <>
                <h3>Start a conversation</h3>
                <p>Choose a prompt or compose your own turn in Spanish.</p>
                <div className="prompts">
                  {prompts.map((p) => (
                    <button
                      key={p}
                      disabled={chips.length === 4}
                      onClick={() => setDraft(p)}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </>
            )}
            {history.map(({ contact, replies, chosen }, i) => (
              <article key={i}>
                {contact.bubbles.map((b, k) => (
                  <p className="contact" key={k}>
                    {b}
                  </p>
                ))}
                <div className={replies.length > 1 ? "comparison" : ""}>
                  {replies.map((r) => (
                    <section className="reply" key={r.model_id}>
                      {r.reply_bubbles.map((b, k) => (
                        <p className="writer" key={k}>
                          {b}
                        </p>
                      ))}
                      <small>
                        {r.model_id} · {r.reply_bubbles.length} bubbles ·{" "}
                        {r.tokens} tokens · {r.stop} · {r.latency_ms} ms
                      </small>
                      {replies.length > 1 && i === history.length - 1 && (
                        <button
                          disabled={!!pending}
                          aria-pressed={chosen === r.model_id}
                          onClick={() =>
                            setHistory(
                              history.map((x, j) =>
                                j === i ? { ...x, chosen: r.model_id } : x,
                              ),
                            )
                          }
                        >
                          {chosen === r.model_id
                            ? "Selected for next turn"
                            : "Use for next turn"}
                        </button>
                      )}
                    </section>
                  ))}
                </div>
              </article>
            ))}
            {pending && (
              <>
                {pending.bubbles.map((b, i) => (
                  <p key={i} className="contact">
                    {b}
                  </p>
                ))}
                <p className="writer animate-pulse">Typing…</p>
              </>
            )}
            <div ref={bottom} />
          </div>
          <fieldset className="composer" disabled={!!pending}>
            <div className="flex flex-wrap gap-2">
              {chips.map((b, i) => (
                <button
                  key={i}
                  aria-label={"Remove bubble " + (i + 1)}
                  onClick={() => setChips(chips.filter((_, j) => i !== j))}
                >
                  {b} ×
                </button>
              ))}
            </div>
            <label>
              Contact turn
              <textarea
                value={draft}
                disabled={chips.length === 4}
                placeholder="Write a message in Spanish…"
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    if (e.shiftKey) add();
                    else void send();
                  }
                }}
              />
            </label>
            <div className="actions">
              <button
                disabled={!draft.trim() || chips.length === 4}
                onClick={add}
              >
                Add bubble
              </button>
              <button
                className="primary"
                disabled={!selected || (!chips.length && !draft.trim())}
                onClick={send}
              >
                Send Turn →
              </button>
            </div>
            {error && <p role="alert">{error}</p>}
          </fieldset>
        </section>
      </div>
    </main>
  );
}
