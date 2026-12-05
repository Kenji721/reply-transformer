"use client";
import Link from "next/link";
import { createContext, useContext, useEffect, useRef, useState } from "react";
import type { HealthResponse } from "@/types/api";
import { fetchHealth, normalizeBase, resolveApiBase } from "@/lib/api";

const Connection = createContext<{
  base: string;
  health: HealthResponse | null;
  configure: () => void;
}>({ base: "", health: null, configure: () => {} });
export const useConnection = () => useContext(Connection);
export default function Navbar({ children }: { children: React.ReactNode }) {
  const [base, setBase] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    try {
      setBase(resolveApiBase());
    } catch {
      setError("Invalid endpoint in configuration.");
    }
  }, []);
  useEffect(() => {
    if (base === null) return;
    let active = true;
    async function poll() {
      try {
        const data = await fetchHealth(base!);
        if (active)
          setHealth(
            data.status === "ok" && Array.isArray(data.models) ? data : null,
          );
      } catch {
        if (active) setHealth(null);
      }
    }
    void poll();
    const timer = setInterval(poll, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [base]);
  function configure() {
    setDraft(base || "");
    dialog.current?.showModal();
  }
  function save(reset: boolean) {
    try {
      const value = reset ? "" : normalizeBase(draft.trim());
      if (value) localStorage.setItem("replyApi", value);
      else localStorage.removeItem("replyApi");
      const url = new URL(location.href);
      url.searchParams.delete("api");
      history.replaceState(null, "", url);
      const next = resolveApiBase();
      if (next !== base) setHealth(null);
      setBase(next);
      setError("");
      dialog.current?.close();
    } catch (e) {
      setError(String(e));
    }
  }
  return (
    <Connection.Provider value={{ base: base || "", health, configure }}>
      <header>
        <nav>
          <strong>Reply Transformer</strong>
          <Link href="/">Chat Playground</Link>
          <Link href="/architecture">Architecture &amp; Data</Link>
          {base && <a href={base + "/docs"}>API Docs ↗</a>}
          <span className="pill">
            {health ? "Connected · " + health.device.toUpperCase() : "Offline"}
          </span>
          <button onClick={configure}>API Endpoint</button>
        </nav>
      </header>
      <dialog ref={dialog}>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            save(false);
          }}
        >
          <h2>API endpoint</h2>
          <label>
            Server URL
            <input
              type="url"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
            />
          </label>
          {error && <p role="alert">{error}</p>}
          <div className="flex gap-2">
            <button>Save</button>
            <button type="button" onClick={() => save(true)}>
              Reset
            </button>
            <button type="button" onClick={() => dialog.current?.close()}>
              Cancel
            </button>
          </div>
        </form>
      </dialog>
      <div key={base}>{children}</div>
    </Connection.Provider>
  );
}
