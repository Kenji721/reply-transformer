"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import type { HealthResponse, SessionResponse } from "@/types/api";
import {
  UnauthorizedError,
  clearCustomEndpoint,
  clearPendingQueryParam,
  fetchHealth,
  fetchSession,
  readPendingQueryApiBase,
  resolveCustomApiBase,
  resolveCustomApiToken,
  saveCustomEndpoint,
} from "@/lib/api";
import { LinkIcon, RefreshIcon, XIcon } from "@/components/Icons";

type ConnectionContextValue = {
  base: string;
  token: string;
  isProxy: boolean;
  health: HealthResponse | null;
  healthStatus: "connecting" | "connected" | "offline";
  session: SessionResponse | null;
  configure: () => void;
  refreshSession: () => Promise<void>;
  onUnauthorized: (source?: "proxy" | "backend") => void;
};

const Connection = createContext<ConnectionContextValue>({
  base: "",
  token: "",
  isProxy: true,
  health: null,
  healthStatus: "connecting",
  session: null,
  configure: () => {},
  refreshSession: async () => {},
  onUnauthorized: () => {},
});

export const useConnection = () => useContext(Connection);

export default function Navbar({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [sessionError, setSessionError] = useState("");
  const [customBase, setCustomBase] = useState<string>("");
  const [customToken, setCustomToken] = useState<string>("");
  const [storageReady, setStorageReady] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthStatus, setHealthStatus] =
    useState<ConnectionContextValue["healthStatus"]>("connecting");
  const [healthCheckVersion, setHealthCheckVersion] = useState(0);

  const [pendingQuery, setPendingQuery] = useState<{
    url: string;
    error: string;
  } | null>(null);
  const [pendingNotice, setPendingNotice] = useState("");
  const [draftUrl, setDraftUrl] = useState("");
  const [draftToken, setDraftToken] = useState("");
  const [modalError, setModalError] = useState("");
  const dialogRef = useRef<HTMLDialogElement>(null);

  const refreshSession = useCallback(async () => {
    setSessionError("");
    try {
      const next = await fetchSession();
      setSession(next);
    } catch (err) {
      setSession(null);
      setSessionError(
        err instanceof Error
          ? err.message
          : "Could not verify session status. Please retry.",
      );
    }
  }, []);

  const handleUnauthorized = useCallback(
    (source: "proxy" | "backend" = "proxy") => {
      if (source === "proxy") {
        setHealth(null);
        setHealthStatus("connecting");
        void refreshSession();
      }
    },
    [refreshSession],
  );

  useEffect(() => {
    const initialBase = resolveCustomApiBase();
    const initialToken = resolveCustomApiToken(initialBase);
    setCustomBase(initialBase);
    setCustomToken(initialToken);
    const pending = readPendingQueryApiBase();
    if (pending.url || pending.error) {
      setPendingQuery(pending);
    }
    setStorageReady(true);
    void refreshSession();
  }, [refreshSession]);

  const canPollHealth =
    storageReady &&
    session !== null &&
    (!session.protected || session.authenticated);

  useEffect(() => {
    if (!canPollHealth || !pendingQuery) return;
    const { url, error } = pendingQuery;
    setPendingQuery(null);
    if (url && url === customBase && !error) {
      clearPendingQueryParam();
      return;
    }
    setDraftUrl(url || customBase);
    setDraftToken(url ? resolveCustomApiToken(url) : customToken);
    setModalError(error);
    setPendingNotice(
      url
        ? "Confirm switching to the endpoint supplied in this link. Saved keys are origin-bound and do not transfer automatically."
        : "",
    );
    dialogRef.current?.showModal();
  }, [canPollHealth, customBase, customToken, pendingQuery]);

  useEffect(() => {
    if (!canPollHealth) return;
    let active = true;
    setHealthStatus("connecting");

    async function checkHealth() {
      if (!active) return;
      try {
        const data = await fetchHealth(customBase);
        if (!active) return;
        const valid =
          data.status === "ok" &&
          typeof data.device === "string" &&
          data.device.trim().length > 0 &&
          Array.isArray(data.models) &&
          data.models.every(
            (model) =>
              model &&
              typeof model.model_id === "string" &&
              typeof model.label === "string" &&
              typeof model.available === "boolean" &&
              (model.stage === undefined || typeof model.stage === "string"),
          );
        setHealth(valid ? data : null);
        setHealthStatus(valid ? "connected" : "offline");
      } catch (err) {
        if (!active) return;
        if (err instanceof UnauthorizedError) {
          handleUnauthorized(err.source);
        }
        setHealth(null);
        setHealthStatus("offline");
      }
    }

    // Health checks wake the GPU. Never poll a serverless inference endpoint.
    void checkHealth();
    return () => {
      active = false;
    };
  }, [canPollHealth, customBase, customToken, handleUnauthorized, healthCheckVersion]);

  function configure() {
    setDraftUrl(customBase);
    setDraftToken(customToken);
    setModalError("");
    setPendingNotice("");
    dialogRef.current?.showModal();
  }

  function closeModal() {
    clearPendingQueryParam();
    setPendingNotice("");
    dialogRef.current?.close();
  }

  function handleSave(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    try {
      const saved = saveCustomEndpoint(draftUrl, draftToken);
      if (saved.base !== customBase || saved.token !== customToken) {
        setHealth(null);
        setHealthStatus("connecting");
      }
      setCustomBase(saved.base);
      setCustomToken(saved.token);
      setModalError("");
      setPendingNotice("");
      dialogRef.current?.close();
    } catch (err) {
      setModalError(
        err instanceof Error ? err.message : "Invalid endpoint URL.",
      );
    }
  }

  function handleUseDefaultProxy() {
    clearCustomEndpoint();
    if (customBase || customToken) {
      setHealth(null);
      setHealthStatus("connecting");
    }
    setCustomBase("");
    setCustomToken("");
    setDraftUrl("");
    setDraftToken("");
    setModalError("");
    setPendingNotice("");
    dialogRef.current?.close();
  }

  if (session === null) {
    return (
      <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--ink)] flex items-center justify-center p-6">
        {sessionError ? (
          <div className="max-w-sm w-full rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 text-center space-y-4 shadow-sm">
            <p className="font-serif text-xl font-medium text-[var(--ink)]">
              Session check unavailable
            </p>
            <p
              role="alert"
              className="rounded-xl border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3 py-2 text-xs text-[var(--danger-ink)]"
            >
              {sessionError}
            </p>
            <button
              type="button"
              onClick={() => void refreshSession()}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-[var(--olive)] hover:bg-[var(--olive-deep)] px-4 py-2 text-xs font-medium text-white transition cursor-pointer"
            >
              <RefreshIcon className="w-3.5 h-3.5" />
              <span>Retry session check</span>
            </button>
          </div>
        ) : (
          <div className="inline-flex items-center gap-2.5 rounded-full border border-[var(--border)] bg-[var(--bg-surface)] px-4 py-2 text-xs font-medium text-[var(--ink-muted)] shadow-xs">
            <span className="w-2 h-2 rounded-full bg-[var(--olive)] animate-pulse" />
            <span>Checking session…</span>
          </div>
        )}
      </div>
    );
  }

  const isPlayground = pathname === "/";
  const isArchitecture = pathname.startsWith("/architecture");
  const isTraining = pathname.startsWith("/training");
  const isBenchmarks = pathname.startsWith("/benchmarks");

  return (
    <Connection.Provider
      value={{
        base: customBase,
        token: customToken,
        isProxy: !customBase,
        health,
        healthStatus,
        session,
        configure,
        refreshSession,
        onUnauthorized: handleUnauthorized,
      }}
    >
      <header className="sticky top-0 z-40 border-b border-[var(--border)] bg-white/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-3">
          <Link
            href="/"
            className="flex items-center gap-2.5 min-w-0 group focus:outline-none"
          >
            <span className="inline-flex items-center justify-center w-8 h-8 rounded-lg bg-[var(--olive)] text-white font-serif text-sm font-medium tracking-tight shrink-0 group-hover:bg-[var(--olive-deep)] transition">
              RT
            </span>
            <span className="font-serif text-lg sm:text-xl font-medium tracking-tight text-[var(--ink)] truncate">
              Reply Transformer
            </span>
            <span className="hidden sm:inline-flex items-center rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] px-2 py-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
              176.2M
            </span>
          </Link>

          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-1 rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] p-1"
          >
            <Link
              href="/"
              aria-current={isPlayground ? "page" : undefined}
              className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition ${
                isPlayground
                  ? "bg-[var(--olive)] text-white shadow-xs"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              Playground
            </Link>
            <Link
              href="/architecture"
              aria-current={isArchitecture ? "page" : undefined}
              className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition ${
                isArchitecture
                  ? "bg-[var(--olive)] text-white shadow-xs"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              Architecture
            </Link>
            <Link
              href="/training"
              aria-current={isTraining ? "page" : undefined}
              className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition ${
                isTraining
                  ? "bg-[var(--olive)] text-white shadow-xs"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              Training
            </Link>
            <Link
              href="/benchmarks"
              aria-current={isBenchmarks ? "page" : undefined}
              className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition ${
                isBenchmarks
                  ? "bg-[var(--olive)] text-white shadow-xs"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              Benchmarks
            </Link>
            {customBase && (
              <a
                href={`${customBase}/docs`}
                target="_blank"
                rel="noreferrer"
                className="px-3 py-1.5 rounded-full text-xs font-medium text-[var(--ink-muted)] hover:text-[var(--ink)] transition"
              >
                API Docs ↗
              </a>
            )}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setHealthCheckVersion((version) => version + 1)}
              disabled={healthStatus === "connecting"}
              title="Last connection check. Click to check again (may wake the GPU)."
              aria-label="Check inference backend connection"
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium cursor-pointer disabled:cursor-wait ${
                healthStatus === "connected"
                  ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)] text-[var(--olive-ink)]"
                  : "border-[var(--amber-border)] bg-[var(--amber-bg)] text-[var(--amber-ink)]"
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  healthStatus === "connected"
                    ? "bg-[var(--olive)]"
                    : "bg-[var(--amber-ink)]"
                }`}
              />
              <span className="hidden sm:inline">
                {healthStatus === "connected" && health
                  ? `Last check OK · ${health.device.toUpperCase()}`
                  : healthStatus === "connecting"
                    ? "Warming GPU…"
                    : "Server Offline"}
              </span>
              <span className="sm:hidden">
                {healthStatus === "connected" && health
                  ? health.device.toUpperCase()
                  : healthStatus === "connecting"
                    ? "Warming GPU…"
                    : "Offline"}
              </span>
              <RefreshIcon className="w-3 h-3" />
            </button>

            <button
              type="button"
              onClick={configure}
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--olive-border)] hover:bg-[var(--bg-olive-wash)]/40 px-3 py-1.5 text-xs font-medium text-[var(--ink)] transition cursor-pointer"
            >
              <LinkIcon className="w-3.5 h-3.5 text-[var(--olive)]" />
              <span>Endpoint</span>
            </button>
          </div>
        </div>

        <div className="md:hidden border-t border-[var(--border)] bg-[var(--bg-canvas)]/80 px-4 py-2 flex items-center gap-1.5 overflow-x-auto">
          <Link
            href="/"
            aria-current={isPlayground ? "page" : undefined}
            className={`px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap transition ${
              isPlayground
                ? "bg-[var(--olive)] text-white"
                : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
            }`}
          >
            Playground
          </Link>
          <Link
            href="/architecture"
            aria-current={isArchitecture ? "page" : undefined}
            className={`px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap transition ${
              isArchitecture
                ? "bg-[var(--olive)] text-white"
                : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
            }`}
          >
            Architecture
          </Link>
          <Link
            href="/training"
            aria-current={isTraining ? "page" : undefined}
            className={`px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap transition ${
              isTraining
                ? "bg-[var(--olive)] text-white"
                : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
            }`}
          >
            Training
          </Link>
          <Link
            href="/benchmarks"
            aria-current={isBenchmarks ? "page" : undefined}
            className={`px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap transition ${
              isBenchmarks
                ? "bg-[var(--olive)] text-white"
                : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
            }`}
          >
            Benchmarks
          </Link>
          {customBase && (
            <a
              href={`${customBase}/docs`}
              target="_blank"
              rel="noreferrer"
              className="px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              API Docs ↗
            </a>
          )}
        </div>
      </header>

      <dialog ref={dialogRef} onClose={clearPendingQueryParam} className="rt-dialog">
        <form onSubmit={handleSave} className="p-6 space-y-4">
          <div className="flex items-start justify-between gap-4">
            <div>
              <p className="font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]">
                Inference Connection
              </p>
              <h2 className="mt-1 font-serif text-2xl font-medium text-[var(--ink)]">
                API Endpoint
              </h2>
            </div>
            <button
              type="button"
              onClick={closeModal}
              aria-label="Close modal"
              className="rounded-lg p-1.5 text-[var(--ink-subtle)] hover:text-[var(--ink)] hover:bg-[var(--bg-recessed)] transition cursor-pointer"
            >
              <XIcon className="w-4 h-4" />
            </button>
          </div>

          {pendingNotice && (
            <p className="rounded-xl border border-[var(--amber-border)] bg-[var(--amber-bg)] px-3 py-2.5 text-xs leading-relaxed text-[var(--amber-ink)]">
              {pendingNotice}
            </p>
          )}

          <p className="text-xs leading-relaxed text-[var(--ink-muted)] rounded-xl border border-[var(--border)] bg-[var(--bg-recessed)]/60 p-3">
            By default, requests route securely through the Vercel Server Proxy (
            <code className="font-mono text-[var(--olive-ink)]">/api/proxy</code>
            ). Set a custom URL only for a direct local server or Cloudflare
            Tunnel.
          </p>

          <div>
            <label
              htmlFor="rt-endpoint-url"
              className="block text-xs font-medium text-[var(--ink)] mb-1.5"
            >
              Custom Server URL
            </label>
            <input
              id="rt-endpoint-url"
              type="url"
              value={draftUrl}
              onChange={(e) => setDraftUrl(e.target.value)}
              placeholder="http://127.0.0.1:8080"
              className="w-full rounded-xl border border-[var(--border-strong)] bg-[var(--bg-canvas)]/50 px-3 py-2 text-sm text-[var(--ink)] placeholder:text-[var(--ink-subtle)] focus:outline-none focus:border-[var(--olive)] focus:ring-2 focus:ring-[var(--olive)]/20"
            />
          </div>

          <div>
            <label
              htmlFor="rt-endpoint-token"
              className="block text-xs font-medium text-[var(--ink)] mb-1.5"
            >
              X-API-Key{" "}
              <span className="font-normal text-[var(--ink-subtle)]">
                (optional · origin-bound in sessionStorage)
              </span>
            </label>
            <input
              id="rt-endpoint-token"
              type="password"
              value={draftToken}
              onChange={(e) => setDraftToken(e.target.value)}
              placeholder="Leave blank unless backend enforces X-API-Key"
              className="w-full rounded-xl border border-[var(--border-strong)] bg-[var(--bg-canvas)]/50 px-3 py-2 text-sm text-[var(--ink)] placeholder:text-[var(--ink-subtle)] focus:outline-none focus:border-[var(--olive)] focus:ring-2 focus:ring-[var(--olive)]/20"
            />
          </div>

          {modalError && (
            <p
              role="alert"
              className="rounded-xl border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3 py-2 text-xs text-[var(--danger-ink)]"
            >
              {modalError}
            </p>
          )}

          <div className="pt-2 flex flex-wrap items-center justify-end gap-2">
            <button
              type="button"
              onClick={closeModal}
              className="rounded-xl border border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] px-3.5 py-2 text-xs font-medium text-[var(--ink-muted)] hover:text-[var(--ink)] transition cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={handleUseDefaultProxy}
              className="rounded-xl border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] hover:bg-[var(--olive-border)]/50 px-3.5 py-2 text-xs font-medium text-[var(--olive-ink)] transition cursor-pointer"
            >
              Use Default Proxy
            </button>
            <button
              type="submit"
              className="rounded-xl bg-[var(--olive)] hover:bg-[var(--olive-deep)] px-4 py-2 text-xs font-medium text-white shadow-xs transition cursor-pointer"
            >
              Save
            </button>
          </div>
        </form>
      </dialog>

      <div key={`${customBase}|${session.authenticated ? "auth" : "anon"}`}>
        {children}
      </div>
    </Connection.Provider>
  );
}
