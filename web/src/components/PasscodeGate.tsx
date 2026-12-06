"use client";

import { useState } from "react";
import { postLogin } from "@/lib/api";
import { EyeIcon, EyeOffIcon, LockIcon, UnlockIcon } from "@/components/Icons";

type PasscodeGateProps = {
  onAuthenticated: () => void | Promise<void>;
};

export default function PasscodeGate({ onAuthenticated }: PasscodeGateProps) {
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!password.trim() || loading) return;
    setLoading(true);
    setError("");
    try {
      const result = await postLogin(password);
      if (result.authenticated) {
        setPassword("");
        await onAuthenticated();
      } else {
        setError("Passcode verification failed. Please try again.");
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to verify passcode. Please check and retry.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--ink)] flex items-center justify-center p-4 sm:p-8">
      <div className="w-full max-w-lg rounded-[26px] border border-[var(--border)] bg-[var(--bg-recessed)]/55 p-3 sm:p-4 shadow-sm">
        <div className="rounded-[20px] border border-[var(--border-strong)]/70 bg-[var(--bg-surface)] px-6 py-8 sm:px-10 sm:py-10 shadow-xs">
          <div className="flex flex-col items-center text-center">
            <div className="inline-flex items-center justify-center w-12 h-12 rounded-xl bg-[var(--olive)] text-white font-serif text-xl font-medium tracking-tight shadow-xs">
              RT
            </div>

            <p className="mt-5 font-mono text-[11px] uppercase tracking-[0.18em] text-[var(--ink-subtle)]">
              Research Playground · Access Gate
            </p>

            <h1 className="mt-2 font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[var(--ink)]">
              Reply Transformer
            </h1>

            <p className="mt-3 text-sm leading-relaxed text-[var(--ink-muted)] max-w-sm">
              Passcode-protected demonstration access for our{" "}
              <span className="font-mono text-xs text-[var(--olive-ink)] bg-[var(--bg-olive-wash)] border border-[var(--olive-border)] px-1.5 py-0.5 rounded">
                176.2M
              </span>{" "}
              Spanish conversational decoder trained from scratch.
            </p>
          </div>

          <form onSubmit={handleSubmit} className="mt-8 space-y-4">
            <div>
              <label
                htmlFor="rt-passcode"
                className="block text-xs font-medium uppercase tracking-[0.12em] text-[var(--ink-muted)] mb-2"
              >
                Passcode
              </label>
              <div className="relative">
                <span className="pointer-events-none absolute inset-y-0 left-3.5 flex items-center text-[var(--ink-subtle)]">
                  <LockIcon className="w-4 h-4" />
                </span>
                <input
                  id="rt-passcode"
                  type={showPassword ? "text" : "password"}
                  autoFocus
                  autoComplete="current-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  disabled={loading}
                  placeholder="Enter demonstration passcode"
                  className="w-full rounded-xl border border-[var(--border-strong)] bg-[var(--bg-canvas)]/60 pl-10 pr-11 py-3 text-sm text-[var(--ink)] placeholder:text-[var(--ink-subtle)] focus:outline-none focus:border-[var(--olive)] focus:ring-2 focus:ring-[var(--olive)]/20 transition"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? "Hide passcode" : "Show passcode"}
                  className="absolute inset-y-0 right-2 flex items-center px-2 text-[var(--ink-subtle)] hover:text-[var(--ink)] transition cursor-pointer"
                >
                  {showPassword ? (
                    <EyeOffIcon className="w-4 h-4" />
                  ) : (
                    <EyeIcon className="w-4 h-4" />
                  )}
                </button>
              </div>
            </div>

            {error && (
              <div
                role="alert"
                className="rounded-xl border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--danger-ink)]"
              >
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading || !password.trim()}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-[var(--olive)] hover:bg-[var(--olive-deep)] disabled:opacity-50 disabled:cursor-not-allowed px-4 py-3 text-sm font-medium text-white shadow-xs transition cursor-pointer"
            >
              <UnlockIcon className="w-4 h-4" />
              <span>{loading ? "Verifying passcode…" : "Unlock Playground"}</span>
            </button>
          </form>

          <p className="mt-6 pt-5 border-t border-[var(--border)] text-center text-xs text-[var(--ink-subtle)] leading-relaxed">
            Authenticated via HttpOnly session cookie. All inference proxies
            stay server-side when configured.
          </p>
        </div>
      </div>
    </div>
  );
}
