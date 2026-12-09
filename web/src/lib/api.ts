import type {
  ChatRequest,
  ChatResponse,
  CompareRequest,
  CompareResponse,
  HealthResponse,
  SessionResponse,
} from "@/types/api";

const STORAGE_URL_KEY = "replyApi";
const STORAGE_TOKEN_KEY = "replyApiToken";

type StoredTokenRecord = {
  origin: string;
  token: string;
};

export class UnauthorizedError extends Error {
  readonly status = 401;
  readonly source: "proxy" | "backend";

  constructor(
    message = "Session locked or unauthorized.",
    source: "proxy" | "backend" = "proxy",
  ) {
    super(message);
    this.name = "UnauthorizedError";
    this.source = source;
  }
}

export function normalizeBase(value: string): string {
  const trimmed = value.trim();
  if (!trimmed) return "";
  const url = new URL(trimmed);
  if (
    !["http:", "https:"].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash
  ) {
    throw new Error(
      "Enter an HTTP or HTTPS endpoint without credentials, query, or fragment.",
    );
  }
  return url.href.replace(/\/+$/, "");
}

function getOrigin(base: string): string {
  try {
    return new URL(base).origin;
  } catch {
    return "";
  }
}

export function clearPendingQueryParam(): void {
  if (typeof window === "undefined") return;
  try {
    const current = new URL(window.location.href);
    if (current.searchParams.has("api")) {
      current.searchParams.delete("api");
      window.history.replaceState(null, "", current.toString());
    }
  } catch {}
}

export function readPendingQueryApiBase(): { url: string; error: string } {
  if (typeof window === "undefined") return { url: "", error: "" };
  const query = new URLSearchParams(window.location.search).get("api");
  if (!query || !query.trim()) return { url: "", error: "" };
  try {
    return { url: normalizeBase(query), error: "" };
  } catch (err) {
    return {
      url: "",
      error:
        err instanceof Error
          ? err.message
          : "Invalid endpoint in ?api= parameter.",
    };
  }
}

export function resolveCustomApiBase(): string {
  if (typeof window === "undefined") return "";
  let saved = "";
  try {
    saved = localStorage.getItem(STORAGE_URL_KEY) || "";
  } catch {
    saved = "";
  }
  const candidate = saved.trim();
  if (!candidate) return "";
  try {
    return normalizeBase(candidate);
  } catch {
    return "";
  }
}

export function resolveCustomApiToken(base: string): string {
  if (typeof window === "undefined") return "";
  const expectedOrigin = getOrigin(base.trim());
  if (!expectedOrigin) return "";
  try {
    const raw = sessionStorage.getItem(STORAGE_TOKEN_KEY);
    if (!raw) return "";
    const parsed = JSON.parse(raw) as Partial<StoredTokenRecord>;
    if (
      parsed &&
      typeof parsed.origin === "string" &&
      parsed.origin === expectedOrigin &&
      typeof parsed.token === "string"
    ) {
      return parsed.token.trim();
    }
    return "";
  } catch {
    return "";
  }
}

export function resolveApiBase(): string {
  return resolveCustomApiBase();
}

export function saveCustomEndpoint(
  url: string,
  token = "",
): { base: string; token: string } {
  const base = normalizeBase(url);
  const cleanToken = token.trim();
  if (typeof window !== "undefined") {
    try {
      if (base) localStorage.setItem(STORAGE_URL_KEY, base);
      else localStorage.removeItem(STORAGE_URL_KEY);
    } catch {}
    try {
      const origin = base ? getOrigin(base) : "";
      if (origin && cleanToken) {
        const record: StoredTokenRecord = { origin, token: cleanToken };
        sessionStorage.setItem(STORAGE_TOKEN_KEY, JSON.stringify(record));
      } else {
        sessionStorage.removeItem(STORAGE_TOKEN_KEY);
      }
    } catch {}
    clearPendingQueryParam();
  }
  return { base, token: base ? cleanToken : "" };
}

export function clearCustomEndpoint(): void {
  if (typeof window === "undefined") return;
  try {
    localStorage.removeItem(STORAGE_URL_KEY);
  } catch {}
  try {
    sessionStorage.removeItem(STORAGE_TOKEN_KEY);
  } catch {}
  clearPendingQueryParam();
}

function extractErrorMessage(data: unknown, status: number): string {
  if (data && typeof data === "object") {
    const record = data as Record<string, unknown>;
    if (typeof record.detail === "string" && record.detail.trim()) {
      return record.detail;
    }
    if (typeof record.error === "string" && record.error.trim()) {
      return record.error;
    }
  }
  return `API request failed (HTTP ${status}). Check the endpoint.`;
}

async function requestInference<T>(
  customBase: string,
  route: string,
  body?: unknown,
  customToken?: string,
): Promise<T> {
  const cleanBase = customBase.trim().replace(/\/+$/, "");
  const target = cleanBase
    ? `${cleanBase}/api/${route}`
    : `/api/proxy/${route === "health" ? "health-check" : route}`;

  const headers: Record<string, string> = {};
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    if (cleanBase && customToken?.trim()) {
      const boundToken = resolveCustomApiToken(cleanBase);
      if (boundToken && boundToken === customToken.trim()) {
        headers["X-API-Key"] = boundToken;
      }
    }
  }

  const init: RequestInit =
    body === undefined
      ? {
          cache: "no-store",
          credentials: cleanBase ? "omit" : "same-origin",
          headers,
          signal: AbortSignal.timeout(52_000),
        }
      : {
          method: "POST",
          credentials: cleanBase ? "omit" : "same-origin",
          headers,
          body: JSON.stringify(body),
          signal: AbortSignal.timeout(60_000),
        };

  let response: Response;
  try {
    response = await fetch(target, init);
  } catch (err) {
    if (
      body !== undefined &&
      (err instanceof DOMException || err instanceof Error) &&
      (err.name === "TimeoutError" || err.name === "AbortError")
    ) {
      throw new Error(
        "Request timed out while waiting for the inference backend. Your draft is preserved — try sending again.",
      );
    }
    throw err;
  }
  const data = await response.json().catch(() => null);
  if (response.status === 401) {
    const authSource: "proxy" | "backend" =
      !cleanBase && response.headers.get("x-auth-source") === "proxy"
        ? "proxy"
        : "backend";
    throw new UnauthorizedError(
      extractErrorMessage(data, response.status),
      authSource,
    );
  }
  if (!response.ok || !data) {
    throw new Error(extractErrorMessage(data, response.status));
  }
  return data as T;
}

export async function fetchSession(): Promise<SessionResponse> {
  const response = await fetch("/api/auth/session", {
    cache: "no-store",
    credentials: "same-origin",
  });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(extractErrorMessage(data, response.status));
  }
  return data as SessionResponse;
}

export async function postLogin(
  password: string,
): Promise<{ ok: boolean; protected: boolean; authenticated: boolean }> {
  const response = await fetch("/api/auth/login", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password }),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(extractErrorMessage(data, response.status));
  }
  return data as { ok: boolean; protected: boolean; authenticated: boolean };
}

export async function postLogout(): Promise<{ ok: boolean }> {
  const response = await fetch("/api/auth/logout", {
    method: "POST",
    credentials: "same-origin",
  });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(extractErrorMessage(data, response.status));
  }
  return data as { ok: boolean };
}

export const fetchHealth = (customBase: string) =>
  requestInference<HealthResponse>(customBase, "health");

export const postChat = (
  customBase: string,
  req: Omit<ChatRequest, "model_id"> & { model_id?: string },
  customToken?: string,
) => requestInference<ChatResponse>(customBase, "chat", req, customToken);

export const postCompare = (
  customBase: string,
  req: CompareRequest,
  customToken?: string,
) => requestInference<CompareResponse>(customBase, "compare", req, customToken);
