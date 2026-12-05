import type {
  ChatRequest,
  ChatResponse,
  CompareRequest,
  CompareResponse,
  HealthResponse,
} from "@/types/api";

export function normalizeBase(value: string) {
  if (!value) return "";
  const url = new URL(value);
  if (
    !["http:", "https:"].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash
  )
    throw new Error(
      "Enter an HTTP or HTTPS endpoint without credentials, query or fragment.",
    );
  return url.href.replace(/\/+$/, "");
}

export function resolveApiBase() {
  const configured = process.env.NEXT_PUBLIC_API_URL || "";
  if (typeof window === "undefined") return configured;
  const query = new URLSearchParams(location.search).get("api");
  let saved = "";
  try {
    saved = localStorage.getItem("replyApi") || "";
  } catch {}
  return normalizeBase(
    query ||
      saved ||
      configured ||
      (["localhost", "127.0.0.1"].includes(location.hostname)
        ? "http://127.0.0.1:8080"
        : ""),
  );
}

async function request<T>(
  base: string,
  route: string,
  body?: unknown,
): Promise<T> {
  const response = await fetch(
    base + "/api/" + route,
    body === undefined
      ? { cache: "no-store", signal: AbortSignal.timeout(8000) }
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const data = await response.json().catch(() => null);
  if (!response.ok || !data)
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : data?.error ||
            "API request failed (HTTP " +
              response.status +
              "). Check the endpoint.",
    );
  return data;
}
export const fetchHealth = (base: string) =>
  request<HealthResponse>(base, "health");
export const postChat = (base: string, req: ChatRequest) =>
  request<ChatResponse>(base, "chat", req);
export const postCompare = (base: string, req: CompareRequest) =>
  request<CompareResponse>(base, "compare", req);
