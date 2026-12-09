import { NextRequest, NextResponse } from "next/server";
import {
  getBackendBaseUrl,
  getBackendToken,
  isAuthenticatedRequest,
} from "@/lib/auth";

export const dynamic = "force-dynamic";
export const maxDuration = 60;

type RouteContext = {
  params: Promise<{ route: string }>;
};

const MAX_PROXY_BODY_BYTES = 65_536;

async function readBoundedText(
  req: NextRequest,
  limitBytes: number,
): Promise<string | null> {
  const contentLength = req.headers.get("content-length")?.trim();
  if (
    contentLength &&
    /^\d+$/.test(contentLength) &&
    Number(contentLength) > limitBytes
  ) {
    return null;
  }
  if (!req.body) return "";
  const reader = req.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      total += value.byteLength;
      if (total > limitBytes) {
        await reader.cancel().catch(() => {});
        return null;
      }
      chunks.push(value);
    }
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return new TextDecoder("utf-8", { fatal: false }).decode(merged);
}

async function forwardRequest(
  req: NextRequest,
  route: string,
  method: "GET" | "POST",
) {
  if (!(await isAuthenticatedRequest())) {
    return NextResponse.json(
      { error: "Passcode required." },
      {
        status: 401,
        headers: {
          "Cache-Control": "no-store",
          "X-Auth-Source": "proxy",
        },
      },
    );
  }

  const backend = getBackendBaseUrl();
  if (!backend) {
    return NextResponse.json(
      { error: "Inference backend is not configured on this deployment." },
      { status: 503, headers: { "Cache-Control": "no-store" } },
    );
  }

  const headers: Record<string, string> = {};
  const token = getBackendToken();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  let body: string | undefined;
  if (method === "POST") {
    const raw = await readBoundedText(req, MAX_PROXY_BODY_BYTES);
    if (raw === null) {
      return NextResponse.json(
        { error: "Request payload too large." },
        { status: 413, headers: { "Cache-Control": "no-store" } },
      );
    }
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object") {
        throw new Error("invalid");
      }
    } catch {
      return NextResponse.json(
        { error: "Invalid JSON payload." },
        { status: 400, headers: { "Cache-Control": "no-store" } },
      );
    }
    headers["Content-Type"] = "application/json";
    body = raw;
  }

  try {
    const upstream = await fetch(`${backend}/api/${route}`, {
      method,
      headers,
      body,
      cache: "no-store",
      redirect: "error",
      signal: AbortSignal.timeout(route === "health" ? 50_000 : 55_000),
    });
    const text = await upstream.text();
    const resHeaders: Record<string, string> = { "Cache-Control": "no-store" };
    if (upstream.status === 401) {
      resHeaders["X-Auth-Source"] = "upstream";
    }
    try {
      const data = JSON.parse(text);
      return NextResponse.json(data, {
        status: upstream.status,
        headers: resHeaders,
      });
    } catch {
      return NextResponse.json(
        { error: `Inference backend returned invalid response (${upstream.status}).` },
        { status: 502, headers: { "Cache-Control": "no-store" } },
      );
    }
  } catch (err) {
    const timedOut =
      err instanceof Error &&
      (err.name === "TimeoutError" || err.name === "AbortError");
    return NextResponse.json(
      {
        error: timedOut
          ? "Inference request timed out (backend may still be warming up)."
          : "Inference server unreachable.",
      },
      { status: timedOut ? 504 : 502, headers: { "Cache-Control": "no-store" } },
    );
  }
}

export async function GET(req: NextRequest, context: RouteContext) {
  const { route } = await context.params;
  if (route === "health") {
    // Old browser bundles poll this path every 15 seconds. Do not wake the GPU.
    console.info("Legacy health poll blocked; refresh the playground.");
    return NextResponse.json(
      { error: "This client is outdated. Refresh the playground to reconnect." },
      { status: 410, headers: { "Cache-Control": "no-store" } },
    );
  }
  if (route !== "health-check") {
    return NextResponse.json(
      { error: "Not found." },
      { status: 404, headers: { "Cache-Control": "no-store" } },
    );
  }
  return forwardRequest(req, "health", "GET");
}

export async function POST(req: NextRequest, context: RouteContext) {
  const { route } = await context.params;
  if (route !== "chat" && route !== "compare") {
    return NextResponse.json(
      { error: "Not found." },
      { status: 404, headers: { "Cache-Control": "no-store" } },
    );
  }
  return forwardRequest(req, route, "POST");
}
