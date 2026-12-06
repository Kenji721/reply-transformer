import { NextRequest, NextResponse } from "next/server";
import {
  SESSION_COOKIE_NAME,
  createSessionToken,
  isPasswordProtected,
  verifyPassword,
} from "@/lib/auth";

export const dynamic = "force-dynamic";

const WINDOW_MS = 5 * 60 * 1000;
const MAX_FAILURES = 10;
const failuresByIp = new Map<string, number[]>();

function getClientIp(req: NextRequest): string {
  const forwarded = req.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
  if (forwarded) return forwarded;
  return req.headers.get("x-real-ip")?.trim() || "unknown";
}

function isRateLimited(ip: string, now: number): boolean {
  const cutoff = now - WINDOW_MS;
  if (failuresByIp.size > 1024) {
    for (const [key, times] of failuresByIp) {
      if (!times.length || times[times.length - 1] <= cutoff) {
        failuresByIp.delete(key);
      }
    }
  }
  const recent = (failuresByIp.get(ip) || []).filter((ts) => ts > cutoff);
  failuresByIp.set(ip, recent);
  return recent.length >= MAX_FAILURES;
}

function recordFailure(ip: string, now: number): void {
  const cutoff = now - WINDOW_MS;
  const recent = (failuresByIp.get(ip) || []).filter((ts) => ts > cutoff);
  recent.push(now);
  failuresByIp.set(ip, recent);
}

export async function POST(req: NextRequest) {
  const protectedMode = isPasswordProtected();
  if (!protectedMode) {
    return NextResponse.json(
      { ok: true, protected: false, authenticated: true },
      { headers: { "Cache-Control": "no-store" } },
    );
  }

  const body = await req.json().catch(() => null);
  const password = typeof body?.password === "string" ? body.password : "";

  const now = Date.now();
  const ip = getClientIp(req);
  if (isRateLimited(ip, now)) {
    return NextResponse.json(
      { error: "Too many failed attempts. Try again in a few minutes." },
      { status: 429, headers: { "Cache-Control": "no-store" } },
    );
  }

  if (!verifyPassword(password)) {
    recordFailure(ip, now);
    return NextResponse.json(
      { error: "Invalid passcode." },
      { status: 401, headers: { "Cache-Control": "no-store" } },
    );
  }

  failuresByIp.delete(ip);
  const res = NextResponse.json(
    { ok: true, protected: true, authenticated: true },
    { headers: { "Cache-Control": "no-store" } },
  );
  res.cookies.set({
    name: SESSION_COOKIE_NAME,
    value: createSessionToken(),
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: 60 * 60 * 24 * 7,
  });
  return res;
}
