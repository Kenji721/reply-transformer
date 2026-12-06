import crypto from "node:crypto";
import { cookies } from "next/headers";

export const SESSION_COOKIE_NAME = "rt_session";
const SESSION_TTL_SECONDS = 60 * 60 * 24 * 7;

export function getDemoPassword(): string {
  return (process.env.DEMO_PASSWORD || "").trim();
}

export function isPasswordProtected(): boolean {
  return getDemoPassword().length > 0;
}

export function getBackendBaseUrl(): string {
  const raw = (
    process.env.API_BACKEND_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    (process.env.NODE_ENV !== "production" ? "http://127.0.0.1:8080" : "")
  ).trim();
  if (!raw) return "";
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return "";
    if (parsed.username || parsed.password || parsed.search || parsed.hash) return "";
    return parsed.href.replace(/\/+$/, "");
  } catch {
    return "";
  }
}

export function getBackendToken(): string {
  return (process.env.API_BACKEND_TOKEN || "").trim();
}

function sha256Digest(value: string): Buffer {
  return crypto.createHash("sha256").update(value, "utf8").digest();
}

export function verifyPassword(candidate: string): boolean {
  const expected = getDemoPassword();
  if (!expected || typeof candidate !== "string" || !candidate) return false;
  return crypto.timingSafeEqual(sha256Digest(candidate), sha256Digest(expected));
}

let cachedDerivedKey: { password: string; key: Buffer } | null = null;
let warnedMissingSecret = false;

function getSessionSecret(): string | Buffer {
  const explicit = (process.env.DEMO_SESSION_SECRET || "").trim();
  if (explicit) return explicit;
  const password = getDemoPassword();
  if (process.env.NODE_ENV === "production" && !warnedMissingSecret) {
    warnedMissingSecret = true;
    console.warn(
      "[reply-transformer] DEMO_SESSION_SECRET is unset; deriving session key via scrypt from DEMO_PASSWORD. Set an independent DEMO_SESSION_SECRET in Vercel for stronger cookie isolation.",
    );
  }
  if (!cachedDerivedKey || cachedDerivedKey.password !== password) {
    cachedDerivedKey = {
      password,
      key: crypto.scryptSync(password, "reply-transformer-session-v1", 32),
    };
  }
  return cachedDerivedKey.key;
}

export function createSessionToken(nowSeconds: number = Math.floor(Date.now() / 1000)): string {
  const exp = String(nowSeconds + SESSION_TTL_SECONDS);
  const sig = crypto.createHmac("sha256", getSessionSecret()).update(exp).digest("hex");
  return `${exp}.${sig}`;
}

export function verifySessionToken(
  token: string | undefined,
  nowSeconds: number = Math.floor(Date.now() / 1000),
): boolean {
  if (!token || typeof token !== "string") return false;
  const parts = token.split(".");
  if (parts.length !== 2) return false;
  const [expStr, sigHex] = parts;
  if (!/^\d+$/.test(expStr) || !/^[0-9a-f]+$/i.test(sigHex)) return false;
  const exp = Number(expStr);
  if (!Number.isFinite(exp) || exp <= nowSeconds) return false;
  const expectedHex = crypto
    .createHmac("sha256", getSessionSecret())
    .update(expStr)
    .digest("hex");
  const providedBuf = Buffer.from(sigHex.toLowerCase(), "utf8");
  const expectedBuf = Buffer.from(expectedHex, "utf8");
  if (providedBuf.length !== expectedBuf.length) return false;
  return crypto.timingSafeEqual(providedBuf, expectedBuf);
}

export async function isAuthenticatedRequest(): Promise<boolean> {
  if (!isPasswordProtected()) return true;
  const store = await cookies();
  const token = store.get(SESSION_COOKIE_NAME)?.value;
  return verifySessionToken(token);
}
