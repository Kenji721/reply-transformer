import { NextResponse } from "next/server";
import {
  getBackendBaseUrl,
  isAuthenticatedRequest,
  isPasswordProtected,
} from "@/lib/auth";

export const dynamic = "force-dynamic";

export async function GET() {
  const protectedMode = isPasswordProtected();
  const authenticated = await isAuthenticatedRequest();
  return NextResponse.json(
    {
      protected: protectedMode,
      authenticated,
      proxyConfigured: Boolean(getBackendBaseUrl()),
    },
    { headers: { "Cache-Control": "no-store" } },
  );
}
