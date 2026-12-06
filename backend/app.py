"""ASGI inference API with optional token auth, per-IP rate limiting, and sanitized logs."""
from collections import deque
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import logging
import os
import threading
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .engine import ReplyEngine, RequestError
from .schemas import ChatRequest, ChatResponse, CompareRequest, CompareResponse, HealthResponse


def env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


class SlidingWindowLimiter:
    """Thread-safe per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.lock = threading.Lock()
        self.buckets: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        if self.max_requests <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self.lock:
            if len(self.buckets) > 1024:
                stale = [ip for ip, dq in self.buckets.items() if not dq or dq[-1] <= cutoff]
                for ip in stale:
                    del self.buckets[ip]
            bucket = self.buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                return False
            bucket.append(now)
            return True


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


def _extract_token(request: Request) -> str:
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def _tokens_match(provided: str, expected: str) -> bool:
    if not provided:
        return False
    return hmac.compare_digest(
        hashlib.sha256(provided.encode("utf-8")).digest(),
        hashlib.sha256(expected.encode("utf-8")).digest(),
    )


def create_app(
    *,
    device: str | None = None,
    use_bf16: bool | None = None,
    allow_local_facts: bool | None = None,
    cors_origins: list[str] | None = None,
    preload: str | None = None,
    api_token: str | None = None,
    rate_limit_per_min: int | None = None,
    weight_dtype: str | None = None,
) -> FastAPI:
    engine = ReplyEngine(
        device=device or os.getenv("REPLY_DEVICE", "auto"),
        use_bf16=not env_flag("REPLY_NO_BF16") if use_bf16 is None else use_bf16,
        allow_local_facts=env_flag("ALLOW_LOCAL_FACTS") if allow_local_facts is None else allow_local_facts,
        weight_dtype=weight_dtype,
    )
    preload = preload or os.getenv("REPLY_PRELOAD")
    if cors_origins is None:
        cors_origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()]
    expected_token = (os.getenv("REPLY_API_TOKEN", "") if api_token is None else api_token).strip()
    limit_raw = os.getenv("REPLY_RATE_LIMIT_PER_MIN", "30") if rate_limit_per_min is None else str(rate_limit_per_min)
    try:
        max_per_min = max(0, int(limit_raw))
    except ValueError:
        max_per_min = 30
    limiter = SlidingWindowLimiter(max_per_min)

    def guard_request(request: Request) -> None:
        if expected_token and not _tokens_match(_extract_token(request), expected_token):
            raise RequestError("unauthorized", 401)
        if not limiter.allow(_client_ip(request)):
            raise RequestError("rate limit exceeded", 429)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if preload:
            try:
                await run_in_threadpool(engine.preload, preload)
            except Exception:
                raise RuntimeError("preload failed") from None
        yield

    app = FastAPI(title="Reply inference API", lifespan=lifespan)
    app.state.engine = engine
    # Default Uvicorn access logs include arbitrary URL/query text.
    logging.getLogger("uvicorn.access").disabled = True

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return JSONResponse({"error": "invalid request"}, status_code=422)

    @app.exception_handler(RequestError)
    async def request_error(request: Request, exc: RequestError):
        return JSONResponse({"error": str(exc)}, status_code=exc.status_code)

    @app.middleware("http")
    async def safe_requests(request: Request, call_next):
        max_body_bytes = 65_536
        path = request.url.path
        method = request.method if request.method in {"GET", "POST", "OPTIONS", "HEAD"} else "OTHER"
        try:
            if request.method == "POST" and path in {"/api/chat", "/api/compare"}:
                guard_request(request)
                content_length = request.headers.get("content-length", "").strip()
                if content_length.isdigit() and int(content_length) > max_body_bytes:
                    raise RequestError("request payload too large", 413)
                raw_body = await request.body()
                if len(raw_body) > max_body_bytes:
                    raise RequestError("request payload too large", 413)
            response = await call_next(request)
        except RequestError as exc:
            response = JSONResponse({"error": str(exc)}, status_code=exc.status_code)
        except Exception:
            response = JSONResponse({"error": "request failed"}, status_code=500)
        response.headers["Cache-Control"] = "no-store"
        log_path = path if path in {"/api/health", "/api/chat", "/api/compare", "/docs", "/openapi.json"} else "/<other>"
        print(json.dumps(dict(method=method, path=log_path, status_code=response.status_code)), flush=True)
        return response

    # Registered after @app.middleware("http") so CORSMiddleware stays outermost on 401/413/429 responses.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    async def health():
        return await run_in_threadpool(lambda: engine.health(auth_required=bool(expected_token)))

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest):
        return await run_in_threadpool(engine.chat, req)

    @app.post("/api/compare", response_model=CompareResponse)
    async def compare(req: CompareRequest):
        return await run_in_threadpool(engine.compare, req)

    return app


app = create_app()
