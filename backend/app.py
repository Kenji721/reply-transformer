"""ASGI inference API with sanitized request logging."""
import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .engine import ReplyEngine, RequestError
from .schemas import ChatRequest, ChatResponse, CompareRequest, CompareResponse, HealthResponse


def env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def create_app(*, device: str | None = None, use_bf16: bool | None = None,
               allow_local_facts: bool | None = None, cors_origins: list[str] | None = None,
               preload: str | None = None) -> FastAPI:
    engine = ReplyEngine(
        device=device or os.getenv("REPLY_DEVICE", "auto"),
        use_bf16=not env_flag("REPLY_NO_BF16") if use_bf16 is None else use_bf16,
        allow_local_facts=env_flag("ALLOW_LOCAL_FACTS") if allow_local_facts is None else allow_local_facts,
    )
    preload = preload or os.getenv("REPLY_PRELOAD")
    if cors_origins is None:
        cors_origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()]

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
    app.add_middleware(CORSMiddleware, allow_origins=cors_origins,
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return JSONResponse({"error": "invalid request"}, status_code=422)

    @app.exception_handler(RequestError)
    async def request_error(request: Request, exc: RequestError):
        return JSONResponse({"error": str(exc)}, status_code=exc.status_code)

    @app.middleware("http")
    async def safe_requests(request: Request, call_next):
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse({"error": "request failed"}, status_code=500)
        response.headers["Cache-Control"] = "no-store"
        path = request.url.path
        if path not in {"/api/health", "/api/chat", "/api/compare", "/docs", "/openapi.json"}:
            path = "/<other>"
        method = request.method if request.method in {"GET", "POST", "OPTIONS", "HEAD"} else "OTHER"
        print(json.dumps(dict(method=method, path=path, status_code=response.status_code)), flush=True)
        return response

    @app.get("/api/health", response_model=HealthResponse)
    async def health():
        return await run_in_threadpool(engine.health)

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest):
        return await run_in_threadpool(engine.chat, req)

    @app.post("/api/compare", response_model=CompareResponse)
    async def compare(req: CompareRequest):
        return await run_in_threadpool(engine.compare, req)

    return app


app = create_app()
