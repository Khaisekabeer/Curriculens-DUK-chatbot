"""
FastAPI web server.

    GET  /                  chat web page (static/index.html)
    GET  /api/health        liveness + readiness info (used by Docker healthcheck)
    GET  /api/meta          available syllabus years, model names
    POST /api/chat          full answer as JSON
    POST /api/chat/stream   answer streamed as Server-Sent Events (SSE)

Run locally:
    uvicorn duk_tutor.api:app --reload --port 8000
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import get_settings

STATIC_DIR = Path(__file__).parent / "static"


# ---------------- request / response schemas ----------------
# Pydantic validates incoming JSON for us: wrong types → automatic 422 error.

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Message] = []
    year: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    search_query: str
    timings: dict


# ---------------- rate limiting ----------------

class RateLimiter:
    """
    Sliding-window limit: at most `per_minute` requests per key (client IP) in
    any 60-second window.

    Each key keeps a deque of request times. On every request we drop times
    older than the window (popleft is O(1)), then allow the request only if
    fewer than `per_minute` remain. State is in memory, so it resets on restart
    and is per-process: correct for our single uvicorn worker.
    """

    def __init__(self, per_minute: int, window_s: float = 60.0, clock=time.monotonic):
        self.per_minute = per_minute
        self.window_s = window_s
        self.clock = clock                      # injectable, so tests don't sleep
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()            # sync endpoints run in a thread pool

    def retry_after(self, key: str) -> float:
        """0.0 = allowed (and counted); otherwise seconds until a slot frees up."""
        if self.per_minute <= 0:
            return 0.0
        now = self.clock()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.per_minute:
                return self.window_s - (now - q[0])
            q.append(now)
            if len(self.hits) > 10_000:         # forget idle visitors so memory stays bounded
                for k in [k for k, v in self.hits.items() if now - v[-1] >= self.window_s]:
                    del self.hits[k]
            return 0.0


# ---------------- app factory ----------------

def create_app(tutor=None, rate_limit_per_minute: int | None = None) -> FastAPI:
    """
    `tutor` can be injected (tests pass a fake one). Otherwise the real Tutor
    is built once at startup inside `lifespan`, because loading three neural
    networks per request would take seconds each time.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if tutor is None:
            from .tutor import Tutor      # heavy import, only when really serving
            app.state.tutor = Tutor()
        else:
            app.state.tutor = tutor
        yield

    app = FastAPI(title="DUK AI Tutor", version="2.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_settings().cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_tutor(request: Request):
        return request.app.state.tutor

    limit = get_settings().rate_limit_per_minute if rate_limit_per_minute is None else rate_limit_per_minute
    limiter = RateLimiter(limit)

    def check_rate_limit(request: Request) -> None:
        # Behind a reverse proxy, run uvicorn with --proxy-headers so this is the
        # visitor's IP (from X-Forwarded-For), not the proxy's.
        ip = request.client.host if request.client else "unknown"
        wait = limiter.retry_after(ip)
        if wait:
            seconds = math.ceil(wait)
            raise HTTPException(
                status_code=429,
                detail=f"Too many questions in a short time. Please try again in {seconds} s.",
                headers={"Retry-After": str(seconds)},
            )

    @app.get("/api/health")
    def health(request: Request):
        t = get_tutor(request)
        return {
            "status": "ok",
            "chunks": len(t.retriever.ids),
            "llm_model": t.llm.model,
            "llm_available": t.llm.is_available(),
        }

    @app.get("/api/meta")
    def meta(request: Request):
        t = get_tutor(request)
        return {
            "years": t.retriever.years,
            "llm_model": t.llm.model,
            "embedding_model": t.settings.embedding_model,
        }

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, request: Request):
        check_rate_limit(request)
        result = get_tutor(request).answer(
            req.message, [m.model_dump() for m in req.history], req.year
        )
        return ChatResponse(**result.__dict__)

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatRequest, request: Request):
        check_rate_limit(request)
        tutor_ = get_tutor(request)
        history = [m.model_dump() for m in req.history]

        def sse():
            try:
                for event in tutor_.stream(req.message, history, req.year):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception as e:  # report errors inside the stream
                yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

        # A *sync* generator: Starlette runs it in a worker thread, so a slow
        # LLM never blocks other requests.
        return StreamingResponse(
            sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(STATIC_DIR / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def index():
            raise HTTPException(404, "UI not found")

    return app


app = create_app()
