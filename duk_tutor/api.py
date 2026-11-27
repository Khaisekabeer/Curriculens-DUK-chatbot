"""
FastAPI web server for CurricuLens (DUK AI Tutor).

Endpoints:
    GET    /                              chat web page (static/index.html)
    GET    /api/health                    liveness + readiness info
    GET    /api/meta                      available syllabus years, model names
    GET    /api/stats                     retrieval cache telemetry
    GET    /api/auth/me                   current user (auto-provisions seamless guest)
    POST   /api/auth/register             register account (upgrades guest chats in-place)
    POST   /api/auth/login                sign in (merges guest chats seamlessly)
    POST   /api/auth/logout               clear session cookie
    PATCH  /api/auth/profile              update display name, default year & programme
    GET    /api/conversations             list/search user's conversations (pinned first)
    POST   /api/conversations             create a new conversation
    GET    /api/conversations/{id}        load messages + stateful active context
    PATCH  /api/conversations/{id}        rename, pin/unpin, or set year filter
    DELETE /api/conversations/{id}        delete conversation
    POST   /api/messages/{id}/feedback    store thumbs-up / thumbs-down feedback
    POST   /api/chat                      full answer as JSON (stateless or persisted)
    POST   /api/chat/stream               SSE stream with disconnect cancellation
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import queue
import sqlite3
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import (
    clear_session,
    hash_password,
    issue_session,
    resolve_user,
    verify_password,
)
from .config import get_settings
from .db import ChatStore, ConversationState
from .tutor import auto_title
from .verifier import verify_answer

STATIC_DIR = Path(__file__).parent / "static"


# ---------------- request / response schemas ----------------

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Message] = []
    year: str | None = None
    conversation_id: str | None = None
    persist: bool = False
    regenerate: bool = False


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    search_query: str
    timings: dict
    conversation_id: str | None = None
    message_id: str | None = None


class RegisterRequest(BaseModel):
    email: str = Field(min_length=4, max_length=160)
    password: str = Field(min_length=6, max_length=128)
    display_name: str = Field(default="", max_length=80)
    default_year: str | None = None
    default_program: str | None = None


class LoginRequest(BaseModel):
    email: str = Field(min_length=4, max_length=160)
    password: str = Field(min_length=1, max_length=128)


class ProfileUpdateRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=80)
    default_year: str | None = None
    default_program: str | None = Field(default=None, max_length=120)


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New chat", max_length=120)
    year_filter: str | None = None


class ConversationUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    is_pinned: bool | None = None
    year_filter: str | None = None


class FeedbackRequest(BaseModel):
    feedback: Literal[-1, 0, 1]
    note: str | None = Field(default=None, max_length=500)


# ---------------- rate limiting ----------------

class RateLimiter:
    """
    Sliding-window limit: at most `per_minute` requests per key (client IP) in
    any 60-second window.
    """

    def __init__(self, per_minute: int, window_s: float = 60.0, clock=time.monotonic):
        self.per_minute = per_minute
        self.window_s = window_s
        self.clock = clock
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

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
            if len(self.hits) > 10_000:
                for k in [k for k, v in self.hits.items() if now - v[-1] >= self.window_s]:
                    del self.hits[k]
            return 0.0


def _supports_kwarg(fn, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


# ---------------- app factory ----------------

def create_app(
    tutor=None,
    rate_limit_per_minute: int | None = None,
    db_path: Path | str | None = None,
) -> FastAPI:
    """
    `tutor` can be injected (tests pass a fake one). When `tutor` is injected and
    `db_path` is omitted, an isolated in-memory SQLite store is used automatically.
    """
    settings = get_settings()
    resolved_db = db_path if db_path is not None else (":memory:" if tutor is not None else settings.db_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if tutor is None:
            from .tutor import Tutor
            app.state.tutor = Tutor()
        else:
            app.state.tutor = tutor
        app.state.store = ChatStore(resolved_db)
        yield

    app = FastAPI(title="CurricuLens", version="3.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_tutor(request: Request):
        return request.app.state.tutor

    def get_store(request: Request) -> ChatStore:
        return request.app.state.store

    limit = settings.rate_limit_per_minute if rate_limit_per_minute is None else rate_limit_per_minute
    limiter = RateLimiter(limit)

    def check_rate_limit(request: Request) -> None:
        ip = request.client.host if request.client else "unknown"
        wait = limiter.retry_after(ip)
        if wait:
            seconds = math.ceil(wait)
            raise HTTPException(
                status_code=429,
                detail=f"Too many questions in a short time. Please try again in {seconds} s.",
                headers={"Retry-After": str(seconds)},
            )

    # ---------------- health, meta & telemetry ----------------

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

    @app.get("/api/stats")
    def stats(request: Request):
        t = get_tutor(request)
        cache = getattr(t.retriever, "cache", None)
        return {
            "cache": cache.stats() if cache is not None else {},
            "db": str(resolved_db),
        }

    @app.get("/api/flywheel/stats")
    def flywheel_stats(request: Request):
        store = get_store(request)
        return {
            "cascade_mode": settings.cascade_mode,
            "verify_min_score": settings.verify_min_score,
            **store.flywheel_stats(),
        }

    def _schedule_verification(
        store: ChatStore,
        tutor_,
        *,
        message_id: str | None,
        conversation_id: str | None,
        query: str,
        search_query: str,
        sources: list[dict],
        answer: str,
        timings: dict | None,
        confident: bool | None,
    ) -> None:
        """Run online verification asynchronously (0 ms user lag) and feed the distillation store."""
        t = timings or {}

        def _run():
            try:
                sec_ids = [s.get("section_id", "") for s in sources if s.get("section_id")]
                src_texts = None
                if sec_ids and hasattr(tutor_.retriever, "get_sections_by_ids"):
                    hydrated = tutor_.retriever.get_sections_by_ids(sec_ids)
                    if hydrated:
                        src_texts = [c.text for c in hydrated]
                res = verify_answer(
                    query=query,
                    answer=answer,
                    sources=sources,
                    source_texts=src_texts,
                    retrieval_mode=t.get("retrieval_mode", ""),
                    confident=confident,
                    min_score=settings.verify_min_score,
                )
                store.record_distillation_example(
                    message_id=message_id,
                    conversation_id=conversation_id,
                    query=query,
                    search_query=search_query,
                    sources=sources,
                    gold_chunk_id=t.get("gold_chunk_id", ""),
                    answer=answer,
                    provider=t.get("provider", "unknown"),
                    model_name=t.get("model", getattr(tutor_.llm, "model", "")),
                    recommended_tier=t.get("recommended_tier", "teacher"),
                    retrieval_mode=t.get("retrieval_mode", ""),
                    verify_score=res.score,
                    verify_breakdown=res.breakdown,
                    flags=res.flags,
                    approved=res.approved,
                )
            except Exception:
                pass

        threading.Thread(target=_run, daemon=True).start()

    # ---------------- authentication & student profile ----------------

    @app.get("/api/auth/me")
    def auth_me(request: Request, response: Response):
        user = resolve_user(get_store(request), request, response, settings, auto_guest=True)
        return {"user": user}

    @app.post("/api/auth/register")
    def auth_register(req: RegisterRequest, request: Request, response: Response):
        if "@" not in req.email or "." not in req.email.split("@")[-1]:
            raise HTTPException(400, "Please enter a valid email address.")
        store = get_store(request)
        if store.get_user_auth_by_email(req.email):
            raise HTTPException(409, "An account with that email already exists.")

        pw_hash = hash_password(req.password)
        current = resolve_user(store, request, response, settings, auto_guest=False)
        try:
            if current and current["is_guest"]:
                user = store.upgrade_guest_to_user(
                    current["id"],
                    req.email,
                    pw_hash,
                    req.display_name,
                    req.default_year,
                    req.default_program,
                )
            else:
                user = store.create_user(
                    req.email,
                    pw_hash,
                    req.display_name,
                    req.default_year,
                    req.default_program,
                )
        except sqlite3.IntegrityError:
            raise HTTPException(409, "An account with that email already exists.")

        issue_session(store, user["id"], response, settings)
        return {"user": user}

    @app.post("/api/auth/login")
    def auth_login(req: LoginRequest, request: Request, response: Response):
        store = get_store(request)
        auth_user = store.get_user_auth_by_email(req.email)
        if not auth_user or not verify_password(req.password, auth_user.get("password_hash")):
            raise HTTPException(401, "Invalid email or password.")

        current = resolve_user(store, request, response, settings, auto_guest=False)
        if current and current["is_guest"] and current["id"] != auth_user["id"]:
            store.merge_guest_conversations(current["id"], auth_user["id"])

        issue_session(store, auth_user["id"], response, settings)
        auth_user.pop("password_hash", None)
        return {"user": auth_user}

    @app.post("/api/auth/logout")
    def auth_logout(request: Request, response: Response):
        store = get_store(request)
        clear_session(store, request, response)
        guest = store.create_guest_user()
        issue_session(store, guest["id"], response, settings)
        return {"user": guest}

    @app.patch("/api/auth/profile")
    def auth_profile(req: ProfileUpdateRequest, request: Request, response: Response):
        store = get_store(request)
        user = resolve_user(store, request, response, settings, auto_guest=True)
        updated = store.update_user_profile(
            user["id"],
            display_name=req.display_name,
            default_year=req.default_year if "default_year" in req.model_fields_set else ...,
            default_program=req.default_program if "default_program" in req.model_fields_set else ...,
        )
        return {"user": updated}

    # ---------------- Gemini-style conversation CRUD ----------------

    @app.get("/api/conversations")
    def list_conversations(request: Request, response: Response, q: str | None = None):
        store = get_store(request)
        user = resolve_user(store, request, response, settings, auto_guest=True)
        return {"conversations": store.list_conversations(user["id"], query=q)}

    @app.post("/api/conversations")
    def create_conversation(req: ConversationCreateRequest, request: Request, response: Response):
        store = get_store(request)
        user = resolve_user(store, request, response, settings, auto_guest=True)
        conv = store.create_conversation(user["id"], title=req.title, year_filter=req.year_filter)
        return {"conversation": conv}

    @app.get("/api/conversations/{conv_id}")
    def get_conversation(conv_id: str, request: Request, response: Response):
        store = get_store(request)
        user = resolve_user(store, request, response, settings, auto_guest=True)
        conv = store.get_conversation(conv_id, user["id"])
        if not conv:
            raise HTTPException(404, "Conversation not found.")
        state = store.get_state(conv_id)
        return {
            "conversation": conv,
            "messages": store.list_messages(conv_id),
            "state": {
                "active_course": state.active_course,
                "active_section_ids": state.active_section_ids,
                "seen_count": len(state.seen_section_ids),
            },
        }

    @app.patch("/api/conversations/{conv_id}")
    def update_conversation(
        conv_id: str, req: ConversationUpdateRequest, request: Request, response: Response
    ):
        store = get_store(request)
        user = resolve_user(store, request, response, settings, auto_guest=True)
        conv = store.update_conversation(
            conv_id,
            user["id"],
            title=req.title,
            is_pinned=req.is_pinned,
            year_filter=req.year_filter if "year_filter" in req.model_fields_set else ...,
        )
        if not conv:
            raise HTTPException(404, "Conversation not found.")
        return {"conversation": conv}

    @app.delete("/api/conversations/{conv_id}")
    def delete_conversation(conv_id: str, request: Request, response: Response):
        store = get_store(request)
        user = resolve_user(store, request, response, settings, auto_guest=True)
        if not store.delete_conversation(conv_id, user["id"]):
            raise HTTPException(404, "Conversation not found.")
        return {"deleted": True}

    @app.delete("/api/conversations/{conv_id}/pin")
    def clear_conversation_pin(conv_id: str, request: Request, response: Response):
        store = get_store(request)
        user = resolve_user(store, request, response, settings, auto_guest=True)
        if not store.get_conversation(conv_id, user["id"]):
            raise HTTPException(404, "Conversation not found.")
        state = store.get_state(conv_id)
        state.active_section_ids = []
        state.active_course = ""
        store.save_state(state)
        return {"unpinned": True}

    @app.post("/api/messages/{msg_id}/feedback")
    def message_feedback(
        msg_id: str, req: FeedbackRequest, request: Request, response: Response
    ):
        store = get_store(request)
        user = resolve_user(store, request, response, settings, auto_guest=True)
        if not store.set_feedback(msg_id, user["id"], req.feedback, req.note):
            raise HTTPException(404, "Message not found.")
        store.update_distillation_feedback(msg_id, req.feedback, settings.verify_min_score)
        return {"ok": True, "feedback": req.feedback}

    # ---------------- chat endpoints (stateless OR server-persisted) ----------------

    def _prepare_persisted_turn(
        req: ChatRequest, request: Request, response: Response
    ) -> tuple[dict | None, dict | None, list[dict], ConversationState | None, dict | None]:
        """
        If the caller passed `conversation_id` or `persist=True`, load authoritative
        history + ConversationState from SQLite. Otherwise stay stateless (for tests/evals).
        """
        if not req.conversation_id and not req.persist:
            return None, None, [m.model_dump() for m in req.history], None, None

        store = get_store(request)
        user = resolve_user(store, request, response, settings, auto_guest=True)
        conv = None
        if req.conversation_id:
            conv = store.get_conversation(req.conversation_id, user["id"])
            if conv is None:
                raise HTTPException(404, "Conversation not found.")
        else:
            conv = store.create_conversation(
                user["id"],
                title=auto_title(req.message),
                year_filter=req.year or user.get("default_year"),
            )

        if req.regenerate:
            store.pop_last_assistant_message(conv["id"], user["id"])

        prior_rows = store.list_messages(conv["id"])
        # For regenerate, exclude the trailing user message from `history` since it is `req.message`
        if req.regenerate and prior_rows and prior_rows[-1]["role"] == "user":
            user_msg = prior_rows[-1]
            history_rows = prior_rows[:-1]
        else:
            history_rows = prior_rows
            user_msg = store.add_message(conv["id"], "user", req.message)

        history = [{"role": m["role"], "content": m["content"]} for m in history_rows]
        state = store.get_state(conv["id"])
        return user, conv, history, state, user_msg

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, request: Request, response: Response):
        check_rate_limit(request)
        tutor_ = get_tutor(request)
        user, conv, history, state, _ = _prepare_persisted_turn(req, request, response)
        year = req.year or (conv["year_filter"] if conv else None) or (user.get("default_year") if user else None)

        kwargs = {}
        if state is not None and _supports_kwarg(tutor_.answer, "state"):
            kwargs["state"] = state
        if user is not None and _supports_kwarg(tutor_.answer, "user_profile"):
            kwargs["user_profile"] = user

        result = tutor_.answer(req.message, history, year, **kwargs)
        msg_id = None
        if conv is not None:
            store = get_store(request)
            saved = store.add_message(
                conv["id"],
                "assistant",
                result.answer,
                sources=result.sources,
                search_query=result.search_query,
                retrieval_mode=result.timings.get("retrieval_mode", ""),
                confident=result.timings.get("confident"),
                timings=result.timings,
            )
            msg_id = saved["id"]
            if state is not None:
                store.save_state(state)
                if len(history) == 0:
                    store.update_conversation(
                        conv["id"], user["id"], title=auto_title(req.message, state.active_course)
                    )
            _schedule_verification(
                store,
                tutor_,
                message_id=msg_id,
                conversation_id=conv["id"],
                query=req.message,
                search_query=result.search_query,
                sources=result.sources,
                answer=result.answer,
                timings=result.timings,
                confident=result.timings.get("confident"),
            )

        return ChatResponse(
            **result.__dict__,
            conversation_id=conv["id"] if conv else None,
            message_id=msg_id,
        )

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest, request: Request):
        check_rate_limit(request)
        tutor_ = get_tutor(request)
        store = get_store(request)

        # Capture any Set-Cookie header created during guest provisioning so StreamingResponse sends it
        temp_resp = Response()
        user, conv, history, state, user_msg = _prepare_persisted_turn(req, request, temp_resp)
        year = req.year or (conv["year_filter"] if conv else None) or (user.get("default_year") if user else None)

        cancel_event = threading.Event()
        event_q: queue.Queue = queue.Queue()
        _SENTINEL = object()

        def worker():
            sources_payload: list[dict] = []
            search_query_payload = req.message
            retrieval_mode_payload = ""
            confident_payload = None
            timings_payload: dict | None = None
            answer_parts: list[str] = []

            try:
                if conv is not None:
                    event_q.put({
                        "type": "meta",
                        "conversation_id": conv["id"],
                        "title": conv["title"],
                        "user_message_id": user_msg["id"] if user_msg else None,
                    })

                kwargs = {}
                if state is not None and _supports_kwarg(tutor_.stream, "state"):
                    kwargs["state"] = state
                if user is not None and _supports_kwarg(tutor_.stream, "user_profile"):
                    kwargs["user_profile"] = user
                if _supports_kwarg(tutor_.stream, "cancel_event"):
                    kwargs["cancel_event"] = cancel_event

                for event in tutor_.stream(req.message, history, year, **kwargs):
                    if cancel_event.is_set():
                        break
                    etype = event.get("type")
                    if etype == "sources":
                        sources_payload = event.get("sources", [])
                        search_query_payload = event.get("search_query", req.message)
                        retrieval_mode_payload = event.get("retrieval_mode", "")
                        confident_payload = event.get("confident")
                    elif etype == "token":
                        answer_parts.append(event.get("text", ""))
                    elif etype == "done":
                        timings_payload = event.get("timings")
                        if conv is not None:
                            saved = store.add_message(
                                conv["id"],
                                "assistant",
                                "".join(answer_parts),
                                sources=sources_payload,
                                search_query=search_query_payload,
                                retrieval_mode=retrieval_mode_payload,
                                confident=confident_payload,
                                timings=timings_payload,
                            )
                            if state is not None:
                                store.save_state(state)
                            new_title = conv["title"]
                            if len(history) == 0:
                                new_title = auto_title(
                                    req.message, state.active_course if state else ""
                                )
                                store.update_conversation(conv["id"], user["id"], title=new_title)
                            _schedule_verification(
                                store,
                                tutor_,
                                message_id=saved["id"],
                                conversation_id=conv["id"],
                                query=req.message,
                                search_query=search_query_payload,
                                sources=sources_payload,
                                answer="".join(answer_parts),
                                timings=timings_payload,
                                confident=confident_payload,
                            )
                            event = {
                                **event,
                                "conversation_id": conv["id"],
                                "title": new_title,
                                "assistant_message_id": saved["id"],
                                "active_course": state.active_course if state else "",
                                "retrieval_mode": retrieval_mode_payload,
                            }
                    event_q.put(event)

                # If user stopped mid-generation, still persist partial reply cleanly
                if cancel_event.is_set() and conv is not None and answer_parts:
                    store.add_message(
                        conv["id"],
                        "assistant",
                        "".join(answer_parts) + "\n\n*— stopped —*",
                        sources=sources_payload,
                        search_query=search_query_payload,
                        retrieval_mode=retrieval_mode_payload,
                        confident=confident_payload,
                        timings=timings_payload,
                    )
                    if state is not None:
                        store.save_state(state)
            except Exception as e:
                event_q.put({"type": "error", "message": str(e)})
            finally:
                event_q.put(_SENTINEL)

        threading.Thread(target=worker, daemon=True).start()

        async def sse():
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await asyncio.to_thread(event_q.get, True, 0.25)
                    except queue.Empty:
                        continue
                    if item is _SENTINEL:
                        break
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            finally:
                cancel_event.set()

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        stream_resp = StreamingResponse(sse(), media_type="text/event-stream", headers=headers)
        for k, v in temp_resp.raw_headers:
            if k.lower() == b"set-cookie":
                stream_resp.raw_headers.append((k, v))
        return stream_resp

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
