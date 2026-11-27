"""
Production SQLite (WAL mode) persistence layer for CurricuLens.

Stores:
    users               Registered accounts + seamless guest accounts + student profile
    sessions            Hashed HttpOnly session tokens (never raw tokens)
    conversations       Gemini-style chat threads (title, pinned, year filter, timestamps)
    messages            Ordered messages with citations, timings, retrieval_mode, feedback
    conversation_state  Stateful RAG working memory (active_section_ids, seen_section_ids,
                        active_course, rolling_summary) so follow-ups reuse pinned context
                        instead of running the same retrieval over and over.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ConversationState:
    conversation_id: str = ""
    active_section_ids: list[str] = field(default_factory=list)
    seen_section_ids: list[str] = field(default_factory=list)
    active_course: str = ""
    rolling_summary: str = ""
    summary_turn_count: int = 0

    def record_sections(self, section_ids: list[str], active_course: str = "", replace_active: bool = True) -> None:
        """Track active (pinned) and historically seen section IDs without duplicates."""
        clean = [s for s in section_ids if s]
        if replace_active:
            self.active_section_ids = list(dict.fromkeys(clean))
        else:
            self.active_section_ids = list(dict.fromkeys(self.active_section_ids + clean))
        self.seen_section_ids = list(dict.fromkeys(self.seen_section_ids + clean))
        if active_course:
            self.active_course = active_course


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id              TEXT PRIMARY KEY,
    email           TEXT UNIQUE,
    password_hash   TEXT,
    display_name    TEXT NOT NULL,
    is_guest        INTEGER NOT NULL DEFAULT 0,
    default_year    TEXT,
    default_program TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash  TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at  TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);

CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title       TEXT NOT NULL,
    is_pinned   INTEGER NOT NULL DEFAULT 0,
    year_filter TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
    ON conversations(user_id, is_pinned DESC, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    sources_json    TEXT,
    search_query    TEXT,
    retrieval_mode  TEXT,
    confident       INTEGER,
    timings_json    TEXT,
    feedback        INTEGER,
    feedback_note   TEXT,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv_created
    ON messages(conversation_id, created_at ASC);

CREATE TABLE IF NOT EXISTS conversation_state (
    conversation_id         TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    active_section_ids_json TEXT NOT NULL DEFAULT '[]',
    seen_section_ids_json   TEXT NOT NULL DEFAULT '[]',
    active_course           TEXT NOT NULL DEFAULT '',
    rolling_summary         TEXT NOT NULL DEFAULT '',
    summary_turn_count      INTEGER NOT NULL DEFAULT 0,
    updated_at              TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS distillation_examples (
    id                 TEXT PRIMARY KEY,
    message_id         TEXT UNIQUE,
    conversation_id    TEXT,
    query              TEXT NOT NULL,
    search_query       TEXT NOT NULL DEFAULT '',
    sources_json       TEXT NOT NULL DEFAULT '[]',
    gold_chunk_id      TEXT NOT NULL DEFAULT '',
    answer             TEXT NOT NULL,
    provider           TEXT NOT NULL,
    model_name         TEXT NOT NULL,
    recommended_tier   TEXT NOT NULL DEFAULT 'teacher',
    retrieval_mode     TEXT NOT NULL DEFAULT '',
    verify_score       REAL NOT NULL DEFAULT 0.0,
    verify_breakdown   TEXT NOT NULL DEFAULT '{}',
    flags_json         TEXT NOT NULL DEFAULT '[]',
    user_feedback      INTEGER NOT NULL DEFAULT 0,
    approved           INTEGER NOT NULL DEFAULT 0,
    created_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_distill_approved_score
    ON distillation_examples(approved DESC, verify_score DESC, created_at DESC);
"""


class ChatStore:
    """Thread-safe SQLite repository with WAL mode for concurrent reads."""

    def __init__(self, db_path: Path | str):
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.RLock()
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._mem_conn: sqlite3.Connection | None = (
            self._open_connection() if self._is_memory else None
        )
        with self._tx() as conn:
            conn.executescript(SCHEMA_SQL)

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @contextmanager
    def _tx(self):
        with self._lock:
            conn = self._mem_conn if self._is_memory else self._open_connection()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                if not self._is_memory:
                    conn.close()

    # ---------------- users ----------------

    @staticmethod
    def _user_dict(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        return {
            "id": row["id"],
            "email": row["email"],
            "display_name": row["display_name"],
            "is_guest": bool(row["is_guest"]),
            "default_year": row["default_year"],
            "default_program": row["default_program"],
            "created_at": row["created_at"],
        }

    def create_guest_user(self) -> dict:
        uid = str(uuid.uuid4())
        now = _utcnow()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO users (id, email, password_hash, display_name, is_guest, created_at)
                VALUES (?, NULL, NULL, 'Guest Student', 1, ?)
                """,
                (uid, now),
            )
            row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        return self._user_dict(row)

    def create_user(
        self,
        email: str,
        password_hash: str,
        display_name: str,
        default_year: str | None = None,
        default_program: str | None = None,
    ) -> dict:
        uid = str(uuid.uuid4())
        now = _utcnow()
        norm_email = email.strip().lower()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO users
                    (id, email, password_hash, display_name, is_guest, default_year, default_program, created_at)
                VALUES (?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (uid, norm_email, password_hash, display_name.strip() or norm_email.split("@")[0],
                 default_year, default_program, now),
            )
            row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        return self._user_dict(row)

    def upgrade_guest_to_user(
        self,
        guest_id: str,
        email: str,
        password_hash: str,
        display_name: str,
        default_year: str | None = None,
        default_program: str | None = None,
    ) -> dict:
        """Convert an existing guest user in-place so all their chats stay attached."""
        norm_email = email.strip().lower()
        name = display_name.strip() or norm_email.split("@")[0]
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE users
                SET email = ?, password_hash = ?, display_name = ?, is_guest = 0,
                    default_year = COALESCE(?, default_year),
                    default_program = COALESCE(?, default_program)
                WHERE id = ? AND is_guest = 1
                """,
                (norm_email, password_hash, name, default_year, default_program, guest_id),
            )
            row = conn.execute("SELECT * FROM users WHERE id = ?", (guest_id,)).fetchone()
        return self._user_dict(row)

    def merge_guest_conversations(self, guest_id: str, target_user_id: str) -> int:
        """Move any chats created while browsing as a guest into a signed-in account."""
        if guest_id == target_user_id:
            return 0
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE conversations SET user_id = ? WHERE user_id = ?",
                (target_user_id, guest_id),
            )
            moved = cur.rowcount
            conn.execute("DELETE FROM users WHERE id = ? AND is_guest = 1", (guest_id,))
        return moved

    def get_user(self, user_id: str) -> dict | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._user_dict(row)

    def get_user_auth_by_email(self, email: str) -> dict | None:
        norm_email = email.strip().lower()
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (norm_email,)).fetchone()
        if row is None:
            return None
        d = self._user_dict(row)
        d["password_hash"] = row["password_hash"]
        return d

    def update_user_profile(
        self,
        user_id: str,
        *,
        display_name: str | None = None,
        default_year: str | None = ...,
        default_program: str | None = ...,
    ) -> dict | None:
        updates, params = [], []
        if display_name is not None and display_name.strip():
            updates.append("display_name = ?")
            params.append(display_name.strip()[:80])
        if default_year is not ...:
            updates.append("default_year = ?")
            params.append(default_year or None)
        if default_program is not ...:
            updates.append("default_program = ?")
            params.append((default_program or "").strip()[:120] or None)
        if updates:
            params.append(user_id)
            with self._tx() as conn:
                conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_user(user_id)

    # ---------------- sessions ----------------

    def create_session(self, user_id: str, token_hash: str, expires_at: str) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
                (token_hash, user_id, expires_at, _utcnow()),
            )

    def get_session_user(self, token_hash: str) -> dict | None:
        now = _utcnow()
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT u.* FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?
                """,
                (token_hash, now),
            ).fetchone()
        return self._user_dict(row)

    def delete_session(self, token_hash: str) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    # ---------------- conversations ----------------

    @staticmethod
    def _conv_dict(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        return {
            "id": row["id"],
            "user_id": row["user_id"],
            "title": row["title"],
            "is_pinned": bool(row["is_pinned"]),
            "year_filter": row["year_filter"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_conversation(
        self, user_id: str, title: str = "New chat", year_filter: str | None = None
    ) -> dict:
        cid = str(uuid.uuid4())
        now = _utcnow()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, user_id, title, is_pinned, year_filter, created_at, updated_at)
                VALUES (?, ?, ?, 0, ?, ?, ?)
                """,
                (cid, user_id, title.strip()[:120] or "New chat", year_filter, now, now),
            )
            conn.execute(
                """
                INSERT INTO conversation_state (conversation_id, updated_at)
                VALUES (?, ?)
                """,
                (cid, now),
            )
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
        return self._conv_dict(row)

    def list_conversations(self, user_id: str, query: str | None = None, limit: int = 100) -> list[dict]:
        with self._tx() as conn:
            if query and query.strip():
                like = f"%{query.strip()}%"
                rows = conn.execute(
                    """
                    SELECT DISTINCT c.* FROM conversations c
                    LEFT JOIN messages m ON m.conversation_id = c.id
                    WHERE c.user_id = ?
                      AND (c.title LIKE ? COLLATE NOCASE OR m.content LIKE ? COLLATE NOCASE)
                    ORDER BY c.is_pinned DESC, c.updated_at DESC
                    LIMIT ?
                    """,
                    (user_id, like, like, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM conversations
                    WHERE user_id = ?
                    ORDER BY is_pinned DESC, updated_at DESC
                    LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()
        return [self._conv_dict(r) for r in rows]

    def get_conversation(self, conv_id: str, user_id: str) -> dict | None:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND user_id = ?",
                (conv_id, user_id),
            ).fetchone()
        return self._conv_dict(row)

    def update_conversation(
        self,
        conv_id: str,
        user_id: str,
        *,
        title: str | None = None,
        is_pinned: bool | None = None,
        year_filter: str | None = ...,
        touch: bool = False,
    ) -> dict | None:
        updates, params = [], []
        if title is not None and title.strip():
            updates.append("title = ?")
            params.append(title.strip()[:120])
        if is_pinned is not None:
            updates.append("is_pinned = ?")
            params.append(1 if is_pinned else 0)
        if year_filter is not ...:
            updates.append("year_filter = ?")
            params.append(year_filter or None)
        if touch or updates:
            updates.append("updated_at = ?")
            params.append(_utcnow())
            params.extend([conv_id, user_id])
            with self._tx() as conn:
                conn.execute(
                    f"UPDATE conversations SET {', '.join(updates)} WHERE id = ? AND user_id = ?",
                    params,
                )
        return self.get_conversation(conv_id, user_id)

    def delete_conversation(self, conv_id: str, user_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                (conv_id, user_id),
            )
        return cur.rowcount > 0

    # ---------------- messages ----------------

    @staticmethod
    def _msg_dict(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources_json"]) if row["sources_json"] else [],
            "search_query": row["search_query"] or "",
            "retrieval_mode": row["retrieval_mode"] or "",
            "confident": None if row["confident"] is None else bool(row["confident"]),
            "timings": json.loads(row["timings_json"]) if row["timings_json"] else None,
            "feedback": row["feedback"],
            "feedback_note": row["feedback_note"],
            "created_at": row["created_at"],
        }

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        sources: list[dict] | None = None,
        search_query: str | None = None,
        retrieval_mode: str | None = None,
        confident: bool | None = None,
        timings: dict | None = None,
    ) -> dict:
        mid = str(uuid.uuid4())
        now = _utcnow()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, sources_json,
                    search_query, retrieval_mode, confident, timings_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    role,
                    content,
                    json.dumps(sources, ensure_ascii=False) if sources is not None else None,
                    search_query,
                    retrieval_mode,
                    None if confident is None else (1 if confident else 0),
                    json.dumps(timings, ensure_ascii=False) if timings is not None else None,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
        return self._msg_dict(row)

    def list_messages(self, conversation_id: str) -> list[dict]:
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [self._msg_dict(r) for r in rows]

    def pop_last_assistant_message(self, conversation_id: str, user_id: str) -> bool:
        """Used by Regenerate: removes the final assistant turn in a thread."""
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT m.id, m.role FROM messages m
                JOIN conversations c ON c.id = m.conversation_id
                WHERE m.conversation_id = ? AND c.user_id = ?
                ORDER BY m.created_at DESC, m.rowid DESC
                LIMIT 1
                """,
                (conversation_id, user_id),
            ).fetchone()
            if not row or row["role"] != "assistant":
                return False
            conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
        return True

    def set_feedback(
        self, message_id: str, user_id: str, feedback: int, note: str | None = None
    ) -> bool:
        if feedback not in (-1, 0, 1):
            raise ValueError("feedback must be -1, 0, or 1")
        with self._tx() as conn:
            cur = conn.execute(
                """
                UPDATE messages
                SET feedback = ?, feedback_note = ?
                WHERE id = ?
                  AND conversation_id IN (SELECT id FROM conversations WHERE user_id = ?)
                """,
                (feedback, (note or "").strip()[:500] or None, message_id, user_id),
            )
        return cur.rowcount > 0

    # ---------------- stateful RAG working memory ----------------

    def get_state(self, conversation_id: str) -> ConversationState:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM conversation_state WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        if row is None:
            return ConversationState(conversation_id=conversation_id)
        return ConversationState(
            conversation_id=conversation_id,
            active_section_ids=json.loads(row["active_section_ids_json"] or "[]"),
            seen_section_ids=json.loads(row["seen_section_ids_json"] or "[]"),
            active_course=row["active_course"] or "",
            rolling_summary=row["rolling_summary"] or "",
            summary_turn_count=int(row["summary_turn_count"] or 0),
        )

    def save_state(self, state: ConversationState) -> None:
        if not state.conversation_id:
            return
        now = _utcnow()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO conversation_state (
                    conversation_id, active_section_ids_json, seen_section_ids_json,
                    active_course, rolling_summary, summary_turn_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    active_section_ids_json = excluded.active_section_ids_json,
                    seen_section_ids_json   = excluded.seen_section_ids_json,
                    active_course           = excluded.active_course,
                    rolling_summary         = excluded.rolling_summary,
                    summary_turn_count      = excluded.summary_turn_count,
                    updated_at              = excluded.updated_at
                """,
                (
                    state.conversation_id,
                    json.dumps(state.active_section_ids),
                    json.dumps(state.seen_section_ids),
                    state.active_course,
                    state.rolling_summary,
                    state.summary_turn_count,
                    now,
                ),
            )

    # ---------------- Teacher -> Verifier -> Student distillation flywheel ----------------

    def record_distillation_example(
        self,
        *,
        message_id: str | None,
        conversation_id: str | None,
        query: str,
        search_query: str,
        sources: list[dict],
        gold_chunk_id: str,
        answer: str,
        provider: str,
        model_name: str,
        recommended_tier: str,
        retrieval_mode: str,
        verify_score: float,
        verify_breakdown: dict,
        flags: list[str],
        approved: bool,
    ) -> str:
        eid = str(uuid.uuid4())
        now = _utcnow()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO distillation_examples (
                    id, message_id, conversation_id, query, search_query, sources_json,
                    gold_chunk_id, answer, provider, model_name, recommended_tier,
                    retrieval_mode, verify_score, verify_breakdown, flags_json,
                    user_feedback, approved, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    verify_score     = excluded.verify_score,
                    verify_breakdown = excluded.verify_breakdown,
                    flags_json       = excluded.flags_json,
                    approved         = excluded.approved
                """,
                (
                    eid,
                    message_id,
                    conversation_id,
                    query,
                    search_query or "",
                    json.dumps(sources, ensure_ascii=False),
                    gold_chunk_id or "",
                    answer,
                    provider or "unknown",
                    model_name or "",
                    recommended_tier or "teacher",
                    retrieval_mode or "",
                    float(verify_score),
                    json.dumps(verify_breakdown, ensure_ascii=False),
                    json.dumps(flags, ensure_ascii=False),
                    1 if approved else 0,
                    now,
                ),
            )
        return eid

    def update_distillation_feedback(self, message_id: str, feedback: int, min_score: float = 0.78) -> None:
        """Propagate live user 👍/👎 clicks into the distillation dataset."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT verify_score, flags_json FROM distillation_examples WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            if not row:
                return
            flags = json.loads(row["flags_json"] or "[]")
            base_score = float(row["verify_score"] or 0.0)
            hard_fail = any(
                f.startswith("ungrounded_course_code") or f in ("canned_refusal", "repetition_loop", "phantom_citation")
                for f in flags
            )
            if feedback == -1:
                approved = 0
                if "user_thumbs_down" not in flags:
                    flags.append("user_thumbs_down")
            elif feedback == 1 and not hard_fail:
                approved = 1
                flags = [f for f in flags if f != "user_thumbs_down"]
            else:
                flags = [f for f in flags if f != "user_thumbs_down"]
                approved = 1 if (base_score >= min_score and not hard_fail) else 0
            conn.execute(
                """
                UPDATE distillation_examples
                SET user_feedback = ?, approved = ?, flags_json = ?
                WHERE message_id = ?
                """,
                (feedback, approved, json.dumps(flags), message_id),
            )

    def list_distillation_examples(self, approved_only: bool = True, limit: int = 5000) -> list[dict]:
        where = "WHERE approved = 1" if approved_only else ""
        with self._tx() as conn:
            rows = conn.execute(
                f"SELECT * FROM distillation_examples {where} ORDER BY verify_score DESC, created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "message_id": r["message_id"],
                "conversation_id": r["conversation_id"],
                "query": r["query"],
                "search_query": r["search_query"],
                "sources": json.loads(r["sources_json"] or "[]"),
                "gold_chunk_id": r["gold_chunk_id"],
                "answer": r["answer"],
                "provider": r["provider"],
                "model_name": r["model_name"],
                "recommended_tier": r["recommended_tier"],
                "retrieval_mode": r["retrieval_mode"],
                "verify_score": r["verify_score"],
                "verify_breakdown": json.loads(r["verify_breakdown"] or "{}"),
                "flags": json.loads(r["flags_json"] or "[]"),
                "user_feedback": r["user_feedback"],
                "approved": bool(r["approved"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def flywheel_stats(self) -> dict:
        with self._tx() as conn:
            tot = conn.execute("SELECT COUNT(*) FROM distillation_examples").fetchone()[0]
            gold = conn.execute("SELECT COUNT(*) FROM distillation_examples WHERE approved = 1").fetchone()[0]
            neg = conn.execute("SELECT COUNT(*) FROM distillation_examples WHERE approved = 0").fetchone()[0]
            avg = conn.execute("SELECT AVG(verify_score) FROM distillation_examples").fetchone()[0]
            by_prov = {
                r["provider"]: r["c"]
                for r in conn.execute("SELECT provider, COUNT(*) AS c FROM distillation_examples GROUP BY provider").fetchall()
            }
            by_tier = {
                r["recommended_tier"]: r["c"]
                for r in conn.execute("SELECT recommended_tier, COUNT(*) AS c FROM distillation_examples GROUP BY recommended_tier").fetchall()
            }
        return {
            "total_evaluated": tot,
            "gold_training_ready": gold,
            "rejected_or_hard_negatives": neg,
            "avg_verify_score": round(float(avg), 3) if avg is not None else 0.0,
            "by_provider": by_prov,
            "by_recommended_tier": by_tier,
        }
