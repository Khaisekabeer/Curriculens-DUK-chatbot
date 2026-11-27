"""
Zero-dependency, production-grade authentication helpers.

Security design:
- Passwords hashed with PBKDF2-HMAC-SHA256 (200,000 iterations + 16-byte random salt)
  and verified with constant-time hmac.compare_digest (resistant to timing attacks).
- Session tokens are 256-bit cryptographically random URL-safe strings.
  Only the SHA-256 hash is stored in SQLite (so even a DB leak cannot hijack sessions).
- Delivered via HttpOnly + SameSite=Lax cookies (invisible to client-side JS / XSS).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import Request, Response

from .config import Settings
from .db import ChatStore

SESSION_COOKIE = "curriculens_session"
_PBKDF2_ITERS = 200_000


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERS)
    return (
        f"pbkdf2_sha256${_PBKDF2_ITERS}$"
        f"{base64.b64encode(salt).decode('ascii')}$"
        f"{base64.b64encode(dk).decode('ascii')}"
    )


def verify_password(password: str, stored_hash: str | None) -> bool:
    if not stored_hash:
        return False
    try:
        algo, iters_s, salt_b64, dk_b64 = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(dk_b64.encode("ascii"))
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iters_s))
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def issue_session(
    store: ChatStore, user_id: str, response: Response, settings: Settings
) -> str:
    raw_token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=settings.session_ttl_days)
    store.create_session(user_id, hash_token(raw_token), expires.isoformat(timespec="seconds"))
    response.set_cookie(
        key=SESSION_COOKIE,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        max_age=settings.session_ttl_days * 86400,
        path="/",
    )
    return raw_token


def clear_session(store: ChatStore, request: Request, response: Response) -> None:
    raw = request.cookies.get(SESSION_COOKIE)
    if raw:
        store.delete_session(hash_token(raw))
    response.delete_cookie(key=SESSION_COOKIE, path="/")


def resolve_user(
    store: ChatStore,
    request: Request,
    response: Response,
    settings: Settings,
    *,
    auto_guest: bool = True,
) -> dict | None:
    """
    Return the authenticated user from the HttpOnly cookie.
    If no valid session exists and auto_guest=True, transparently provision a
    server-side guest account so chats sync immediately and can later upgrade on signup.
    """
    raw = request.cookies.get(SESSION_COOKIE)
    if raw:
        user = store.get_session_user(hash_token(raw))
        if user is not None:
            return user
    if not auto_guest:
        return None
    guest = store.create_guest_user()
    issue_session(store, guest["id"], response, settings)
    return guest
