"""v1.6.2m: optional extra API keys, one per user or client.

The main inference key and the status key are unchanged and unrestricted.
These keys are stored as SHA-256 hashes. A new key is returned once, at creation,
and is never written to the log.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.config import connect

router = APIRouter(prefix="/api/user-keys", tags=["user-keys"])

PREFIX = "anvil-uk-"
PERIODS = {"hour": 3600, "day": 86400, "week": 604800, "month": 2592000}


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _ensure(conn) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS user_api_keys (
            id TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            prefix TEXT NOT NULL,
            key_hash TEXT NOT NULL UNIQUE,
            disabled INTEGER NOT NULL DEFAULT 0,
            token_limit INTEGER NOT NULL DEFAULT 0,
            request_limit INTEGER NOT NULL DEFAULT 0,
            period TEXT NOT NULL DEFAULT 'day',
            period_started REAL NOT NULL,
            tokens_used INTEGER NOT NULL DEFAULT 0,
            requests_used INTEGER NOT NULL DEFAULT 0,
            tokens_read INTEGER NOT NULL DEFAULT 0,
            tokens_written INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL
        )"""
    )


def _row(row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "label": row["label"],
        "prefix": row["prefix"],
        "disabled": bool(row["disabled"]),
        "token_limit": int(row["token_limit"]),
        "request_limit": int(row["request_limit"]),
        "period": row["period"],
        "tokens_used": int(row["tokens_used"]),
        "requests_used": int(row["requests_used"]),
        "tokens_read": int(row["tokens_read"]),
        "tokens_written": int(row["tokens_written"]),
        "created_at": row["created_at"],
    }


def list_keys() -> list[dict[str, Any]]:
    with connect() as conn:
        _ensure(conn)
        rows = conn.execute("SELECT * FROM user_api_keys ORDER BY created_at").fetchall()
    return [_row(row) for row in rows]


def create_key(label: str, *, token_limit: int = 0, request_limit: int = 0, period: str = "day") -> dict[str, Any]:
    text = " ".join(str(label or "").split())[:80]
    if not text:
        raise ValueError("A label is required.")
    if period not in PERIODS:
        raise ValueError("period must be hour, day, week or month.")
    secret = PREFIX + secrets.token_urlsafe(32)
    now = time.time()
    key_id = uuid.uuid4().hex[:16]
    with connect() as conn:
        _ensure(conn)
        conn.execute(
            """INSERT INTO user_api_keys
               (id, label, prefix, key_hash, disabled, token_limit, request_limit, period, period_started,
                tokens_used, requests_used, tokens_read, tokens_written, created_at)
               VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, 0, 0, 0, 0, ?)""",
            (key_id, text, secret[: len(PREFIX) + 4], _hash(secret), int(token_limit), int(request_limit), period, now, now),
        )
    return {"id": key_id, "label": text, "key": secret, "prefix": secret[: len(PREFIX) + 4]}


def _reset_if_due(conn, row) -> None:
    window = PERIODS.get(row["period"], PERIODS["day"])
    if time.time() - float(row["period_started"]) >= window:
        conn.execute(
            "UPDATE user_api_keys SET tokens_used = 0, requests_used = 0, period_started = ? WHERE id = ?",
            (time.time(), row["id"]),
        )


def match(presented: str) -> dict[str, Any] | None:
    """Return the key row when ``presented`` matches a hash. Never logs the key."""
    token = (presented or "").strip()
    if not token.startswith(PREFIX):
        return None
    digest = _hash(token)
    with connect() as conn:
        _ensure(conn)
        row = conn.execute("SELECT * FROM user_api_keys WHERE key_hash = ?", (digest,)).fetchone()
        if row is None:
            return None
        _reset_if_due(conn, row)
        row = conn.execute("SELECT * FROM user_api_keys WHERE id = ?", (row["id"],)).fetchone()
    if row is None or row["disabled"]:
        return None
    # Constant-time compare of the stored hash with the hash we just computed.
    if not hmac.compare_digest(digest, row["key_hash"]):
        return None
    return _row(row)


def label_for(key_id: str) -> str:
    with connect() as conn:
        _ensure(conn)
        row = conn.execute("SELECT label FROM user_api_keys WHERE id = ?", (str(key_id),)).fetchone()
    return str(row["label"]) if row and row["label"] else ""


def check_limits(row: dict[str, Any]) -> str | None:
    if row.get("disabled"):
        return "This API key is disabled."
    if int(row.get("token_limit") or 0) and int(row.get("tokens_used") or 0) >= int(row["token_limit"]):
        return "This API key has reached its token limit for the current period."
    if int(row.get("request_limit") or 0) and int(row.get("requests_used") or 0) >= int(row["request_limit"]):
        return "This API key has reached its request limit for the current period."
    return None


def record_use(key_id: str, *, prompt_tokens: int = 0, completion_tokens: int = 0, requests: int = 1) -> None:
    prompt = max(0, int(prompt_tokens or 0))
    written = max(0, int(completion_tokens or 0))
    with connect() as conn:
        _ensure(conn)
        conn.execute(
            """UPDATE user_api_keys
               SET requests_used = requests_used + ?,
                   tokens_used = tokens_used + ?,
                   tokens_read = tokens_read + ?,
                   tokens_written = tokens_written + ?
               WHERE id = ?""",
            (max(0, int(requests)), prompt + written, prompt, written, key_id),
        )


def set_disabled(key_id: str, disabled: bool) -> dict[str, Any]:
    with connect() as conn:
        _ensure(conn)
        cur = conn.execute("UPDATE user_api_keys SET disabled = ? WHERE id = ?", (1 if disabled else 0, key_id))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="API key not found.")
        row = conn.execute("SELECT * FROM user_api_keys WHERE id = ?", (key_id,)).fetchone()
    return _row(row)


def delete_key(key_id: str) -> None:
    with connect() as conn:
        _ensure(conn)
        cur = conn.execute("DELETE FROM user_api_keys WHERE id = ?", (key_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="API key not found.")


class CreateBody(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    token_limit: int = Field(default=0, ge=0, le=10**12)
    request_limit: int = Field(default=0, ge=0, le=10**9)
    period: str = Field(default="day", max_length=8)


class PatchBody(BaseModel):
    disabled: bool | None = None
    token_limit: int | None = Field(default=None, ge=0, le=10**12)
    request_limit: int | None = Field(default=None, ge=0, le=10**9)


@router.get("")
def get_keys() -> dict[str, Any]:
    return {"keys": list_keys()}


@router.post("")
def post_key(body: CreateBody) -> dict[str, Any]:
    try:
        created = create_key(body.label, token_limit=body.token_limit, request_limit=body.request_limit, period=body.period)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"key": created, "keys": list_keys(), "note": "Copy this key now. It is not shown again."}


@router.patch("/{key_id}")
def patch_key(key_id: str, body: PatchBody) -> dict[str, Any]:
    if body.disabled is not None:
        set_disabled(key_id, body.disabled)
    if body.token_limit is not None or body.request_limit is not None:
        with connect() as conn:
            _ensure(conn)
            if body.token_limit is not None:
                conn.execute("UPDATE user_api_keys SET token_limit = ? WHERE id = ?", (int(body.token_limit), key_id))
            if body.request_limit is not None:
                conn.execute("UPDATE user_api_keys SET request_limit = ? WHERE id = ?", (int(body.request_limit), key_id))
    return {"keys": list_keys()}


@router.delete("/{key_id}")
def remove_key(key_id: str) -> dict[str, Any]:
    delete_key(key_id)
    return {"ok": True, "keys": list_keys()}
