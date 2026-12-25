"""Per-user built-in Chat history. One user cannot read another user's chats."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend.config import DATA_DIR, get_setting

router = APIRouter(prefix="/api/chat", tags=["chat-history"])
DEFAULT_MAX_CHARS = 8_000_000


def max_chars() -> int:
    try:
        value = int(get_setting("chat_history_max_chars", str(DEFAULT_MAX_CHARS)) or DEFAULT_MAX_CHARS)
    except (TypeError, ValueError):
        value = DEFAULT_MAX_CHARS
    return max(2_000_001, min(64_000_000, value))


def _db() -> sqlite3.Connection:
    path = Path(DATA_DIR) / "chat_history.db"
    conn = sqlite3.connect(str(path), timeout=5)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS chat_history (
            user TEXT NOT NULL, payload TEXT NOT NULL, updated_at REAL NOT NULL,
            revision INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (user))"""
    )
    cols = {row[1] for row in conn.execute("PRAGMA table_info(chat_history)")}
    if "revision" not in cols:
        conn.execute("ALTER TABLE chat_history ADD COLUMN revision INTEGER NOT NULL DEFAULT 1")
    return conn


def _user(request: Request) -> str:
    from backend.session_key import request_user

    return request_user(request)


def load_for(user: str) -> dict[str, Any]:
    with _db() as conn:
        row = conn.execute("SELECT payload, revision FROM chat_history WHERE user = ?", (user,)).fetchone()
    if not row:
        return {"conversations": [], "activeId": "", "deleted": [], "revision": 0, "max_chars": max_chars()}
    try:
        data = json.loads(row[0])
    except ValueError:
        data = {"conversations": [], "activeId": ""}
    if not isinstance(data, dict):
        data = {"conversations": [], "activeId": ""}
    data["revision"] = int(row[1] or 0)
    data["max_chars"] = max_chars()
    data.setdefault("deleted", [])
    return data


def save_for(user: str, payload: dict[str, Any], *, revision: int | None = None, force: bool = False) -> dict[str, Any]:
    text = json.dumps(payload, ensure_ascii=False)
    if len(text) > max_chars():
        raise HTTPException(
            status_code=413,
            detail="Chat history is full. Delete some chats or raise the history size limit. The saved copy was left unchanged.",
        )
    with _db() as conn:
        row = conn.execute("SELECT revision FROM chat_history WHERE user = ?", (user,)).fetchone()
        current = int(row[0]) if row else 0
        if not force:
            if revision is None:
                raise HTTPException(status_code=409, detail="Chat history revision is required.")
            if int(revision) != current:
                raise HTTPException(status_code=409, detail="Chat history changed on another device. Reload and merge.")
        nxt = current + 1
        conn.execute(
            """INSERT INTO chat_history (user, payload, updated_at, revision) VALUES (?, ?, ?, ?)
               ON CONFLICT(user) DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at,
                 revision = excluded.revision""",
            (user, text, time.time(), nxt),
        )
    return {"ok": True, "revision": nxt, "max_chars": max_chars()}


@router.get("/history")
def get_history(request: Request) -> dict:
    return load_for(_user(request))


@router.put("/history")
async def put_history(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Chat history must be JSON.") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Chat history must be an object.")
    revision = body.get("revision")
    try:
        revision_n = int(revision)
    except (TypeError, ValueError):
        raise HTTPException(status_code=409, detail="Chat history revision is required.") from None
    clean = {k: v for k, v in body.items() if k not in {"revision", "max_chars"}}
    return save_for(_user(request), clean, revision=revision_n)
