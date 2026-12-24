"""Per-user built-in Chat history. One user cannot read another user's chats."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend.config import DATA_DIR

router = APIRouter(prefix="/api/chat", tags=["chat-history"])


def _db() -> sqlite3.Connection:
    path = Path(DATA_DIR) / "chat_history.db"
    conn = sqlite3.connect(str(path), timeout=5)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS chat_history (
            user TEXT NOT NULL, payload TEXT NOT NULL, updated_at REAL NOT NULL,
            PRIMARY KEY (user))"""
    )
    return conn


def _user(request: Request) -> str:
    from backend.session_key import request_user

    return request_user(request)


def load_for(user: str) -> dict[str, Any]:
    with _db() as conn:
        row = conn.execute("SELECT payload FROM chat_history WHERE user = ?", (user,)).fetchone()
    if not row:
        return {"conversations": [], "activeId": ""}
    try:
        data = json.loads(row[0])
    except ValueError:
        return {"conversations": [], "activeId": ""}
    return data if isinstance(data, dict) else {"conversations": [], "activeId": ""}


def save_for(user: str, payload: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(payload)[:2_000_000]
    with _db() as conn:
        conn.execute(
            """INSERT INTO chat_history (user, payload, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(user) DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at""",
            (user, text, time.time()),
        )
    return {"ok": True}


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
    return save_for(_user(request), body)
