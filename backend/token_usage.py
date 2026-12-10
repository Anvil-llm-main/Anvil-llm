"""v1.6.1: token usage tracking (Pro detailed view).

Every completion that goes through Anvil-LLM records its prompt and completion tokens into a
small SQLite table aggregated per day, model, server and kind (chat / image). Recording is
always on and local (nothing leaves the machine); the per-day / per-model breakdown is a Pro
view (feature ``token_tracking``), Free sees the totals only.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query

router = APIRouter(prefix="/api/usage", tags=["usage"])
_LOCK = threading.Lock()
_READY: set[str] = set()


def _db_path() -> Path:
    from backend.config import DATA_DIR

    return Path(DATA_DIR) / "token_usage.db"


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5)
    if str(path) not in _READY:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS token_usage (
                day TEXT NOT NULL, model TEXT NOT NULL, server TEXT NOT NULL, kind TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0, prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (day, model, server, kind))"""
        )
        _READY.add(str(path))
    return conn


def _model_for(instance_id: str) -> tuple[str, str]:
    try:
        from backend.runner.manager import get_runtime

        rt = get_runtime(instance_id)
    except Exception:  # noqa: BLE001
        rt = None
    if rt is None:
        return instance_id or "unknown", instance_id or ""
    model = str(getattr(rt, "model_name", "") or Path(str(getattr(rt, "model", "") or "")).stem or instance_id)
    return model[:200], str(getattr(rt, "name", "") or instance_id)[:120]


def record(instance_id: str, prompt_tokens: int = 0, completion_tokens: int = 0, *, kind: str = "chat",
           model: str = "", now: float | None = None) -> None:
    """Add one request. Never raises: tracking must not break a completion."""
    try:
        prompt = max(0, int(prompt_tokens or 0))
        completion = max(0, int(completion_tokens or 0))
        name, server = _model_for(instance_id)
        if model:
            name = str(model)[:200]
        day = datetime.fromtimestamp(time.time() if now is None else now).date().isoformat()
        with _LOCK, _connect() as conn:
            conn.execute(
                """INSERT INTO token_usage (day, model, server, kind, requests, prompt_tokens, completion_tokens)
                   VALUES (?, ?, ?, ?, 1, ?, ?)
                   ON CONFLICT(day, model, server, kind) DO UPDATE SET
                     requests = requests + 1,
                     prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                     completion_tokens = completion_tokens + excluded.completion_tokens""",
                (day, name, server, kind[:12], prompt, completion),
            )
    except Exception:  # noqa: BLE001
        pass


def _rows(since: str) -> list[dict[str, Any]]:
    with _LOCK, _connect() as conn:
        cur = conn.execute(
            "SELECT day, model, server, kind, requests, prompt_tokens, completion_tokens FROM token_usage WHERE day >= ? ORDER BY day",
            (since,),
        )
        keys = ["day", "model", "server", "kind", "requests", "prompt_tokens", "completion_tokens"]
        return [dict(zip(keys, row)) for row in cur.fetchall()]


def _sum(rows: list[dict[str, Any]]) -> dict[str, int]:
    out = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for row in rows:
        for key in out:
            out[key] += int(row[key] or 0)
    out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


def summary(days: int = 30, *, detailed: bool) -> dict[str, Any]:
    days = max(1, min(366, int(days)))
    today = date.today()
    since = (today - timedelta(days=days - 1)).isoformat()
    rows = _rows(since)
    week = (today - timedelta(days=6)).isoformat()
    payload: dict[str, Any] = {
        "days": days,
        "pro": detailed,
        "today": _sum([r for r in rows if r["day"] == today.isoformat()]),
        "last_7_days": _sum([r for r in rows if r["day"] >= week]),
        "period": _sum(rows),
    }
    if not detailed:
        return payload
    per_day: dict[str, list] = {}
    per_model: dict[str, list] = {}
    for row in rows:
        per_day.setdefault(row["day"], []).append(row)
        per_model.setdefault(row["model"], []).append(row)
    payload["per_day"] = [{"day": day, **_sum(items)} for day, items in sorted(per_day.items(), reverse=True)]
    payload["per_model"] = sorted(
        ({"model": model, "kinds": sorted({r["kind"] for r in items}), **_sum(items)} for model, items in per_model.items()),
        key=lambda item: item["total_tokens"], reverse=True,
    )
    return payload


@router.get("/tokens")
def get_tokens(days: int = Query(default=30, ge=1, le=366)) -> dict[str, Any]:
    from backend.licensing.gate import feature_allowed

    return summary(days, detailed=feature_allowed("token_tracking"))


@router.delete("/tokens")
def clear_tokens() -> dict[str, Any]:
    with _LOCK, _connect() as conn:
        conn.execute("DELETE FROM token_usage")
    return {"ok": True}
