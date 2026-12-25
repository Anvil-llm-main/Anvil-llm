"""72-hour temperature history. Sampled on a modest interval and pruned."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.config import DATA_DIR, get_setting, set_setting

router = APIRouter(prefix="/api/temps", tags=["temps"])
_LAST = 0.0

DEFAULT_INTERVAL = 60
DEFAULT_KEEP_HOURS = 72


def interval_seconds() -> int:
    try:
        value = int(get_setting("temp_history_interval_s", str(DEFAULT_INTERVAL)) or DEFAULT_INTERVAL)
    except (TypeError, ValueError):
        value = DEFAULT_INTERVAL
    return max(15, min(3600, value))


def keep_hours() -> int:
    try:
        value = int(get_setting("temp_history_hours", str(DEFAULT_KEEP_HOURS)) or DEFAULT_KEEP_HOURS)
    except (TypeError, ValueError):
        value = DEFAULT_KEEP_HOURS
    return max(1, min(168, value))


def _db() -> sqlite3.Connection:
    path = Path(DATA_DIR) / "temp_history.db"
    conn = sqlite3.connect(str(path), timeout=5)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS temp_samples (
            at REAL NOT NULL, label TEXT NOT NULL, temp_c REAL, fan_percent REAL)"""
    )
    return conn


def maybe_sample(entries: list[dict], fan_percent: float | None = None) -> None:
    global _LAST
    now = time.time()
    if now - _LAST < interval_seconds():
        return
    _LAST = now
    cutoff = now - keep_hours() * 3600
    with _db() as conn:
        for item in entries or []:
            label = str(item.get("label") or "")[:40]
            if not label:
                continue
            fan = item.get("fan_percent", fan_percent)
            try:
                fan_val = None if fan is None else float(fan)
            except (TypeError, ValueError):
                fan_val = None
            try:
                temp = float(item.get("temp_c"))
            except (TypeError, ValueError):
                continue
            conn.execute(
                "INSERT INTO temp_samples (at, label, temp_c, fan_percent) VALUES (?, ?, ?, ?)",
                (now, label, temp, fan_val),
            )
        conn.execute("DELETE FROM temp_samples WHERE at < ?", (cutoff,))


def history() -> dict[str, Any]:
    cutoff = time.time() - keep_hours() * 3600
    with _db() as conn:
        rows = conn.execute(
            "SELECT at, label, temp_c, fan_percent FROM temp_samples WHERE at >= ? ORDER BY at",
            (cutoff,),
        ).fetchall()
    series: dict[str, list] = {}
    fans = []
    limit = max(24, min(2000, int((keep_hours() * 3600) / max(1, interval_seconds())) + 2))
    for at, label, temp, fan in rows:
        series.setdefault(label, []).append({"at": at, "temp_c": temp, "gap": False})
        if fan is not None:
            fans.append(float(fan))
    for label, points in list(series.items()):
        if len(points) > limit:
            step = max(1, len(points) // limit)
            series[label] = points[::step][-limit:]
    return {
        "hours": keep_hours(),
        "interval_s": interval_seconds(),
        "series": series,
        "fan_percent": round(sum(fans) / len(fans), 1) if fans else None,
        "gap_seconds": interval_seconds() * 3,
    }


@router.get("/history")
def read_history() -> dict:
    return history()


@router.post("/settings")
def write_settings(body: dict) -> dict:
    if "interval_s" in body:
        try:
            interval = int(body.get("interval_s"))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="interval_s must be a whole number of seconds.") from None
        if not 15 <= interval <= 3600:
            raise HTTPException(status_code=400, detail="interval_s must be between 15 and 3600.")
        set_setting("temp_history_interval_s", str(interval))
    if "hours" in body:
        try:
            hours = int(body.get("hours"))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="hours must be a whole number.") from None
        if not 1 <= hours <= 168:
            raise HTTPException(status_code=400, detail="hours must be between 1 and 168.")
        set_setting("temp_history_hours", str(hours))
    return {"interval_s": interval_seconds(), "hours": keep_hours()}
