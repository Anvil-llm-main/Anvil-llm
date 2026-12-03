"""SQLite cache of GGUF-Radar results keyed by (path, mtime, size)."""

from __future__ import annotations

import json
import time
from typing import Any

from backend.config import connect

SCHEMA = """
CREATE TABLE IF NOT EXISTS radar_cache (
    path TEXT PRIMARY KEY,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    report TEXT NOT NULL,
    scanned_at REAL NOT NULL
);
"""


def init_schema(conn) -> None:
    conn.executescript(SCHEMA)


def get_cached(path: str, mtime: float, size: int) -> dict[str, Any] | None:
    with connect() as conn:
        init_schema(conn)
        row = conn.execute("SELECT mtime, size, report FROM radar_cache WHERE path = ?", (path,)).fetchone()
    if not row or abs(float(row["mtime"]) - float(mtime)) > 1e-6 or int(row["size"]) != int(size):
        return None
    try:
        return json.loads(row["report"])
    except (TypeError, ValueError):
        return None


def put_cached(path: str, mtime: float, size: int, report: dict[str, Any]) -> None:
    with connect() as conn:
        init_schema(conn)
        conn.execute(
            "INSERT INTO radar_cache (path, mtime, size, verdict, report, scanned_at) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET mtime = excluded.mtime, size = excluded.size, verdict = excluded.verdict, "
            "report = excluded.report, scanned_at = excluded.scanned_at",
            (path, float(mtime), int(size), str(report.get("verdict") or "ERROR"), json.dumps(report), time.time()),
        )


def all_cached() -> dict[str, tuple[float, int, dict[str, Any]]]:
    with connect() as conn:
        init_schema(conn)
        rows = conn.execute("SELECT path, mtime, size, report FROM radar_cache").fetchall()
    out = {}
    for row in rows:
        try:
            out[row["path"]] = (float(row["mtime"]), int(row["size"]), json.loads(row["report"]))
        except (TypeError, ValueError):
            continue
    return out


def forget(path: str) -> None:
    with connect() as conn:
        init_schema(conn)
        conn.execute("DELETE FROM radar_cache WHERE path = ?", (path,))
