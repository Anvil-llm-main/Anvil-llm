"""v1.5.2: long-window telemetry history ring buffer (CPU, RAM, GPU/VRAM, pp/tg tok/s).

The 1s collector keeps a short 60-sample buffer for the live sparklines; this module keeps a
compact rolling window (default 2 hours at 1s granularity, ~7200 small dicts) so the Telemetry
History modal can show 5m / 15m / 1h / 2h charts. It is in-memory only: a service restart
starts a fresh window, which keeps the SQLite database free of high-frequency writes.
"""

from __future__ import annotations

import os
from collections import deque
from threading import Lock
from typing import Any

DEFAULT_WINDOW_SECONDS = 2 * 60 * 60
SERIES = ("cpu", "ram", "gpu", "vram", "pp", "tg")
SERIES_LABELS = {
    "cpu": "CPU %",
    "ram": "RAM %",
    "gpu": "GPU %",
    "vram": "VRAM %",
    "pp": "pp tok/s",
    "tg": "tg tok/s",
}
# Older dashboard names for the same series.
SERIES_ALIASES = {"memory": "ram", "tps": "tg", "tokens": "tg", "prompt": "pp", "gpu_util": "gpu"}
MAX_POINTS_LIMIT = 2000


def window_seconds() -> int:
    try:
        value = int(os.environ.get("LLM_DASH_TELEMETRY_HISTORY_SECONDS") or DEFAULT_WINDOW_SECONDS)
    except ValueError:
        value = DEFAULT_WINDOW_SECONDS
    return max(60, min(24 * 60 * 60, value))


_lock = Lock()
_points: deque[dict[str, Any]] = deque(maxlen=window_seconds())


def _f(value: Any) -> float:
    try:
        return round(float(value or 0.0), 2)
    except (TypeError, ValueError):
        return 0.0


def compact_point(snapshot: dict[str, Any]) -> dict[str, Any]:
    host = snapshot.get("host") or {}
    ram = host.get("memory") or {}
    gpus = []
    for item in snapshot.get("gpus") or []:
        memory = item.get("memory") or {}
        gpus.append({
            "index": int(item.get("index", len(gpus)) or 0),
            "util": _f(item.get("util_percent")),
            "vram": _f(memory.get("percent")),
            "used_mb": int(memory.get("used_mb") or 0),
            "total_mb": int(memory.get("total_mb") or 0),
        })
    gpu = snapshot.get("gpu") or {}
    gpu_memory = gpu.get("memory") or {}
    throughput = snapshot.get("throughput") or {}
    return {
        "ts": float(snapshot.get("ts") or 0.0),
        "cpu": _f(host.get("cpu_percent")),
        "ram": _f(ram.get("percent")),
        "gpu": _f(gpu.get("util_percent")),
        "vram": _f(gpu_memory.get("percent")),
        "pp": _f(throughput.get("prompt_tokens_per_sec")),
        "tg": _f(throughput.get("tokens_per_sec")),
        "gpus": gpus,
    }


def record(snapshot: dict[str, Any]) -> None:
    point = compact_point(snapshot)
    with _lock:
        if _points.maxlen != window_seconds():
            _resize(window_seconds())
        _points.append(point)


def _resize(size: int) -> None:
    global _points
    _points = deque(list(_points)[-size:], maxlen=size)


def clear() -> None:
    with _lock:
        _points.clear()


def _gpu_values(point: dict[str, Any], gpu: str) -> tuple[float, float]:
    if gpu in {"", "all", "*"}:
        gpus = point.get("gpus") or []
        if len(gpus) > 1:
            used = sum(item["used_mb"] for item in gpus)
            total = sum(item["total_mb"] for item in gpus)
            util = sum(item["util"] for item in gpus) / len(gpus)
            return round(util, 2), round((used / total) * 100, 2) if total else 0.0
        return point.get("gpu", 0.0), point.get("vram", 0.0)
    try:
        index = int(gpu)
    except ValueError:
        return point.get("gpu", 0.0), point.get("vram", 0.0)
    match = next((item for item in point.get("gpus") or [] if item["index"] == index), None)
    if not match:
        return 0.0, 0.0
    return match["util"], match["vram"]


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "max": 0.0, "avg": 0.0, "current": 0.0}
    return {
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "avg": round(sum(values) / len(values), 2),
        "current": round(values[-1], 2),
    }


def _downsample(rows: list[dict[str, Any]], max_points: int) -> list[dict[str, Any]]:
    """Bucket-average down to max_points (keeps the chart cheap on phones)."""
    if len(rows) <= max_points:
        return rows
    size = len(rows) / float(max_points)
    out: list[dict[str, Any]] = []
    for bucket in range(max_points):
        start = int(bucket * size)
        end = max(start + 1, int((bucket + 1) * size))
        chunk = rows[start:end]
        merged: dict[str, Any] = {"ts": chunk[-1]["ts"]}
        for key in SERIES:
            merged[key] = round(sum(item[key] for item in chunk) / len(chunk), 2)
        out.append(merged)
    return out


def normalize_series(name: str | None) -> str | None:
    if not name:
        return None
    key = str(name).strip().lower()
    key = SERIES_ALIASES.get(key, key)
    return key if key in SERIES else None


def get_history(
    window: int = 900,
    *,
    gpu: str | None = "all",
    series: str | None = None,
    max_points: int = 600,
    now: float | None = None,
) -> dict[str, Any]:
    span = max(10, min(window_seconds(), int(window or 900)))
    limit = max(10, min(MAX_POINTS_LIMIT, int(max_points or 600)))
    gpu_key = "all" if gpu is None else str(gpu).strip().lower()
    with _lock:
        points = list(_points)
    latest = now if now is not None else (points[-1]["ts"] if points else 0.0)
    cutoff = latest - span
    rows: list[dict[str, Any]] = []
    for point in points:
        if point["ts"] < cutoff:
            continue
        util, vram = _gpu_values(point, gpu_key)
        rows.append({
            "ts": point["ts"],
            "cpu": point["cpu"],
            "ram": point["ram"],
            "gpu": util,
            "vram": vram,
            "pp": point["pp"],
            "tg": point["tg"],
        })
    wanted = normalize_series(series)
    keys = (wanted,) if wanted else SERIES
    stats = {key: _stats([row[key] for row in rows]) for key in keys}
    sampled = _downsample(rows, limit)
    if wanted:
        sampled = [{"ts": row["ts"], wanted: row[wanted]} for row in sampled]
    first = rows[0]["ts"] if rows else None
    interval = 0.0
    if len(rows) > 1:
        interval = round((rows[-1]["ts"] - rows[0]["ts"]) / (len(rows) - 1), 2)
    return {
        "window_seconds": span,
        "max_window_seconds": window_seconds(),
        "gpu_filter": gpu_key or "all",
        "series": list(keys),
        "labels": {key: SERIES_LABELS[key] for key in keys},
        "sample_count": len(rows),
        "sample_interval_seconds": interval,
        "oldest_ts": first,
        "newest_ts": rows[-1]["ts"] if rows else None,
        "points": sampled,
        "stats": stats,
    }
