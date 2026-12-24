"""Keep llama.cpp slot KV caches across restarts. Off by default.

llama-server slot API used here (tools/server):
* launch ``--slot-save-path DIR``
* ``GET /slots`` lists slots; a request lands on the slot whose ``id`` is idle
* ``POST /slots/{id}?action=save`` body ``{"filename": "..."}``
* ``POST /slots/{id}?action=restore`` body ``{"filename": "..."}``
* chat requests may set ``id_slot`` so the restored slot is the one used

A failed restore falls back to a normal prompt read.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.config import DATA_DIR, get_setting, set_setting

router = APIRouter(prefix="/api/kv-cache", tags=["kv-cache"])
_LOCK = threading.Lock()

DEFAULTS = {
    "kv_cache_enabled": "false",
    "kv_cache_dir": "",
    "kv_cache_max_files": "32",
    "kv_cache_max_mb": "2048",
    "kv_cache_idle_seconds": "8",
}


def _flag(name: str) -> bool:
    return (get_setting(name, DEFAULTS[name]) or DEFAULTS[name]).strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, lo: int, hi: int) -> int:
    try:
        value = int(get_setting(name, DEFAULTS[name]) or DEFAULTS[name])
    except (TypeError, ValueError):
        value = int(DEFAULTS[name])
    return max(lo, min(hi, value))


def enabled() -> bool:
    return _flag("kv_cache_enabled")


def cache_dir() -> Path:
    raw = (get_setting("kv_cache_dir", "") or "").strip()
    path = Path(raw) if raw else Path(DATA_DIR) / "kv-cache"
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def settings_public() -> dict[str, Any]:
    folder = cache_dir()
    return {
        "enabled": enabled(),
        "dir": str(folder),
        "max_files": _int("kv_cache_max_files", 1, 10000),
        "max_mb": _int("kv_cache_max_mb", 1, 1024 * 1024),
        "idle_seconds": _int("kv_cache_idle_seconds", 1, 3600),
        "bytes": folder_bytes(folder),
        "restart_required": True,
        "skipped": "Vision / mmproj and sliding-window (SWA) models are not cached.",
    }


def folder_bytes(folder: Path | None = None) -> int:
    total = 0
    root = folder or cache_dir()
    if not root.is_dir():
        return 0
    for path in root.rglob("*"):
        if path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                continue
    return total


def _db() -> sqlite3.Connection:
    path = Path(DATA_DIR) / "kv_cache.db"
    conn = sqlite3.connect(str(path), timeout=5)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS kv_sessions (
            session_key TEXT NOT NULL, server_id TEXT NOT NULL, filename TEXT NOT NULL,
            fingerprint TEXT NOT NULL, slot INTEGER NOT NULL DEFAULT 0, used_at REAL NOT NULL,
            PRIMARY KEY (session_key, server_id))"""
    )
    return conn


def fingerprint(runtime: Any) -> str:
    cfg = getattr(runtime, "config", None) or {}
    model = Path(str(getattr(runtime, "model", "") or ""))
    try:
        stat = model.stat()
        model_bits = f"{model}:{stat.st_mtime_ns}:{stat.st_size}"
    except OSError:
        model_bits = str(model)
    build = ""
    try:
        from backend.updater.core import installed_version

        build = str(installed_version() or "")
    except Exception:  # noqa: BLE001
        build = ""
    payload = {
        "model": model_bits,
        "build": build,
        "context": int(getattr(runtime, "context", 0) or 0),
        "cache_k": cfg.get("cache_type_k_q8"),
        "cache_v": cfg.get("cache_type_v_q8"),
        "parallel": cfg.get("parallel"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def skip_reason(runtime: Any) -> str:
    if str((getattr(runtime, "config", None) or {}).get("engine") or "llama.cpp") != "llama.cpp":
        return "KV cache across restarts is llama.cpp only."
    if getattr(runtime, "mmproj_path", "") or (getattr(runtime, "config", None) or {}).get("mmproj"):
        return "Vision / mmproj models are not cached."
    try:
        from backend.models.gguf_info import describe_info

        info = describe_info(Path(str(runtime.model)))
        if int(info.get("sliding_window") or 0) > 0:
            return "Sliding-window (SWA) models are not cached."
    except Exception:  # noqa: BLE001
        pass
    return ""


def launch_args(runtime: Any) -> list[str]:
    if not enabled() or skip_reason(runtime):
        return []
    return ["--slot-save-path", str(cache_dir())]


def _filename(session: str, server_id: str) -> str:
    return f"{session[:32]}-{server_id[:24]}.bin"


def lookup(session: str, server_id: str, runtime: Any) -> str:
    fp = fingerprint(runtime)
    with _LOCK, _db() as conn:
        row = conn.execute(
            "SELECT filename, fingerprint FROM kv_sessions WHERE session_key = ? AND server_id = ?",
            (session, server_id),
        ).fetchone()
        if not row:
            return ""
        if row[1] != fp:
            conn.execute("DELETE FROM kv_sessions WHERE session_key = ? AND server_id = ?", (session, server_id))
            return ""
        conn.execute(
            "UPDATE kv_sessions SET used_at = ? WHERE session_key = ? AND server_id = ?",
            (time.time(), session, server_id),
        )
        return str(row[0])


def remember(session: str, server_id: str, runtime: Any, filename: str, slot: int) -> None:
    with _LOCK, _db() as conn:
        conn.execute(
            """INSERT INTO kv_sessions (session_key, server_id, filename, fingerprint, slot, used_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(session_key, server_id) DO UPDATE SET
                 filename = excluded.filename, fingerprint = excluded.fingerprint,
                 slot = excluded.slot, used_at = excluded.used_at""",
            (session, server_id, filename, fingerprint(runtime), int(slot), time.time()),
        )
    prune()


def prune() -> None:
    folder = cache_dir()
    max_files = _int("kv_cache_max_files", 1, 10000)
    max_bytes = _int("kv_cache_max_mb", 1, 1024 * 1024) * 1024 * 1024
    with _LOCK, _db() as conn:
        rows = conn.execute(
            "SELECT session_key, server_id, filename FROM kv_sessions ORDER BY used_at ASC"
        ).fetchall()
    files = []
    for session, server_id, filename in rows:
        path = folder / filename
        size = path.stat().st_size if path.is_file() else 0
        files.append((session, server_id, path, size))
    total = sum(item[3] for item in files)
    while files and (len(files) > max_files or total > max_bytes):
        session, server_id, path, size = files.pop(0)
        path.unlink(missing_ok=True)
        total -= size
        with _LOCK, _db() as conn:
            conn.execute("DELETE FROM kv_sessions WHERE session_key = ? AND server_id = ?", (session, server_id))


def drop_server(server_id: str) -> None:
    folder = cache_dir()
    with _LOCK, _db() as conn:
        rows = conn.execute("SELECT filename FROM kv_sessions WHERE server_id = ?", (server_id,)).fetchall()
        conn.execute("DELETE FROM kv_sessions WHERE server_id = ?", (server_id,))
    for (filename,) in rows:
        (folder / filename).unlink(missing_ok=True)


def clear_all() -> dict[str, Any]:
    folder = cache_dir()
    if folder.is_dir():
        for path in folder.glob("*"):
            if path.is_file():
                path.unlink(missing_ok=True)
    with _LOCK, _db() as conn:
        conn.execute("DELETE FROM kv_sessions")
    return settings_public()


async def restore_for_request(runtime: Any, body: dict[str, Any], session: str) -> dict[str, Any]:
    """Restore a saved slot and pin ``id_slot``. Never raises into the request."""
    if not enabled() or skip_reason(runtime) or not session:
        return body
    filename = lookup(session, str(runtime.id), runtime)
    if not filename or not (cache_dir() / filename).is_file():
        return body
    try:
        import httpx

        base = f"http://127.0.0.1:{int(runtime.port)}"
        async with httpx.AsyncClient(timeout=10) as client:
            slots = (await client.get(f"{base}/slots")).json()
            slot_id = 0
            if isinstance(slots, list):
                idle = next((item for item in slots if isinstance(item, dict) and not item.get("is_processing")), None)
                if idle is not None:
                    slot_id = int(idle.get("id") or 0)
            resp = await client.post(f"{base}/slots/{slot_id}?action=restore", json={"filename": filename})
            if resp.status_code >= 400:
                return body
        out = dict(body)
        out["id_slot"] = slot_id
        return out
    except Exception:  # noqa: BLE001
        return body


async def save_runtime(runtime: Any, session: str = "") -> None:
    if not enabled() or skip_reason(runtime):
        return
    try:
        import httpx

        base = f"http://127.0.0.1:{int(runtime.port)}"
        async with httpx.AsyncClient(timeout=20) as client:
            slots = (await client.get(f"{base}/slots")).json()
            if not isinstance(slots, list):
                return
            for item in slots:
                if not isinstance(item, dict):
                    continue
                slot_id = int(item.get("id") or 0)
                key = session or f"slot-{runtime.id}-{slot_id}"
                filename = _filename(hashlib.sha256(key.encode()).hexdigest() if session else key, str(runtime.id))
                if session:
                    filename = _filename(session, str(runtime.id))
                resp = await client.post(f"{base}/slots/{slot_id}?action=save", json={"filename": filename})
                if resp.status_code < 400:
                    path = cache_dir() / filename
                    if path.is_file():
                        os.chmod(path, 0o600)
                    if session:
                        remember(session, str(runtime.id), runtime, filename, slot_id)
    except Exception:  # noqa: BLE001
        return


@router.get("")
def read_settings() -> dict:
    return settings_public()


@router.post("")
def write_settings(body: dict) -> dict:
    if "enabled" in body:
        set_setting("kv_cache_enabled", "true" if body.get("enabled") else "false")
    if "dir" in body:
        set_setting("kv_cache_dir", str(body.get("dir") or "")[:4096])
    if "max_files" in body:
        set_setting("kv_cache_max_files", str(int(body.get("max_files") or DEFAULTS["kv_cache_max_files"])))
    if "max_mb" in body:
        set_setting("kv_cache_max_mb", str(int(body.get("max_mb") or DEFAULTS["kv_cache_max_mb"])))
    if "idle_seconds" in body:
        set_setting("kv_cache_idle_seconds", str(int(body.get("idle_seconds") or DEFAULTS["kv_cache_idle_seconds"])))
    return settings_public()


@router.post("/clear")
def clear() -> dict:
    return clear_all()
