"""Keep llama.cpp slot KV caches across restarts. Off by default.

llama-server slot API:
* launch ``--slot-save-path DIR``
* ``GET /slots``
* ``POST /slots/{id}?action=save|restore`` body ``{"filename": "..."}``
* chat requests may set ``id_slot``

A failed restore falls back to a normal prompt read. Saves run in the background.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.config import DATA_DIR, get_setting, set_setting

log = logging.getLogger("anvil.kv")
router = APIRouter(prefix="/api/kv-cache", tags=["kv-cache"])
_LOCK = threading.Lock()
_LIVE: dict[tuple[str, str], int] = {}
_TIMERS: dict[tuple[str, str], asyncio.Task] = {}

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


def chosen_dir() -> Path:
    raw = (get_setting("kv_cache_dir", "") or "").strip()
    return Path(raw) if raw else Path(DATA_DIR) / "kv-cache"


def cache_dir() -> Path:
    path = chosen_dir() / "anvil-kv"
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def _usable(path: Path) -> str:
    try:
        if path.exists() and not path.is_dir():
            return "KV cache folder is not a directory."
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".anvil-write"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError as exc:
        return f"KV cache folder is not usable: {exc}"
    return ""


def settings_public() -> dict[str, Any]:
    folder = chosen_dir() / "anvil-kv"
    problem = ""
    used = 0
    try:
        if folder.is_dir():
            used = folder_bytes(folder)
        elif chosen_dir().exists() and not chosen_dir().is_dir():
            problem = "KV cache folder is not a directory."
    except OSError as exc:
        problem = str(exc)
    return {
        "enabled": enabled(),
        "dir": str(chosen_dir()),
        "max_files": _int("kv_cache_max_files", 1, 10000),
        "max_mb": _int("kv_cache_max_mb", 1, 1024 * 1024),
        "idle_seconds": _int("kv_cache_idle_seconds", 1, 3600),
        "bytes": used,
        "restart_required": True,
        "skipped": "Vision / mmproj and sliding-window (SWA) models are not cached.",
        "problem": problem,
    }


def folder_bytes(folder: Path | None = None) -> int:
    total = 0
    root = folder or (chosen_dir() / "anvil-kv")
    if not root.is_dir():
        return 0
    for path in root.iterdir():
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
    if (getattr(runtime, "config", None) or {}).get("_cluster_worker"):
        return "KV cache is skipped for remote cluster servers."
    if str(getattr(runtime, "mmproj_path", "") or "").strip():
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
    try:
        return ["--slot-save-path", str(cache_dir())]
    except OSError:
        return []


def _filename(session: str, server_id: str) -> str:
    safe_server = "".join(ch for ch in server_id if ch.isalnum() or ch in "-_")[:24] or "server"
    return f"{session[:32]}-{safe_server}.bin"


def _base(runtime: Any) -> str:
    endpoint = str(getattr(runtime, "endpoint", "") or "").rstrip("/")
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    if endpoint:
        return endpoint
    host = "127.0.0.1"
    return f"http://{host}:{int(runtime.port)}"


def _headers(runtime: Any) -> dict[str, str]:
    try:
        from backend.runner.router import _headers_for

        return _headers_for(runtime)
    except Exception:  # noqa: BLE001
        return {}


def lookup(session: str, server_id: str, runtime: Any) -> tuple[str, int]:
    fp = fingerprint(runtime)
    with _LOCK, _db() as conn:
        row = conn.execute(
            "SELECT filename, fingerprint, slot FROM kv_sessions WHERE session_key = ? AND server_id = ?",
            (session, server_id),
        ).fetchone()
        if not row:
            return "", 0
        if row[1] != fp:
            conn.execute("DELETE FROM kv_sessions WHERE session_key = ? AND server_id = ?", (session, server_id))
            return "", 0
        conn.execute(
            "UPDATE kv_sessions SET used_at = ? WHERE session_key = ? AND server_id = ?",
            (time.time(), session, server_id),
        )
        return str(row[0]), int(row[2] or 0)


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


def _recorded_files() -> list[tuple[str, str, str]]:
    with _LOCK, _db() as conn:
        return list(conn.execute("SELECT session_key, server_id, filename FROM kv_sessions ORDER BY used_at ASC").fetchall())


def prune() -> None:
    folder = chosen_dir() / "anvil-kv"
    max_files = _int("kv_cache_max_files", 1, 10000)
    max_bytes = _int("kv_cache_max_mb", 1, 1024 * 1024) * 1024 * 1024
    files = []
    for session, server_id, filename in _recorded_files():
        path = folder / Path(filename).name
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
    folder = chosen_dir() / "anvil-kv"
    with _LOCK, _db() as conn:
        rows = conn.execute("SELECT filename FROM kv_sessions WHERE server_id = ?", (server_id,)).fetchall()
        conn.execute("DELETE FROM kv_sessions WHERE server_id = ?", (server_id,))
    for (filename,) in rows:
        (folder / Path(filename).name).unlink(missing_ok=True)


def clear_all() -> dict[str, Any]:
    folder = chosen_dir() / "anvil-kv"
    for _session, _server, filename in _recorded_files():
        (folder / Path(filename).name).unlink(missing_ok=True)
    with _LOCK, _db() as conn:
        conn.execute("DELETE FROM kv_sessions")
    return settings_public()


async def restore_for_request(runtime: Any, body: dict[str, Any], session: str) -> dict[str, Any]:
    """Pin this session to one slot. Restore only when that slot is not already live."""
    if not enabled() or skip_reason(runtime) or not session:
        return body
    if getattr(runtime, "status", "") not in {"running", ""}:
        return body
    key = (str(runtime.id), session)
    try:
        import httpx

        base = _base(runtime)
        headers = _headers(runtime)
        async with httpx.AsyncClient(timeout=10) as client:
            slots = (await client.get(f"{base}/slots", headers=headers)).json()
            if not isinstance(slots, list):
                return body
            live_slot = _LIVE.get(key)
            if live_slot is not None:
                out = dict(body)
                out["id_slot"] = live_slot
                return out
            filename, saved_slot = lookup(session, str(runtime.id), runtime)
            idle = next((item for item in slots if isinstance(item, dict) and not item.get("is_processing")), None)
            slot_id = int((idle or {}).get("id") or saved_slot or 0)
            if filename and (chosen_dir() / "anvil-kv" / filename).is_file():
                resp = await client.post(
                    f"{base}/slots/{slot_id}?action=restore",
                    json={"filename": filename},
                    headers=headers,
                )
                if resp.status_code >= 400:
                    slot_id = int((idle or {}).get("id") or 0)
            _LIVE[key] = slot_id
            out = dict(body)
            out["id_slot"] = slot_id
            return out
    except Exception:  # noqa: BLE001
        return body


def schedule_save(runtime: Any, session: str) -> None:
    if not enabled() or not session or skip_reason(runtime):
        return
    key = (str(runtime.id), session)
    old = _TIMERS.pop(key, None)
    if old:
        old.cancel()

    async def _later() -> None:
        try:
            await asyncio.sleep(_int("kv_cache_idle_seconds", 1, 3600))
            await save_runtime(runtime, session)
        except asyncio.CancelledError:
            return
        except Exception:  # noqa: BLE001
            return

    try:
        _TIMERS[key] = asyncio.create_task(_later())
    except RuntimeError:
        return


async def save_runtime(runtime: Any, session: str = "") -> None:
    if not enabled() or skip_reason(runtime):
        return
    sessions = [session] if session else [item[1] for item in list(_LIVE) if item[0] == str(runtime.id)]
    if not sessions:
        return
    try:
        import httpx

        folder = cache_dir()
        max_bytes = _int("kv_cache_max_mb", 1, 1024 * 1024) * 1024 * 1024
        base = _base(runtime)
        headers = _headers(runtime)
        async with httpx.AsyncClient(timeout=20) as client:
            for sess in sessions:
                slot_id = _LIVE.get((str(runtime.id), sess))
                if slot_id is None:
                    _filename_saved, slot_id = lookup(sess, str(runtime.id), runtime)
                filename = _filename(sess, str(runtime.id))
                if folder_bytes(folder) >= max_bytes and not (folder / filename).is_file():
                    log.warning("KV cache save skipped for %s: size cap reached", sess[:12])
                    continue
                resp = await client.post(
                    f"{base}/slots/{int(slot_id)}?action=save",
                    json={"filename": filename},
                    headers=headers,
                )
                if resp.status_code < 400:
                    path = folder / filename
                    if path.is_file():
                        os.chmod(path, 0o600)
                        if path.stat().st_size > max_bytes:
                            path.unlink(missing_ok=True)
                            log.warning("KV cache save discarded for %s: file exceeds the size cap", sess[:12])
                            continue
                    remember(sess, str(runtime.id), runtime, filename, int(slot_id))
    except Exception:  # noqa: BLE001
        return


@router.get("")
def read_settings() -> dict:
    return settings_public()


@router.post("")
def write_settings(body: dict) -> dict:
    if "dir" in body:
        raw = str(body.get("dir") or "").strip()
        target = Path(raw) if raw else Path(DATA_DIR) / "kv-cache"
        problem = _usable(target)
        if problem:
            raise HTTPException(status_code=400, detail=problem)
        set_setting("kv_cache_dir", raw[:4096])
    if "enabled" in body:
        set_setting("kv_cache_enabled", "true" if body.get("enabled") else "false")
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
