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
_LIVE: dict[tuple[str, str], tuple[int, int]] = {}
_OWNER: dict[tuple[str, int], str] = {}
_GEN: dict[str, int] = {}
_TIMERS: dict[tuple[str, str], asyncio.Task] = {}
_SAVE_LOCKS: dict[str, asyncio.Lock] = {}
_UNCERTAIN: dict[str, set[int]] = {}
_WAITERS: dict[str, int] = {}
_INFLIGHT: set[tuple[str, str]] = set()
_LAST: dict[str, dict[str, Any]] = {}
FORMAT = 2

DEFAULTS = {
    "kv_cache_enabled": "false",
    "kv_cache_dir": "",
    "kv_cache_max_files": "32",
    "kv_cache_max_mb": "2048",
    "kv_cache_idle_seconds": "8",
    "kv_cache_slot_wait_seconds": "120",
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
        "slot_wait_seconds": _int("kv_cache_slot_wait_seconds", 1, 3600),
        "bytes": used,
        "restart_required": True,
        "skipped": "Vision / mmproj and sliding-window (SWA) models are not cached.",
        "problem": problem,
        "servers": server_status(),
    }


def _note(server_id: str, state: str, size: int = 0) -> None:
    _LAST[str(server_id)] = {"state": state, "at": time.time(), "bytes": int(size or 0)}


def server_status() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    folder = chosen_dir() / "anvil-kv"
    try:
        from backend.runner.manager import list_runtimes

        ids = [str(item.get("id") or "") for item in list_runtimes()]
    except Exception:  # noqa: BLE001
        ids = []
    for sid in ids:
        if not sid:
            continue
        last = dict(_LAST.get(sid) or {})
        size = int(last.get("bytes") or 0)
        if not size and folder.is_dir():
            safe = "".join(ch for ch in sid if ch.isalnum() or ch in "-_")[:24] or "server"
            for path in folder.glob(f"*-{safe}.bin"):
                try:
                    size += path.stat().st_size
                except OSError:
                    continue
        state = str(last.get("state") or "ready")
        reason = ""
        try:
            from backend.runner.manager import get_runtime

            runtime = get_runtime(sid)
            reason = skip_reason(runtime) if runtime is not None else ""
        except Exception:  # noqa: BLE001
            reason = ""
        if reason:
            state = "skipped"
        out[sid] = {"state": state, "at": last.get("at"), "bytes": size, "reason": reason}
    return out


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
    cols = {row[1] for row in conn.execute("PRAGMA table_info(kv_sessions)")}
    if "format" not in cols:
        conn.execute("ALTER TABLE kv_sessions ADD COLUMN format INTEGER NOT NULL DEFAULT 1")
    _drop_old_format(conn)
    return conn


def _drop_old_format(conn: sqlite3.Connection) -> None:
    folder = chosen_dir() / "anvil-kv"
    rows = conn.execute("SELECT session_key, server_id, filename FROM kv_sessions WHERE format IS NULL OR format != ?", (FORMAT,)).fetchall()
    for _session, _server, filename in rows:
        try:
            (folder / Path(str(filename)).name).unlink(missing_ok=True)
        except OSError:
            pass
    if rows:
        conn.execute("DELETE FROM kv_sessions WHERE format IS NULL OR format != ?", (FORMAT,))
        conn.commit()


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
    try:
        from backend.second_slot import active as second_active

        if second_active(runtime):
            payload["second_slot"] = True
            payload["second_slot_size"] = cfg.get("second_slot_size")
    except Exception:  # noqa: BLE001
        pass
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def skip_reason(runtime: Any) -> str:
    if str((getattr(runtime, "config", None) or {}).get("engine") or "llama.cpp") != "llama.cpp":
        return "KV cache across restarts is llama.cpp only."
    if (getattr(runtime, "config", None) or {}).get("_cluster_worker"):
        return "KV cache is skipped for remote cluster servers."
    cfg = getattr(runtime, "config", None) or {}
    mmproj = str(getattr(runtime, "mmproj_path", "") or getattr(runtime, "mmproj", "") or cfg.get("mmproj") or "").strip()
    if mmproj and mmproj.lower() not in {"none", "off", "false", "auto"}:
        return "Vision / mmproj models are not cached."
    if mmproj.lower() in {"", "auto"}:
        try:
            from backend.models.gguf_info import find_mmproj

            model = str(getattr(runtime, "model", "") or cfg.get("model") or "")
            if model and find_mmproj(model):
                return "Vision / mmproj models are not cached."
        except Exception:  # noqa: BLE001
            pass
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


_CACHE_NAME = None


def is_cache_filename(name: str) -> bool:
    """True for Anvil's own slot files: 32 hex chars, a server id, then .bin."""
    import re

    global _CACHE_NAME
    if _CACHE_NAME is None:
        _CACHE_NAME = re.compile(r"^[0-9a-f]{32}-[A-Za-z0-9_-]{1,24}\.bin$")
    return bool(_CACHE_NAME.fullmatch(Path(str(name)).name))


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


def lookup(session: str, server_id: str, runtime: Any) -> tuple[str, int | None]:
    fp = fingerprint(runtime)
    with _LOCK, _db() as conn:
        row = conn.execute(
            "SELECT filename, fingerprint, slot, format FROM kv_sessions WHERE session_key = ? AND server_id = ?",
            (session, server_id),
        ).fetchone()
        if not row or int(row[3] or 1) != FORMAT:
            return "", None
        if row[1] != fp:
            conn.execute("DELETE FROM kv_sessions WHERE session_key = ? AND server_id = ?", (session, server_id))
            return "", None
        conn.execute(
            "UPDATE kv_sessions SET used_at = ? WHERE session_key = ? AND server_id = ?",
            (time.time(), session, server_id),
        )
        return str(row[0]), int(row[2])


def remember(session: str, server_id: str, runtime: Any, filename: str, slot: int) -> None:
    with _LOCK, _db() as conn:
        conn.execute(
            """INSERT INTO kv_sessions (session_key, server_id, filename, fingerprint, slot, used_at, format)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(session_key, server_id) DO UPDATE SET
                 filename = excluded.filename, fingerprint = excluded.fingerprint,
                 slot = excluded.slot, used_at = excluded.used_at, format = excluded.format""",
            (session, server_id, filename, fingerprint(runtime), int(slot), time.time(), FORMAT),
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


def _inside_cache(folder: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except (OSError, ValueError):
        return False
    return True


def _unlink_cache_file(folder: Path, name: str) -> None:
    path = folder / Path(str(name)).name
    if not is_cache_filename(path.name) or not _inside_cache(folder, path):
        return
    try:
        if path.is_file() and not path.is_symlink():
            path.unlink(missing_ok=True)
    except OSError:
        return


def clear_all() -> dict[str, Any]:
    folder = chosen_dir() / "anvil-kv"
    for _session, _server, filename in _recorded_files():
        _unlink_cache_file(folder, filename)
    if folder.is_dir():
        try:
            entries = list(folder.iterdir())
        except OSError:
            entries = []
        for path in entries:
            if path.is_file() and is_cache_filename(path.name):
                _unlink_cache_file(folder, path.name)
    with _LOCK, _db() as conn:
        conn.execute("DELETE FROM kv_sessions")
    return settings_public()


def _generation(server_id: str) -> int:
    return int(_GEN.get(server_id) or 0)


def note_process_started(server_id: str) -> None:
    _GEN[server_id] = _generation(server_id) + 1
    clear_server(server_id, bump=False)


def clear_server(server_id: str, *, bump: bool = True) -> None:
    if bump:
        _GEN[server_id] = _generation(server_id) + 1
    for key, task in list(_TIMERS.items()):
        if key[0] == server_id:
            task.cancel()
            _TIMERS.pop(key, None)
    for key in [item for item in _LIVE if item[0] == server_id]:
        _LIVE.pop(key, None)
    for key in [item for item in _OWNER if item[0] == server_id]:
        _OWNER.pop(key, None)
    _UNCERTAIN.pop(server_id, None)
    for key in [item for item in _INFLIGHT if item[0] == server_id]:
        _INFLIGHT.discard(key)


def _pin(server_id: str, session: str, slot: int) -> None:
    previous = _OWNER.get((server_id, slot))
    if previous and previous != session:
        _LIVE.pop((server_id, previous), None)
        timer = _TIMERS.pop((server_id, previous), None)
        if timer:
            timer.cancel()
    old = _LIVE.get((server_id, session))
    if old and old[0] != slot and _OWNER.get((server_id, old[0])) == session:
        _OWNER.pop((server_id, old[0]), None)
    _OWNER[(server_id, slot)] = session
    _LIVE[(server_id, session)] = (slot, _generation(server_id))


def _save_lock(server_id: str) -> asyncio.Lock:
    lock = _SAVE_LOCKS.get(server_id)
    if lock is None:
        lock = asyncio.Lock()
        _SAVE_LOCKS[server_id] = lock
    return lock


def _owned_slot(server_id: str, session: str) -> int | None:
    live = _LIVE.get((server_id, session))
    if not live:
        return None
    slot, gen = live
    if gen != _generation(server_id):
        return None
    if _OWNER.get((server_id, slot)) != session:
        return None
    if slot in _UNCERTAIN.get(server_id, set()):
        return None
    return slot


def _forget_server_slots(server_id: str, slot_ids: list[int]) -> None:
    for key in [item for item in _LIVE if item[0] == server_id]:
        _LIVE.pop(key, None)
    for key in [item for item in _OWNER if item[0] == server_id]:
        _OWNER.pop(key, None)
    _UNCERTAIN[server_id] = set(slot_ids)


async def _assign_slot(runtime: Any, body: dict[str, Any], session: str, client: Any, base: str, headers: dict[str, str]) -> dict[str, Any] | None:
    server_id = str(runtime.id)
    slots = (await client.get(f"{base}/slots", headers=headers)).json()
    if not isinstance(slots, list):
        return body
    live_slot = _owned_slot(server_id, session)
    wanted = body.get("id_slot")
    try:
        from backend.second_slot import keep_main_slot

        if live_slot is not None and not keep_main_slot(runtime, live_slot):
            live_slot = None
        if wanted is not None and not keep_main_slot(runtime, int(wanted)):
            wanted = None
    except Exception:  # noqa: BLE001
        pass
    if live_slot is not None and (wanted is None or int(wanted) == live_slot):
        out = dict(body)
        out["id_slot"] = live_slot
        return out
    by_id = {int(item.get("id") or 0): item for item in slots if isinstance(item, dict)}
    try:
        from backend.second_slot import keep_main_slot, slot_id

        reserved = slot_id(runtime)
        if reserved is not None:
            by_id = {key: item for key, item in by_id.items() if keep_main_slot(runtime, key)}
            if live_slot is not None and not keep_main_slot(runtime, live_slot):
                live_slot = None
    except Exception:  # noqa: BLE001
        reserved = None
    if wanted is not None:
        try:
            wanted_id = int(wanted)
        except (TypeError, ValueError):
            wanted_id = None
        candidates = [by_id[wanted_id]] if wanted_id in by_id else []
    else:
        candidates = list(by_id.values())
    chosen = None
    for item in candidates:
        slot_id = int(item.get("id") or 0)
        owner = _OWNER.get((server_id, slot_id))
        uncertain = slot_id in _UNCERTAIN.get(server_id, set())
        if item.get("is_processing") or (owner and (server_id, owner) in _INFLIGHT):
            continue
        if owner and owner != session and not uncertain:
            chosen = item
            break
        if not owner or owner == session or uncertain:
            chosen = item
            break
    if chosen is None:
        return None
    slot_id = int(chosen.get("id") or 0)
    owner = _OWNER.get((server_id, slot_id))
    if owner and owner != session:
        await _save_owned(runtime, owner, slot_id, client, base, headers)
    filename, _saved = lookup(session, server_id, runtime)
    path = chosen_dir() / "anvil-kv" / filename if filename else None
    if filename and path is not None and path.is_file():
        resp = await client.post(
            f"{base}/slots/{slot_id}?action=restore",
            json={"filename": filename},
            headers=headers,
        )
        if resp.status_code >= 400:
            return body
        try:
            _note(server_id, "loaded", path.stat().st_size if path.is_file() else 0)
        except OSError:
            _note(server_id, "loaded", 0)
    else:
        try:
            from backend.second_slot import keep_main_slot

            if keep_main_slot(runtime, slot_id):
                await client.post(f"{base}/slots/{slot_id}?action=erase", headers=headers)
        except Exception:  # noqa: BLE001
            await client.post(f"{base}/slots/{slot_id}?action=erase", headers=headers)
    _pin(server_id, session, slot_id)
    _INFLIGHT.add((server_id, session))
    uncertain = _UNCERTAIN.get(server_id)
    if uncertain:
        uncertain.discard(slot_id)
    out = dict(body)
    out["id_slot"] = slot_id
    return out


async def restore_for_request(runtime: Any, body: dict[str, Any], session: str, request: Any = None) -> dict[str, Any]:
    """Pin this session to one slot. Wait if every slot is busy."""
    if not enabled() or skip_reason(runtime) or not session:
        return body
    try:
        from backend.second_slot import is_second_request

        if is_second_request():
            return body
    except Exception:  # noqa: BLE001
        pass
    if getattr(runtime, "status", "") != "running":
        return body
    server_id = str(runtime.id)
    deadline = time.monotonic() + _int("kv_cache_slot_wait_seconds", 1, 3600)
    _WAITERS[server_id] = _WAITERS.get(server_id, 0) + 1
    try:
        import httpx

        base = _base(runtime)
        headers = _headers(runtime)
        async with httpx.AsyncClient(timeout=10) as client:
            while True:
                if request is not None and await request.is_disconnected():
                    from fastapi import HTTPException

                    raise HTTPException(status_code=499, detail="Client disconnected while waiting for a KV cache slot.")
                async with _save_lock(server_id):
                    try:
                        assigned = await _assign_slot(runtime, body, session, client, base, headers)
                    except Exception:  # noqa: BLE001
                        return body
                    if assigned is not None:
                        if assigned.get("id_slot") is not None:
                            _INFLIGHT.add((server_id, session))
                        return assigned
                if time.monotonic() >= deadline:
                    # Keep slot ownership so chats that are still busy can save.
                    # Do not pin this waiter: llama.cpp must not reuse another chat's slot
                    # under a guessed id. The caller gets a clear timeout instead.
                    from fastapi import HTTPException

                    raise HTTPException(
                        status_code=503,
                        detail="Timed out waiting for a free KV cache slot. Try again shortly.",
                    )
                await asyncio.sleep(0.2)
    finally:
        _WAITERS[server_id] = max(0, _WAITERS.get(server_id, 1) - 1)


def release_request(runtime: Any, session: str) -> None:
    if runtime is None or not session:
        return
    _INFLIGHT.discard((str(runtime.id), session))


def schedule_save(runtime: Any, session: str) -> None:
    release_request(runtime, session)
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


async def _save_owned(runtime: Any, session: str, slot_id: int, client: Any, base: str, headers: dict[str, str]) -> None:
    folder = cache_dir()
    max_bytes = _int("kv_cache_max_mb", 1, 1024 * 1024) * 1024 * 1024
    filename = _filename(session, str(runtime.id))
    try:
        from backend.second_slot import keep_main_slot

        if not keep_main_slot(runtime, slot_id):
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend.second_slot import active as second_active

        second_on = second_active(runtime)
    except Exception:  # noqa: BLE001
        second_on = False
    if second_on:
        try:
            slots = (await client.get(f"{base}/slots", headers=headers)).json()
            if isinstance(slots, list):
                match = next((item for item in slots if isinstance(item, dict) and int(item.get("id") or 0) == int(slot_id)), None)
                if match is not None:
                    used = int(match.get("n_past") or match.get("n_prompt_tokens") or 0)
                    if used <= 0:
                        log.warning("KV cache save skipped for %s: slot is empty", session[:12])
                        return
        except Exception:  # noqa: BLE001
            pass
    if folder_bytes(folder) >= max_bytes and not (folder / filename).is_file():
        log.warning("KV cache save skipped for %s: size cap reached", session[:12])
        return
    _note(str(runtime.id), "saving", 0)
    resp = await client.post(
        f"{base}/slots/{int(slot_id)}?action=save",
        json={"filename": filename},
        headers=headers,
    )
    if resp.status_code < 400:
        path = folder / filename
        if path.is_file():
            os.chmod(path, 0o600)
            _note(str(runtime.id), "saved", path.stat().st_size)
            if path.stat().st_size > max_bytes:
                path.unlink(missing_ok=True)
                log.warning("KV cache save discarded for %s: file exceeds the size cap", session[:12])
                return
        remember(session, str(runtime.id), runtime, filename, int(slot_id))


async def save_runtime(runtime: Any, session: str = "") -> None:
    if not enabled() or skip_reason(runtime):
        return
    server_id = str(runtime.id)
    sessions = [session] if session else [item[1] for item in list(_LIVE) if item[0] == server_id]
    if not sessions:
        return
    async with _save_lock(server_id):
        try:
            import httpx

            base = _base(runtime)
            headers = _headers(runtime)
            async with httpx.AsyncClient(timeout=20) as client:
                for sess in sessions:
                    slot_id = _owned_slot(server_id, sess)
                    if slot_id is None:
                        log.warning("KV cache save skipped for %s: slot ownership unknown", sess[:12])
                        continue
                    try:
                        from backend.second_slot import keep_main_slot

                        if not keep_main_slot(runtime, slot_id):
                            continue
                    except Exception:  # noqa: BLE001
                        pass
                    await _save_owned(runtime, sess, slot_id, client, base, headers)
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
    if "slot_wait_seconds" in body:
        set_setting("kv_cache_slot_wait_seconds", str(int(body.get("slot_wait_seconds") or DEFAULTS["kv_cache_slot_wait_seconds"])))
    return settings_public()


@router.post("/clear")
def clear() -> dict:
    return clear_all()
