"""Licence expiry watcher (v1.6.0, LDP-87).

Works fully offline: licence keys are verified locally, so this only reads the stored key and the
clock. Every few minutes (and straight after a key is added or removed) it:

* warns before a Pro licence or trial ends (14, 7, 3 and 1 days before) and when it ends;
* when the tier drops from Pro to Free, gracefully stops the servers that only Pro allows and
  keeps the Free allowance running (the primary server, or the first running one). Nothing is
  deleted and saved settings are untouched; Pro plugins are paused;
* when Pro comes back (renewal / new key), starts the servers it stopped and resumes Pro plugins.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("anvil.licence")

CHECK_INTERVAL = 300.0
FIRST_CHECK_DELAY = 45.0
WARN_DAYS = (14, 7, 3, 1)
STATE_FILE = "licence-watch.json"

_TASK: asyncio.Task | None = None
_WAKE: asyncio.Event | None = None
_LOCK: asyncio.Lock | None = None


def _path() -> Path:
    from backend import config

    return Path(config.DATA_DIR) / STATE_FILE


def _read() -> dict:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(data: dict) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _notify(title: str, detail: str, kind: str = "warning") -> None:
    try:
        from backend.runner.manager import append_log

        append_log("WARN" if kind in {"warning", "error"} else "INFO", "licence", "all", f"{title} {detail}".strip())
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend.telemetry.collector import publish_event

        publish_event({"type": "notification", "title": title, "detail": detail, "kind": kind})
    except Exception:  # noqa: BLE001
        pass


def current_notice(status: dict | None = None) -> dict | None:
    """Banner shown in the UI (also served in GET /api/license as ``notice``)."""
    if status is None:
        from backend.licensing import store

        try:
            status = store.licence_status()
        except Exception:  # noqa: BLE001
            return None
    state = status.get("state")
    days = status.get("days_left")
    what = "trial" if status.get("trial") else "Pro licence"
    if state in {"active", "trial"} and days is not None and days <= WARN_DAYS[0]:
        when = "today" if days <= 0 else ("tomorrow" if days == 1 else f"in {days} days")
        return {"level": "warning" if days > 3 else "error",
                "text": f"Your {what} ends {when}. When it ends, Anvil-LLM switches to Free: extra servers stop, nothing is deleted."}
    if state == "expired":
        data = _read()
        stopped = len(data.get("suspended_servers") or [])
        extra = f" {stopped} server{'s' if stopped != 1 else ''} beyond the Free allowance {'were' if stopped != 1 else 'was'} stopped." if stopped else ""
        return {"level": "error", "text": f"Your {what} has ended, so you're on Free.{extra} Nothing was deleted. Add a new key in Settings > Licence to get everything back."}
    return None


# ----------------------------------------------------------------------------- server handling
def _free_keep_id(running: list[Any]) -> str | None:
    """The one server Free keeps: the primary if it is running, else the first running llama server."""
    from backend import servers_store
    from backend.config import get_setting

    running_ids = {rt.id for rt in running}
    primary = (get_setting("primary_server_id", "") or "").strip()
    if primary and primary in running_ids:
        return primary
    order = [c["id"] for c in servers_store.list_configs() if (c.get("card") or {}).get("kind", "llama") != "diffusion"]
    plain = [rt for rt in running if not (getattr(rt, "rpc_workers", None) or (rt.config or {}).get("rpc_workers"))]
    pool = plain or []
    ids = {rt.id for rt in pool}
    for sid in order:
        if sid in ids:
            return sid
    return pool[0].id if pool else (running[0].id if running else None)


async def suspend_pro_servers() -> list[str]:
    """Stop running llama servers beyond the Free allowance. Their saved settings stay as they are."""
    from backend.runner.manager import append_log, running_servers, stop_runtime

    running = [rt for rt in running_servers() if rt.status in {"running", "loading"}]
    keep = _free_keep_id(running)
    stopped: list[str] = []
    for rt in running:
        if rt.id == keep:
            continue
        try:
            await stop_runtime(rt.id, user=False)
            stopped.append(rt.id)
            append_log("WARN", "licence", rt.name or rt.id, "stopped: Pro licence ended (Free runs one server at a time)")
        except Exception as exc:  # noqa: BLE001
            append_log("ERROR", "licence", rt.name or rt.id, f"could not stop after licence end: {exc}")
    return stopped


async def resume_servers(ids: list[str]) -> list[str]:
    from backend import servers_store
    from backend.runner.manager import ServerStartBody, append_log, get_runtime, start_server

    resumed: list[str] = []
    for sid in ids:
        rt = get_runtime(sid)
        if rt is not None and rt.status in {"running", "loading"}:
            continue
        cfg = servers_store.get_config(sid)
        if not cfg or not cfg.get("desired_running") or not cfg.get("start_payload"):
            continue  # the user stopped or deleted it in the meantime
        payload = dict(cfg["start_payload"])
        payload["id"] = sid
        try:
            body = ServerStartBody(**{k: v for k, v in payload.items() if k in ServerStartBody.model_fields})
            await start_server(sid, body)
            resumed.append(sid)
            append_log("INFO", "licence", cfg.get("name") or sid, "restarted: Pro licence is active again")
        except Exception as exc:  # noqa: BLE001
            detail = getattr(exc, "detail", None) or str(exc)
            append_log("WARN", "licence", cfg.get("name") or sid, f"not restarted after renewal: {detail}")
    return resumed


def note_suspended(ids: list[str]) -> None:
    """Remember servers refused/stopped because of the tier so a renewal brings them back."""
    if not ids:
        return
    data = _read()
    merged = list(dict.fromkeys([*(data.get("suspended_servers") or []), *ids]))
    data["suspended_servers"] = merged
    _write(data)


# ----------------------------------------------------------------------------- the check
async def check_now(*, reason: str = "timer") -> dict:
    global _LOCK
    if _LOCK is None:
        _LOCK = asyncio.Lock()
    async with _LOCK:
        return await _check(reason)


async def _check(reason: str) -> dict:
    from backend.licensing import store

    status = await asyncio.to_thread(store.licence_status)
    tier = status.get("tier_granted") or "free"
    data = _read()
    last = data.get("last_tier")
    lid = status.get("licence_id") or ""
    warned = data.get("warned") if isinstance(data.get("warned"), dict) else {}
    result: dict[str, Any] = {"tier": tier, "previous": last, "reason": reason}

    # Warnings before expiry (once per threshold per licence).
    days = status.get("days_left")
    if tier == "pro" and days is not None:
        done = set(warned.get(lid) or [])
        for limit in WARN_DAYS:
            if days <= limit and limit not in done:
                what = "trial" if status.get("trial") else "Pro licence"
                when = "tomorrow" if days <= 1 else f"in {days} days"
                _notify(f"Your {what} ends {when}", "After that Anvil-LLM switches to Free: extra servers stop and nothing is deleted.", "warning")
                done.update(x for x in WARN_DAYS if x >= limit)
                break
        warned[lid] = sorted(done)
        data["warned"] = warned

    if last == "pro" and tier != "pro":
        stopped = await suspend_pro_servers()
        note_suspended(stopped)
        data = _read() | {"warned": warned}
        what = "trial" if status.get("trial") else "Pro licence"
        if status.get("state") == "expired":
            title = f"Your {what} has ended"
        else:
            title = "Pro is no longer active"
        detail = (f"You're on Free. Stopped {len(stopped)} extra server{'s' if len(stopped) != 1 else ''}; "
                  if stopped else "You're on Free. ") + "nothing was deleted. Add a new key in Settings > Licence to get everything back."
        _notify(title, detail, "error")
        result["stopped"] = stopped
        await _plugins_licence(tier)
    elif last is not None and last != "pro" and tier == "pro":
        ids = list(data.get("suspended_servers") or [])
        data["suspended_servers"] = []
        _write({**data, "last_tier": tier})
        resumed = await resume_servers(ids)
        _notify("Pro is active", f"Restarted {len(resumed)} server{'s' if len(resumed) != 1 else ''} that were stopped when Pro ended." if resumed else "All Pro features are available again.", "success")
        result["resumed"] = resumed
        data = _read()
        await _plugins_licence(tier)
    data["last_tier"] = tier
    data["checked_at"] = int(time.time())
    _write(data)
    return result


async def _plugins_licence(tier: str) -> None:
    try:
        from backend.plugins import get_manager

        await get_manager().on_licence_change(tier)
    except Exception as exc:  # noqa: BLE001
        log.warning("plugin licence update failed: %s", exc)


def poke() -> None:
    """Ask for a check soon (after a key is added/removed). Safe from sync code."""
    if _WAKE is not None:
        try:
            loop = _TASK.get_loop() if _TASK is not None else None
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(_WAKE.set)
        except Exception:  # noqa: BLE001
            pass


async def _loop() -> None:
    assert _WAKE is not None
    try:
        await asyncio.wait_for(_WAKE.wait(), timeout=FIRST_CHECK_DELAY)
    except asyncio.TimeoutError:
        pass
    while True:
        _WAKE.clear()
        try:
            await check_now(reason="timer")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001  # a licence bug must never break the app
            log.warning("licence check failed: %s", exc)
        try:
            await asyncio.wait_for(_WAKE.wait(), timeout=CHECK_INTERVAL)
        except asyncio.TimeoutError:
            pass


def start() -> None:
    global _TASK, _WAKE
    if _TASK is not None and not _TASK.done():
        return
    _WAKE = asyncio.Event()
    _TASK = asyncio.get_running_loop().create_task(_loop(), name="licence-watch")


async def stop() -> None:
    global _TASK
    if _TASK is not None:
        _TASK.cancel()
        try:
            await asyncio.wait_for(_TASK, timeout=2)
        except (asyncio.CancelledError, asyncio.TimeoutError, Exception):  # noqa: BLE001
            pass
    _TASK = None
