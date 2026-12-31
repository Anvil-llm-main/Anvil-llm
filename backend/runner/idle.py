"""v1.6.2m: optional idle auto-unload. Off unless a server sets idle_minutes.

After that many minutes with no request, llama-server is stopped so VRAM and power
are freed. The next request to that server (or its alias) waits while it loads again.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

_LAST: dict[str, float] = {}
_TASK: asyncio.Task | None = None


def note_request(server_id: str) -> None:
    if server_id:
        _LAST[server_id] = time.time()


def last_request(server_id: str) -> float:
    return float(_LAST.get(server_id) or 0)


def start_watcher() -> None:
    global _TASK
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if _TASK and not _TASK.done():
        return
    _TASK = loop.create_task(_loop(), name="anvil-idle-unload")


async def _loop() -> None:
    while True:
        await asyncio.sleep(20)
        try:
            await _sweep()
        except Exception:  # noqa: BLE001
            pass


async def _sweep() -> None:
    from backend.runner.manager import _RUNTIMES, stop_runtime

    now = time.time()
    for runtime in list(_RUNTIMES.values()):
        cfg = runtime.config or {}
        try:
            minutes = int(cfg.get("idle_minutes") or 0)
        except (TypeError, ValueError):
            minutes = 0
        if minutes <= 0 or runtime.status != "running" or runtime.kind == "diffusion":
            continue
        seen = _LAST.get(runtime.id) or now
        if runtime.id not in _LAST:
            _LAST[runtime.id] = now
            continue
        if now - seen >= minutes * 60:
            try:
                from backend.kv_cache import save_runtime

                await save_runtime(runtime)
            except Exception:  # noqa: BLE001
                pass
            await stop_runtime(runtime.id, user=False, persist=True)
            _mark_unloaded(runtime.id)


def _mark_unloaded(server_id: str) -> None:
    from backend.runner.manager import get_runtime

    runtime = get_runtime(server_id)
    if runtime is None:
        return
    runtime.status = "unloaded"
    runtime.status_text = "Unloaded (idle)"
    runtime.progress = 0


async def ensure_loaded(runtime: Any) -> Any:
    """If this server was unloaded for idle, start it and wait. The request blocks here."""
    if runtime is None or getattr(runtime, "status", "") != "unloaded":
        if runtime is not None:
            note_request(runtime.id)
        return runtime
    from backend.runner.manager import get_runtime, start_server

    runtime.status = "loading"
    runtime.status_text = "Reloading"
    body = dict(getattr(runtime, "config", None) or {})
    body["id"] = runtime.id
    try:
        from backend.runner.manager import ServerStartBody

        await start_server(runtime.id, ServerStartBody.model_validate(body))
    except Exception:
        runtime.status_text = "Reloading"
        raise
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        current = get_runtime(runtime.id) or runtime
        if current.status == "running":
            note_request(current.id)
            return current
        if current.status == "error":
            return current
        await asyncio.sleep(0.4)
    return get_runtime(runtime.id) or runtime
