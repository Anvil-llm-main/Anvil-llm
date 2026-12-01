"""Server lifecycle API and runner selection.

This module stays when the dev emulator is removed. Wire a real llama-server
Runner in active_runner() and keep the /api/servers and /api/logs routes.
"""

from __future__ import annotations

import asyncio
import time
from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.config import get_license
from backend.runner.base import (
    KNOWN_CAPABILITIES,
    Runner,
    ServerRuntime,
    normalize_enabled_capabilities,
)

router = APIRouter(tags=["servers"])

_LOCK = Lock()
_RUNTIMES: dict[str, ServerRuntime] = {}
_LOGS: list[dict[str, Any]] = []
_LOG_LIMIT = 500
_TASKS: dict[str, asyncio.Task] = {}


class ServerStartBody(BaseModel):
    id: str | None = None
    name: str = ""
    port: int = Field(default=1234, ge=1, le=65535)
    model: str = ""
    model_name: str = ""
    standby_model: str = ""
    standby_model_name: str = ""
    context: int = Field(default=2048, ge=1)
    layers: int = Field(default=0, ge=0)
    threads: int = Field(default=0, ge=0, le=256)
    temperature: float = 0.7
    gpu_assignment: str = "auto"
    extra_flags: str = ""
    power_limit_enabled: bool = False
    power_limit: int = 0
    detected_capabilities: list[str] = Field(default_factory=list)
    enabled_capabilities: dict[str, bool] = Field(default_factory=dict)


class NullRunner(Runner):
    """Placeholder until a real llama-server runner is connected."""

    name = "none"

    async def start(self, runtime: ServerRuntime) -> ServerRuntime:
        raise HTTPException(
            status_code=503,
            detail=(
                "No inference runner is configured. Enable the Dev Emulator in Settings, "
                "or connect a llama-server runner."
            ),
        )

    async def stop(self, runtime: ServerRuntime) -> ServerRuntime:
        runtime.status = "stopped"
        runtime.progress = 0
        runtime.status_text = ""
        runtime.endpoint = ""
        runtime.error = ""
        return runtime

    def openai_chat(self, runtime: ServerRuntime, body: dict[str, Any]) -> dict[str, Any]:
        raise HTTPException(status_code=503, detail="No inference runner is configured.")


def active_runner() -> Runner:
    # --- DEV EMULATOR WIRING (remove with backend/runner/dev_emulator.py) ---
    try:
        from backend.runner import dev_emulator

        if dev_emulator.is_enabled():
            return dev_emulator.get_runner()
    except ImportError:
        pass
    # --- end DEV EMULATOR WIRING ---
    from backend.runner.llama import get_runner as llama_runner

    return llama_runner()


def runner_for(runtime: ServerRuntime) -> Runner:
    """Runner that owns an existing runtime, even if the mode changed since it started."""
    if runtime.emulated:
        try:
            from backend.runner import dev_emulator

            return dev_emulator.get_runner()
        except ImportError:
            return NullRunner()
    from backend.runner.llama import get_runner as llama_runner

    return llama_runner()


def append_log(level: str, source: str, instance: str, message: str) -> dict[str, Any]:
    from backend.inference_key import redact

    message = redact(str(message))
    entry = {
        "id": f"log-{time.time_ns()}",
        "time": time.strftime("%H:%M:%S", time.localtime()),
        "ts": time.time(),
        "level": (level or "INFO").upper(),
        "source": source or "system",
        "instance": instance or "all",
        "msg": message,
    }
    with _LOCK:
        _LOGS.append(entry)
        if len(_LOGS) > _LOG_LIMIT:
            del _LOGS[: len(_LOGS) - _LOG_LIMIT]
    return entry


def list_logs() -> list[dict[str, Any]]:
    with _LOCK:
        return list(_LOGS)


def list_runtimes() -> list[dict[str, Any]]:
    with _LOCK:
        return [item.public() for item in _RUNTIMES.values()]


def get_runtime(server_id: str) -> ServerRuntime | None:
    with _LOCK:
        return _RUNTIMES.get(server_id)


def upsert_runtime(body: ServerStartBody, server_id: str) -> ServerRuntime:
    with _LOCK:
        current = _RUNTIMES.get(server_id) or ServerRuntime(id=server_id)
        current.name = body.name or current.name or server_id
        current.port = body.port
        current.model = body.model
        current.model_name = body.model_name or _model_label(body.model)
        current.standby_model = body.standby_model
        current.standby_model_name = body.standby_model_name or _model_label(body.standby_model)
        current.context = body.context
        current.layers = body.layers
        current.temperature = body.temperature
        current.gpu_assignment = body.gpu_assignment
        current.extra_flags = body.extra_flags
        current.detected_capabilities = [
            name for name in (body.detected_capabilities or []) if name in KNOWN_CAPABILITIES
        ]
        current.enabled_capabilities = normalize_enabled_capabilities(
            current.detected_capabilities,
            body.enabled_capabilities or current.enabled_capabilities,
        )
        current.config = body.model_dump()
        _RUNTIMES[server_id] = current
        return current


def running_servers() -> list[ServerRuntime]:
    with _LOCK:
        return [item for item in _RUNTIMES.values() if item.status in {"running", "loading"}]


def _model_label(model: str) -> str:
    if not model:
        return "model"
    name = model.replace("\\", "/").rstrip("/").split("/")[-1]
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    return name or "model"


def _enforce_license(server_id: str) -> None:
    license_info = get_license()
    if license_info.get("tier") == "pro" or license_info.get("features", {}).get("multi_server"):
        return
    for item in running_servers():
        if item.id != server_id:
            raise HTTPException(
                status_code=403,
                detail="Multiple servers are a Pro feature. Stop the running server or switch to Pro.",
            )


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


@router.get("/api/servers/defaults")
def read_server_defaults() -> dict:
    from backend.runner.llama import cpu_safe_defaults, find_binary

    binary = find_binary()
    return {**cpu_safe_defaults(), "llama_server_installed": bool(binary), "llama_server_path": str(binary) if binary else None}


@router.get("/api/servers")
def read_servers() -> dict:
    runner = active_runner()
    return {
        "servers": list_runtimes(),
        "runner": runner.name,
        "mode": "emulated" if runner.name == "emulator" else "live",
        # --- DEV EMULATOR WIRING (remove with backend/runner/dev_emulator.py) ---
        "dev_emulator_enabled": runner.name == "emulator",
        # --- end DEV EMULATOR WIRING ---
    }


@router.get("/api/logs")
def read_logs() -> dict:
    return {"logs": list_logs(), "count": len(list_logs())}


@router.post("/api/servers/{server_id}/start")
async def start_server(server_id: str, body: ServerStartBody) -> dict:
    sid = (body.id or server_id).strip()
    if not sid:
        raise _http_error(400, "Server id is required.")
    _enforce_license(sid)
    runtime = upsert_runtime(body, sid)
    if runtime.status == "running":
        return {"ok": True, "server": runtime.public(), "already": True}
    if runtime.status == "loading":
        return {"ok": True, "server": runtime.public()}

    runner = active_runner()
    runtime.status = "loading"
    runtime.progress = 0
    runtime.error = ""
    runtime.status_text = f"Loading {runtime.model_name or 'model'}…"
    runtime.emulated = runner.name == "emulator"
    append_log("INFO", runner.name, runtime.name or sid, f"starting {runtime.model_name or runtime.model or sid}")

    async def _run() -> None:
        try:
            await runner.start(runtime)
        except HTTPException as exc:
            runtime.status = "error"
            runtime.progress = 0
            runtime.error = str(exc.detail)
            runtime.status_text = runtime.error
            append_log("ERROR", runner.name, runtime.name or sid, runtime.error)
        except Exception as exc:  # noqa: BLE001
            runtime.status = "error"
            runtime.progress = 0
            runtime.error = str(exc)
            runtime.status_text = runtime.error
            append_log("ERROR", runner.name, runtime.name or sid, runtime.error)
        finally:
            _TASKS.pop(sid, None)

    _TASKS[sid] = asyncio.create_task(_run())
    return {"ok": True, "server": runtime.public()}


@router.post("/api/servers/{server_id}/stop")
async def stop_server(server_id: str) -> dict:
    runtime = get_runtime(server_id)
    if not runtime:
        raise _http_error(404, "Server was not found.")
    task = _TASKS.pop(server_id, None)
    if task:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    runner = runner_for(runtime)
    await runner.stop(runtime)
    runtime.status = "stopped"
    runtime.progress = 0
    runtime.status_text = "Stopped"
    runtime.endpoint = ""
    append_log("INFO", runner.name, runtime.name or server_id, "stopped")
    return {"ok": True, "server": runtime.public()}


@router.delete("/api/servers/{server_id}")
async def delete_server(server_id: str, configured: int | None = None) -> dict:
    """Stop (if needed) and remove a server. Never removes the last one.

    ``configured`` is the dashboard's count of configured servers; without it the
    backend only knows about servers that have been started.
    """
    runtime = get_runtime(server_id)
    if configured is not None:
        total = configured
    else:
        if runtime is None:
            raise _http_error(404, "Server was not found.")
        with _LOCK:
            total = len(_RUNTIMES)
    if total <= 1:
        raise _http_error(400, "You can't delete the last remaining server. Add another server first.")
    if runtime is None:
        return {"ok": True, "removed": False, "id": server_id}
    name = runtime.name or server_id
    if runtime.status in {"running", "loading"} or server_id in _TASKS:
        await stop_server(server_id)
    with _LOCK:
        _RUNTIMES.pop(server_id, None)
    from backend import throughput

    throughput.forget(server_id)
    append_log("INFO", "system", name, "server removed")
    return {"ok": True, "removed": True, "id": server_id}


@router.post("/api/servers/{server_id}/restart")
async def restart_server(server_id: str, body: ServerStartBody) -> dict:
    if get_runtime(server_id):
        await stop_server(server_id)
    return await start_server(server_id, body)


class ServerSwapBody(ServerStartBody):
    start: bool = True


def _capabilities_for_model(path: str) -> tuple[list[str], dict[str, bool]]:
    if not path:
        return [], {}
    try:
        from pathlib import Path as FsPath

        from backend.models.gguf_info import describe_info

        candidate = FsPath(path)
        if candidate.is_file():
            info = describe_info(candidate)
            caps = list(info.get("capabilities") or [])
            return caps, normalize_enabled_capabilities(caps)
    except Exception:
        pass
    return [], {}


@router.post("/api/servers/{server_id}/swap")
async def swap_server_models(server_id: str, body: ServerSwapBody) -> dict:
    sid = (body.id or server_id).strip()
    if not sid:
        raise _http_error(400, "Server id is required.")
    runtime = get_runtime(sid)
    current_model = body.model or (runtime.model if runtime else "")
    current_standby = body.standby_model or (runtime.standby_model if runtime else "")
    current_model_name = body.model_name or (runtime.model_name if runtime else "") or _model_label(current_model)
    current_standby_name = body.standby_model_name or (runtime.standby_model_name if runtime else "") or _model_label(current_standby)
    if not current_standby:
        raise _http_error(400, "A standby model is required to swap.")
    if not current_model:
        raise _http_error(400, "An active model is required to swap.")
    was_active = bool(runtime and runtime.status in {"running", "loading"})
    detected, enabled = _capabilities_for_model(current_standby)
    swapped = body.model_copy(
        update={
            "id": sid,
            "model": current_standby,
            "model_name": current_standby_name,
            "standby_model": current_model,
            "standby_model_name": current_model_name,
            "detected_capabilities": detected or body.detected_capabilities,
            "enabled_capabilities": enabled or body.enabled_capabilities,
        }
    )
    runtime = upsert_runtime(swapped, sid)
    append_log(
        "INFO",
        "config",
        runtime.name or sid,
        f"swapped models: now loading {current_standby_name} (standby is {current_model_name})",
    )
    if body.start or was_active:
        started = await restart_server(sid, swapped)
        started["swapped"] = True
        started["server"] = get_runtime(sid).public() if get_runtime(sid) else started.get("server")
        return started
    return {"ok": True, "swapped": True, "server": runtime.public()}


class CapabilityPatch(BaseModel):
    capability: str | None = None
    enabled: bool | None = None
    capabilities: dict[str, bool] | None = None


def apply_capability_patch(runtime: ServerRuntime, body: CapabilityPatch) -> dict[str, bool]:
    updates: dict[str, bool] = {}
    if body.capabilities:
        updates.update(body.capabilities)
    if body.capability:
        if body.enabled is None:
            raise _http_error(400, "enabled is required when setting a single capability.")
        updates[body.capability] = bool(body.enabled)
    if not updates:
        raise _http_error(400, "Provide capability and enabled, or a capabilities map.")
    unknown = [name for name in updates if name not in KNOWN_CAPABILITIES]
    if unknown:
        raise _http_error(400, f"Unknown capability: {', '.join(unknown)}.")
    runtime.enabled_capabilities = normalize_enabled_capabilities(
        runtime.detected_capabilities,
        {**(runtime.enabled_capabilities or {}), **{key: bool(value) for key, value in updates.items()}},
    )
    return {key: bool(updates[key]) for key in updates}


@router.patch("/api/servers/{server_id}/capabilities")
async def patch_capabilities(server_id: str, body: CapabilityPatch) -> dict:
    runtime = get_runtime(server_id)
    if not runtime:
        raise _http_error(404, "Server was not found.")
    changes = apply_capability_patch(runtime, body)
    try:
        runner_for(runtime).apply_capabilities(runtime)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _http_error(500, f"Could not apply capability changes: {exc}") from exc
    for name, enabled in changes.items():
        state = "enabled" if enabled else "disabled"
        append_log(
            "INFO",
            "config",
            runtime.name or server_id,
            f"[config] {name} {state} in real time",
        )
    return {"ok": True, "server": runtime.public(), "enabled_capabilities": runtime.enabled_capabilities}


@router.get("/api/servers/{server_id}/v1/models")
def proxy_models(server_id: str) -> dict:
    runtime = get_runtime(server_id)
    if not runtime or runtime.status != "running":
        raise _http_error(409, "Server is not running.")
    return runner_for(runtime).openai_models(runtime)


@router.post("/api/servers/{server_id}/v1/chat/completions")
async def proxy_chat(server_id: str, request: Request) -> dict:
    runtime = get_runtime(server_id)
    if not runtime or runtime.status != "running":
        raise _http_error(409, "Server is not running.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    return await asyncio.to_thread(runner_for(runtime).openai_chat, runtime, body)


# --- DEV EMULATOR WIRING (remove with backend/runner/dev_emulator.py) ---
try:
    from backend.runner.dev_emulator import router as dev_emulator_router

    router.include_router(dev_emulator_router)
except ImportError:
    pass
# --- end DEV EMULATOR WIRING ---
