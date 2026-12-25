# DEV-ONLY EMULATOR — remove when switching to real llama.cpp
"""Optional llama-server stand-in used for UI and lifecycle development.

Delete this file and the marked DEV EMULATOR WIRING blocks in manager.py,
main.py, collector.py, and the Settings card in the frontend to remove every
trace. The settings key `dev_emulator_enabled` is stored in the existing
key/value table and does not require a schema change.
"""

from __future__ import annotations

import asyncio
import os
import json
import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.config import get_setting, set_setting
from backend.runner.base import Runner, ServerRuntime
from backend.runner.manager import append_log, running_servers

SETTING_KEY = "dev_emulator_enabled"
LOAD_SECONDS = float(os.environ.get("LLM_DASH_EMU_LOAD_SECONDS", "3.5") or 3.5)

router = APIRouter(tags=["dev-emulator"])
_runner: "DevEmulatorRunner" | None = None


def is_enabled() -> bool:
    return (get_setting(SETTING_KEY, "false") or "false").strip().lower() in {"1", "true", "yes", "on"}


def set_enabled(enabled: bool) -> bool:
    set_setting(SETTING_KEY, "true" if enabled else "false")
    return enabled


def get_runner() -> "DevEmulatorRunner":
    global _runner
    if _runner is None:
        _runner = DevEmulatorRunner()
    return _runner


class _ToggleBody(BaseModel):
    enabled: bool


@router.get("/api/dev-emulator")
def read_dev_emulator() -> dict:
    return {"enabled": is_enabled(), "runner": "emulator" if is_enabled() else "llama-server", "mode": "emulated" if is_enabled() else "live"}


@router.post("/api/dev-emulator")
def update_dev_emulator(body: _ToggleBody) -> dict:
    enabled = set_enabled(bool(body.enabled))
    return {"enabled": enabled, "runner": "emulator" if enabled else "llama-server", "mode": "emulated" if enabled else "live"}


class DevEmulatorRunner(Runner):
    name = "emulator"

    def __init__(self) -> None:
        self._servers: dict[str, asyncio.AbstractServer] = {}
        self._cancel: dict[str, asyncio.Event] = {}
        self._chat_count = 0

    async def start(self, runtime: ServerRuntime) -> ServerRuntime:
        runtime.emulated = True
        cancel = asyncio.Event()
        self._cancel[runtime.id] = cancel
        name = runtime.model_name or "model"
        lines = _startup_logs(runtime)
        steps = max(len(lines), 16)
        delay = LOAD_SECONDS / steps
        log_at = {int(round(i * (steps - 1) / max(len(lines) - 1, 1))): line for i, line in enumerate(lines)}
        for step in range(steps):
            if cancel.is_set():
                runtime.status = "stopped"
                runtime.progress = 0
                runtime.status_text = "Stopped"
                return runtime
            runtime.progress = int(round((step + 1) * 100 / steps))
            runtime.status = "loading"
            runtime.status_text = f"Loading {name}… {runtime.progress}%"
            if step in log_at:
                append_log("INFO", "llama-server", runtime.name or runtime.id, log_at[step])
            await asyncio.sleep(delay)
        if cancel.is_set():
            runtime.status = "stopped"
            runtime.progress = 0
            return runtime
        endpoint = await self._bind(runtime)
        runtime.status = "running"
        runtime.progress = 100
        runtime.status_text = "Running"
        runtime.endpoint = endpoint or f"/api/servers/{runtime.id}/v1"
        append_log(
            "INFO",
            "llama-server",
            runtime.name or runtime.id,
            f"emulated server ready on {runtime.endpoint}",
        )
        return runtime

    async def stop(self, runtime: ServerRuntime) -> ServerRuntime:
        event = self._cancel.pop(runtime.id, None)
        if event:
            event.set()
        server = self._servers.pop(runtime.id, None)
        if server is not None:
            server.close()
            try:
                await server.wait_closed()
            except Exception:
                pass
        runtime.status = "stopped"
        runtime.progress = 0
        runtime.status_text = "Stopped"
        runtime.endpoint = ""
        runtime.emulated = False
        return runtime

    def openai_models(self, runtime: ServerRuntime) -> dict[str, Any]:
        model = runtime.model_name or runtime.model or "emulated-model"
        return {
            "object": "list",
            "data": [
                {
                    "id": model,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "anvilllm-emulator",
                }
            ],
        }

    def openai_chat(self, runtime: ServerRuntime, body: dict[str, Any]) -> dict[str, Any]:
        from backend.runner.base import capability_enabled

        model = runtime.model_name or runtime.model or "emulated-model"
        if not capability_enabled(runtime, "Vision", default=True) and _has_image_input(body):
            raise HTTPException(status_code=400, detail="Vision is disabled on this server.")
        prompt = _last_user_message(body)
        text = (
            f"[emulated] {model} is running in the Anvil-LLM Dev Emulator. "
            f"This is a stand-in reply, not a real model output."
        )
        if prompt:
            text += f" You said: {prompt[:240]}"
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if runtime.thinking and capability_enabled(runtime, "Thinking", default=False):
            thinking = (
                "The user asked for a reply. I will answer from the emulated model "
                "and keep the reasoning brief."
            )
            message["reasoning_content"] = thinking
            message["reasoning"] = thinking
        completion_tokens = 32
        tps = simulated_tokens_per_second(runtime, self._chat_count)
        self._chat_count += 1
        from backend import throughput

        throughput.record_generation(
            runtime.id,
            completion_tokens=completion_tokens,
            predicted_per_second=tps,
            prompt_per_second=tps * 6.5,
            emulated=True,
        )
        return {
            "id": f"chatcmpl-emu-{runtime.id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 16, "completion_tokens": completion_tokens, "total_tokens": 48},
            "timings": {
                "predicted_per_second": round(tps, 2),
                "predicted_n": completion_tokens,
                "prompt_per_second": round(tps * 6.5, 2),
                "prompt_n": 16,
            },
        }

    async def _bind(self, runtime: ServerRuntime) -> str:
        port = int(runtime.port)
        handler = self._make_handler(runtime)

        async def _client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await handler(reader, writer)
            finally:
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    pass

        for host in ("0.0.0.0", "127.0.0.1"):
            try:
                server = await asyncio.start_server(_client, host=host, port=port)
                self._servers[runtime.id] = server
                return f"http://127.0.0.1:{port}/v1"
            except OSError as exc:
                append_log(
                    "WARN",
                    "llama-server",
                    runtime.name or runtime.id,
                    f"could not bind {host}:{port} ({exc}); dashboard proxy remains available",
                )
        return f"/api/servers/{runtime.id}/v1"

    def _make_handler(self, runtime: ServerRuntime):
        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
            except Exception:
                return
            try:
                header_text = raw.decode("iso-8859-1")
            except UnicodeDecodeError:
                return
            lines = header_text.split("\r\n")
            if not lines:
                return
            parts = lines[0].split()
            method = parts[0] if parts else "GET"
            target = parts[1] if len(parts) > 1 else "/"
            path = target.split("?", 1)[0]
            headers = {}
            for line in lines[1:]:
                if ":" in line:
                    key, value = line.split(":", 1)
                    headers[key.strip().lower()] = value.strip()
            body = b""
            length = int(headers.get("content-length") or 0)
            if length > 0:
                body = await reader.readexactly(min(length, 1_000_000))
            status, payload = 404, {"error": {"message": "Not found", "type": "not_found"}}
            if path in {"/v1/models", "/models"} and method == "GET":
                status, payload = 200, self.openai_models(runtime)
            elif path in {"/v1/chat/completions", "/chat/completions"} and method == "POST":
                try:
                    data = json.loads(body.decode("utf-8") or "{}")
                except json.JSONDecodeError:
                    data = {}
                if not isinstance(data, dict):
                    data = {}
                try:
                    status, payload = 200, self.openai_chat(runtime, data)
                except HTTPException as exc:
                    status, payload = exc.status_code, {
                        "error": {"message": exc.detail, "type": "invalid_request_error"}
                    }
            elif path in {"/health", "/v1/health"}:
                status, payload = 200, {"status": "ok", "emulated": True}
            raw_body = json.dumps(payload).encode("utf-8")
            reason = "OK" if status == 200 else "Error"
            response = (
                f"HTTP/1.1 {status} {reason}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(raw_body)}\r\n"
                "Connection: close\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "\r\n"
            ).encode("ascii") + raw_body
            writer.write(response)
            await writer.drain()

        return handle


def simulated_tokens_per_second(runtime: ServerRuntime, count: int = 0) -> float:
    """Believable, deterministic-ish tok/s for emulated generations (24-58 range)."""
    seed = sum(ord(ch) for ch in (runtime.model_name or runtime.id)) % 17
    wobble = ((count * 7 + seed * 3) % 11) - 5
    return round(float(42 + seed - 8 + wobble * 1.3), 1)


def _has_image_input(body: dict[str, Any]) -> bool:
    if body.get("images") or body.get("image"):
        return True
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    for item in messages:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if isinstance(content, dict) and (content.get("image_url") or content.get("image")):
            return True
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                typ = str(part.get("type") or "")
                if typ in {"image_url", "image", "input_image"} or part.get("image_url") or part.get("image"):
                    return True
    return False


def _last_user_message(body: dict[str, Any]) -> str:
    messages = body.get("messages")
    if isinstance(messages, list):
        for item in reversed(messages):
            if isinstance(item, dict) and item.get("role") == "user":
                content = item.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    texts = [
                        str(part.get("text") or "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") in {None, "text"} and part.get("text")
                    ]
                    return " ".join(texts).strip()
                return str(content or "")
    if isinstance(body.get("prompt"), str):
        return body["prompt"]
    return ""


def _startup_logs(runtime: ServerRuntime) -> list[str]:
    model = runtime.model or runtime.model_name or "model.gguf"
    return [
        f"llama_model_loader: loaded model from {model}",
        "llama_model_loader: GGUF metadata parsed (emulated)",
        f"llm_load_print_meta: general.architecture = {runtime.model_name or 'unknown'}",
        f"llm_load_tensors: offloading {runtime.layers} repeating layers to GPU",
        "llama_kv_cache_init: KV cache allocated (emulated)",
        f"llama_init_from_model: n_ctx = {runtime.context}, n_gpu_layers = {runtime.layers}",
        f"main: starting emulated llama-server on port {runtime.port}",
        f"main: listening for OpenAI-compatible requests on http://127.0.0.1:{runtime.port}",
    ]


def apply_telemetry_overlay(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Feed simulated GPU load while an emulated server is running. No-op otherwise."""
    if not is_enabled():
        return snapshot
    active = [item for item in running_servers() if item.status == "running" and item.emulated]
    if not active:
        snapshot["emulated"] = False
        return snapshot
    load = min(92, 28 + 18 * len(active))
    vram = min(90, 22 + 24 * len(active))
    temp = 56 + 6 * len(active)
    power = 95 + 28 * len(active)
    memory = {"used_mb": int(12288 * vram / 100), "total_mb": 12288, "percent": vram}
    fake = {
        "index": 0,
        "id": "0",
        "name": "Emulated GPU",
        "available": True,
        "util_percent": load,
        "temperature_c": temp,
        "power_w": power,
        "power_limit_w": 170,
        "memory": memory,
    }
    # Overlay the first GPU if hardware is present; otherwise inject a stand-in card.
    gpus = list(snapshot.get("gpus") or [])
    if gpus:
        merged = dict(gpus[0])
        merged.update(
            {
                "util_percent": load,
                "temperature_c": temp,
                "power_w": power,
                "power_limit_w": merged.get("power_limit_w") or 170,
                "memory": {
                    **(merged.get("memory") or {}),
                    "percent": vram,
                    "used_mb": int(((merged.get("memory") or {}).get("total_mb") or 12288) * vram / 100),
                },
                "available": True,
            }
        )
        gpus[0] = merged
        snapshot["gpu"] = merged
    else:
        gpus = [fake]
        snapshot["gpu"] = fake
    snapshot["gpus"] = gpus
    snapshot["gpu_available"] = True
    snapshot["emulated"] = True
    snapshot["gpu_source"] = "emulated"
    gpu_temp = (snapshot.get("gpu") or {}).get("temperature_c")
    if gpu_temp is not None and not snapshot.get("temps"):
        snapshot["temps"] = [{"label": "GPU0", "temp_c": gpu_temp, "warn_c": 70.0, "crit_c": 80.0, "source": "host"}]
    return snapshot


