"""Core calls behind the plugin ctx API (v1.6.0).

Plugins never import this; they reach it through ``ctx``. Everything here goes through the same
code paths as Anvil's own /v1 router, so Pro rules, dynamic switching, in-flight tracking and
throughput stats all apply. Plugins never see the inference key.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import HTTPException


class PluginUnavailable(RuntimeError):
    """A feature a plugin asked for is not available (engine not installed, plugin missing, not Pro...)."""


class PluginCallError(RuntimeError):
    def __init__(self, message: str, status: int = 500) -> None:
        super().__init__(message)
        self.status = status


def _detail(exc: HTTPException) -> str:
    detail = exc.detail
    return detail if isinstance(detail, str) else json.dumps(detail)[:500]


async def _sse_dicts(chunks: AsyncIterator[Any]) -> AsyncIterator[dict]:
    """Turn an upstream SSE byte/str stream into OpenAI chunk dicts."""
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buffer = ""
    async for piece in chunks:
        if isinstance(piece, (bytes, bytearray)):
            piece = decoder.decode(bytes(piece))
        buffer += str(piece).replace("\r\n", "\n")
        while "\n\n" in buffer:
            event, buffer = buffer.split("\n\n", 1)
            data_lines = [line[5:].lstrip() for line in event.splitlines() if line.startswith("data:")]
            if not data_lines:
                continue
            data = "\n".join(data_lines).strip()
            if not data or data == "[DONE]":
                continue
            try:
                parsed = json.loads(data)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                yield parsed
    tail = buffer.strip()
    if tail.startswith("data:"):
        data = tail[5:].strip()
        if data and data != "[DONE]":
            try:
                parsed = json.loads(data)
                if isinstance(parsed, dict):
                    yield parsed
            except ValueError:
                pass


async def _resolve_chat_runtime(plugin_id: str, body: dict[str, Any]):
    from backend import switching
    from backend.runner import router as v1
    from backend.runner.manager import get_runtime

    model = body.get("model")
    overrides = switching.request_overrides(body, {}, "127.0.0.1")
    if switching.needs_swap(model, overrides):
        result = await switching.switch_model(
            str(model), server_id=overrides["server_id"], ctx_size=overrides["ctx_size"],
            reason=f"plugin:{plugin_id}", client=f"plugin:{plugin_id}",
        )
        runtime = get_runtime(result["server"]["id"])
    else:
        runtime = switching.serving_runtime(model, overrides["server_id"], None) if overrides["server_id"] else None
        runtime = runtime or v1.resolve_runtime(model)
    needle = str(model or "").strip().lower()
    if (not needle or needle in {"default", "auto"}) and runtime is not None and not v1._chat_capable(runtime):
        runtime = v1.resolve_runtime(model)
    switching.touch(runtime.id)
    return runtime


async def chat(plugin_id: str, body: dict[str, Any]):
    """Non-stream: OpenAI chat.completion dict. Stream: async iterator of chunk dicts."""
    from backend import inflight
    from backend.runner import router as v1

    stream = bool(body.get("stream"))
    try:
        runtime = await _resolve_chat_runtime(plugin_id, body)
        want_second = bool(body.pop("_anvil_second_slot", False))
        from backend.second_slot import bind_request, reset_request

        token = bind_request(want_second)
        req = inflight.begin("/v1/chat/completions", model=str(body.get("model") or runtime.model_name or ""), runtime=runtime,
                             client=f"plugin:{plugin_id}", source="plugin", stream=stream, second_slot=want_second)
        try:
            if runtime.emulated:
                result = await v1._serve_emulated(runtime, "chat", body, stream, req)
            else:
                result = await v1._proxy(runtime, "/chat/completions", body, stream=stream, req=req)
        finally:
            reset_request(token)
    except HTTPException as exc:
        raise PluginCallError(_detail(exc), exc.status_code) from None
    if not stream:
        if isinstance(result, dict):
            return result
        return json.loads(bytes(result.body).decode("utf-8"))
    source = getattr(result, "body_iterator", result)
    return _sse_dicts(source)


async def second_slot(plugin_id: str, model: str = "default") -> dict[str, Any]:
    from backend.second_slot import public_status

    body: dict[str, Any] = {}
    if model and model != "default":
        body["model"] = str(model)
    try:
        runtime = await _resolve_chat_runtime(plugin_id, body)
    except HTTPException:
        return public_status(None)
    except Exception:  # noqa: BLE001
        return public_status(None)
    return public_status(runtime)


async def embed(plugin_id: str, texts: list[str], model: str | None) -> list[list[float]]:
    from backend import inflight
    from backend.engines.runners import create_embeddings

    body: dict[str, Any] = {"input": list(texts)}
    if model and model != "default":
        body["model"] = model
    req = inflight.begin("/v1/embeddings", model=str(model or ""), client=f"plugin:{plugin_id}", source="plugin")
    try:
        data = await create_embeddings(body)
    except HTTPException as exc:
        raise PluginCallError(_detail(exc), exc.status_code) from None
    finally:
        inflight.finish(req)
    rows = sorted(data.get("data") or [], key=lambda item: int(item.get("index") or 0))
    return [list(item.get("embedding") or []) for item in rows]


# ------------------------------------------------------------------ models
_MODELS_CACHE: dict[str, Any] = {"at": 0.0, "items": []}
_MODELS_TTL = 30.0


def _library() -> list[dict]:
    now = time.monotonic()
    if now - _MODELS_CACHE["at"] < _MODELS_TTL:
        return _MODELS_CACHE["items"]
    from backend.models.scanner import scan_all_models

    try:
        items = scan_all_models()
    except Exception:  # noqa: BLE001
        items = []
    _MODELS_CACHE.update(at=now, items=items)
    return items


_COMPANION_ROLES = {"vae", "text_encoder", "encoder", "decoder", "lora"}
_COMPANION_NAME_RE = re.compile(r"(?:^|[^a-z0-9])(?:vae|tae(?:sd|f1|xl|hv)?|text[-_]?encoder|clip[-_]?[lg]|t5[-_]?xxl|umt5)(?:[^a-z0-9]|$)", re.I)


def _model_type(item: dict) -> str:
    """v1.6.1a: "llm" only for GGUF language models (not projectors).

    Image / diffusion checkpoints are "image"; VAE, text encoder, decoder and LoRA companions
    are "other"; embedding models stay "embedding".
    """
    caps = {str(c).lower() for c in (item.get("capabilities") or [])}
    filename = str(item.get("filename") or Path(str(item.get("path") or "")).name).lower()
    role = str(item.get("diffusion_role") or "").lower()
    if "embedding" in caps:
        return "embedding"
    if item.get("is_projector") or "projector" in caps or "mmproj" in filename:
        return "other"
    if role in _COMPANION_ROLES or _COMPANION_NAME_RE.search(filename):
        return "other"
    if role:
        return "image"
    if item.get("kind") == "diffusion" or item.get("is_diffusion"):
        return "image"
    if not filename.endswith(".gguf"):
        return "image" if filename.endswith((".safetensors", ".ckpt", ".sft")) else "other"
    return "llm"


async def models() -> list[dict]:
    from backend.runner.manager import running_servers

    out: list[dict] = []
    seen: set[str] = set()
    loaded_paths: dict[str, Any] = {}
    answering = None
    try:
        from backend.plugins.hooks import answering_server

        answering = answering_server()
    except Exception:  # noqa: BLE001
        answering = None
    servers = list(running_servers())
    if answering and answering.get("server_id"):
        servers.sort(key=lambda rt: 0 if str(rt.id) == str(answering.get("server_id")) else 1)
    for rt in servers:
        if rt.status != "running":
            continue
        mid = rt.model_name or Path(str(rt.model or "")).name or rt.id
        loaded_paths[str(rt.model or "")] = rt
        answering_this = bool(answering and str(rt.id) == str(answering.get("server_id")))
        if mid in seen and not answering_this:
            continue
        seen.add(mid)
        caps = {str(c).lower() for c in (rt.detected_capabilities or [])}
        context = int(answering.get("context") or 0) if answering_this else int(getattr(rt, "context", 0) or 0)
        out.append({
            "id": mid, "name": mid, "type": "embedding" if "embedding" in caps else "llm", "loaded": True,
            "server_id": rt.id, "size_bytes": 0, "context": context or int(getattr(rt, "context", 0) or 0),
        })
    if answering and answering.get("server_id"):
        out.sort(key=lambda item: 0 if str(item.get("server_id")) == str(answering.get("server_id")) else 1)
    library = await asyncio.to_thread(_library)
    for item in library:
        if item.get("is_projector"):
            continue
        name = str(item.get("name") or "")
        if not name:
            continue
        rt = loaded_paths.get(str(item.get("path") or ""))
        if rt is not None:
            for entry in out:
                if entry.get("server_id") == rt.id:
                    entry["size_bytes"] = int(item.get("size_bytes") or 0)
                    entry["context"] = entry["context"] or int(item.get("context_length") or 0)
            continue
        if name in seen:
            continue
        seen.add(name)
        out.append({
            "id": name, "name": name, "type": _model_type(item), "loaded": False, "server_id": None,
            "size_bytes": int(item.get("size_bytes") or 0), "context": int(item.get("context_length") or 0),
        })
    return out


# ------------------------------------------------------------------ status / servers
def _num(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def worker_gpus() -> list[dict]:
    """GPUs of connected (online) cluster workers, from their last heartbeat telemetry (VRAM in MB)."""
    try:
        from backend.cluster import store

        return store.online_worker_gpus()
    except Exception:  # noqa: BLE001
        return []


def system_status() -> dict:
    """Shape documented in plugin_spec.md (ctx.status.system)."""
    from backend.telemetry import get_payload

    cur = (get_payload("all") or {}).get("current") or {}
    host = cur.get("host") or {}
    mem = host.get("memory") or {}
    gpus = []
    for gpu in cur.get("gpus") or []:
        gmem = gpu.get("memory") or {}
        gpus.append({
            "name": gpu.get("name"),
            "vram_used": gmem.get("used_mb"),
            "vram_total": gmem.get("total_mb"),
            "temp": gpu.get("temperature_c"),
            "util": gpu.get("util_percent"),
            "index": gpu.get("index"),
            "power_w": gpu.get("power_w"),
            "power_limit_w": gpu.get("power_limit_w"),
        })
    used, total = _num(mem.get("used_gb")), _num(mem.get("total_gb"))
    return {
        "cpu": _num(host.get("cpu_percent")),
        "ram": {"used": used, "total": total},
        "ram_used": used,
        "ram_total": total,
        "gpus": gpus,
        "worker_gpus": worker_gpus(),
    }


# ------------------------------------------------------------------ media (v1.6.2)
def _media_error(exc: HTTPException, unavailable: str | None = None) -> RuntimeError:
    detail = _detail(exc)
    if exc.status_code == 503:
        return PluginUnavailable(f"{unavailable} ({detail})" if unavailable else detail)
    return PluginCallError(detail, exc.status_code)


def _image_bytes(result: dict) -> bytes:
    import base64

    for item in result.get("data") or []:
        b64 = item.get("b64_json") or str(item.get("url") or "").split("base64,", 1)[-1]
        if b64:
            return base64.b64decode(b64)
    raise PluginCallError("Anvil's image engine returned no image.", 502)


def _image_ready() -> None:
    from backend.engines import registry
    from backend.engines.runners import resolve_image_server

    try:
        server = resolve_image_server(None)
    except Exception:  # noqa: BLE001
        server = None
    if server is None and not (registry.find_binary("image") and registry.find_model("image")):
        raise PluginUnavailable("No image model is running in Anvil. Start a diffusion server or set an image model in Image Generation.")


async def image(plugin_id: str, body: dict[str, Any]) -> bytes:
    """Same path as POST /v1/images/generations (and /v1/images/edits when ``image`` / ``_init_image_bytes`` is set)."""
    from backend.media import service

    _image_ready()
    body = dict(body)
    body.setdefault("n", 1)
    body["response_format"] = "b64_json"
    try:
        result = await service.generate(body, prompt_mode="original", source=f"plugin:{plugin_id}")
    except HTTPException as exc:
        raise _media_error(exc) from None
    return _image_bytes(result)


async def transcribe(audio: bytes, fmt: str = "wav", language: str | None = None) -> str:
    from backend.engines.runners import transcribe as _transcribe

    try:
        result = await _transcribe(bytes(audio), f"audio.{(fmt or 'wav').strip('.').lower()}", language=language, response_format="text")
    except HTTPException as exc:
        raise _media_error(exc, "Speech-to-text needs the whisper.cpp engine; install and set it up in Multi-Modal Engines") from None
    return result if isinstance(result, str) else str((result or {}).get("text") or "")


async def speak(text: str, voice: str | None = None, fmt: str = "wav") -> bytes:
    from backend.engines.runners import speak as _speak

    try:
        audio, _media = await _speak(str(text or ""), voice=None if voice in (None, "", "default") else voice, response_format=fmt or "wav")
    except HTTPException as exc:
        raise _media_error(exc, "Text-to-speech needs the Piper or Kokoro engine; install and set it up in Multi-Modal Engines") from None
    return audio


def _voice_rows(items: list[dict], backend: str) -> list[dict]:
    return [{"id": v.get("id"), "name": v.get("label") or v.get("name") or v.get("id"), "active": bool(v.get("active")),
             "installed": v.get("installed"), "backend": backend,
             "language": v.get("language") or v.get("locale") or v.get("lang") or ""} for v in items or []]


async def tts_voices_async() -> list[dict]:
    """ctx.tts_voices(): the active plugin TTS backend's voices (v1.6.2g), else Piper / Kokoro."""
    from backend.engines import registry, tts_providers

    provider = registry.tts_plugin_provider()
    if provider is not None:
        return _voice_rows(await tts_providers.voices_async(provider), provider.key)
    return tts_voices()


def tts_voices() -> list[dict]:
    from backend.engines import registry, tts_providers, voices

    provider = registry.tts_plugin_provider()
    if provider is not None:
        return _voice_rows(tts_providers.voices(provider), provider.key)
    if not registry.find_binary("tts"):
        raise PluginUnavailable("Text-to-speech needs the Piper or Kokoro engine; install and set it up in Multi-Modal Engines.")
    payload = voices.voices_payload()
    return [{"id": v.get("id"), "name": v.get("label") or v.get("name") or v.get("id"), "active": bool(v.get("active")),
             "installed": v.get("installed"), "backend": payload.get("backend"),
             "language": v.get("language") or v.get("locale") or v.get("lang") or ""} for v in payload.get("voices") or []]


def servers_status() -> list[dict]:
    from backend.runner.manager import list_runtimes

    stats: dict[str, Any] = {}
    try:
        from backend import throughput

        raw = throughput.live_stats() or {}
        stats = {str(k): v for k, v in raw.items() if isinstance(v, dict)} if isinstance(raw, dict) else {}
    except Exception:  # noqa: BLE001
        stats = {}
    out = []
    for item in list_runtimes():
        sid = str(item.get("id"))
        live = stats.get(sid) or {}
        active = live.get("active_requests")
        if active is None:
            active = live.get("busy_slots")
        try:
            active_requests = 0 if active is None else int(active)
        except (TypeError, ValueError):
            active_requests = 0
        out.append({
            "id": sid, "name": item.get("name"), "model": item.get("model_name") or item.get("model"),
            "state": item.get("status"), "port": item.get("port"), "kind": item.get("kind") or "llama",
            "tok_s": live.get("tokens_per_sec"),
            "pp_tps": live.get("prompt_tokens_per_sec"),
            "active_requests": active_requests,
        })
    return out


def workers_status() -> list[dict]:
    try:
        from backend.cluster import store

        return [store.public(item) for item in store.all_workers()]
    except Exception:  # noqa: BLE001
        return []


def _saved_start_body(server_id: str):
    from backend import servers_store
    from backend.runner.manager import ServerStartBody, get_runtime

    cfg = servers_store.get_config(server_id)
    payload = dict((cfg or {}).get("start_payload") or {})
    if not payload:
        rt = get_runtime(server_id)
        payload = dict((rt.config if rt else {}) or {})
    if not payload:
        raise PluginCallError("That server has never been started from Anvil, so there are no saved start settings.", 404)
    payload["id"] = server_id
    return ServerStartBody(**{k: v for k, v in payload.items() if k in ServerStartBody.model_fields})


async def server_start(server_id: str) -> dict:
    from backend.runner.manager import start_server

    try:
        return await start_server(server_id, _saved_start_body(server_id))
    except HTTPException as exc:
        raise PluginCallError(_detail(exc), exc.status_code) from None


async def server_stop(server_id: str) -> dict:
    from backend.runner.manager import stop_server

    try:
        return await stop_server(server_id)
    except HTTPException as exc:
        raise PluginCallError(_detail(exc), exc.status_code) from None


async def server_apply_preset(server_id: str, preset: str) -> dict:
    from backend.presets import BUILTIN, list_presets
    from backend.runner.manager import ServerStartBody, start_server

    values: dict = {}
    name = str(preset or "").strip()
    if name in BUILTIN:
        builtin = {
            "coding": {"temperature": 0.2, "context": 16384},
            "creative": {"temperature": 0.85, "context": 8192},
            "low-vram": {"temperature": 0.7, "context": 4096},
        }
        values = dict(builtin[name])
    else:
        match = next((item for item in list_presets() if str(item.get("id")) == name or item.get("name") == name), None)
        if not match:
            raise PluginCallError("Preset not found.", 404)
        values = dict(match.get("values") or {})
    body = _saved_start_body(server_id)
    payload = body.model_dump()
    for key, value in values.items():
        if key in ServerStartBody.model_fields:
            payload[key] = value
    from backend.runner.manager import get_runtime, stop_server

    runtime = get_runtime(server_id)
    try:
        if runtime is not None and runtime.status in {"running", "loading"}:
            await stop_server(server_id)
        result = await start_server(server_id, ServerStartBody(**payload))
    except HTTPException as exc:
        raise PluginCallError(_detail(exc), exc.status_code) from None
    if isinstance(result, dict) and result.get("already"):
        raise PluginCallError("Preset was saved but the running server was not restarted.", 500)
    timeout = _preset_timeout()
    deadline = time.monotonic() + timeout
    started = get_runtime(server_id)
    while started is not None and started.status == "loading" and time.monotonic() < deadline:
        await asyncio.sleep(0.2)
        started = get_runtime(server_id)
    if started is None or started.status != "running":
        detail = ""
        if started is not None:
            detail = str(getattr(started, "error", "") or getattr(started, "status_text", "") or started.status)
        raise PluginCallError(detail or "Preset start failed. The server is not running.", 500)
    if isinstance(result, dict):
        result = dict(result)
        result["server"] = started.public()
        result["status"] = started.status
    return result


def _preset_timeout() -> float:
    from backend.config import get_setting

    try:
        value = float(get_setting("preset_start_timeout_seconds", "600") or 600)
    except (TypeError, ValueError):
        value = 600.0
    return max(30.0, min(3600.0, value))


async def server_switch(server_id: str, model: str) -> dict:
    from backend import switching
    from backend.licensing import feature_allowed

    if not feature_allowed("dynamic_switching"):
        raise PluginCallError("Dynamic model switching is a Pro feature.", 403)
    try:
        return await switching.switch_model(str(model), server_id=server_id, reason="plugin")
    except HTTPException as exc:
        raise PluginCallError(_detail(exc), exc.status_code) from None


def notify(title: str, detail: str = "", kind: str = "info") -> None:
    from backend.telemetry.collector import publish_event

    publish_event({"type": "notification", "title": str(title)[:200], "detail": str(detail)[:500],
                   "kind": kind if kind in {"info", "warning", "error", "success"} else "info"})
