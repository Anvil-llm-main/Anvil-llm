"""The ``ctx`` object handed to every plugin (v1.6.0). See the plugin spec, section 5.

Plugins talk to Anvil only through this object. Every call that touches Anvil checks the
plugin's declared permissions, and Pro-only calls also check the Pro licence in core, whatever
the plugin's manifest says. Errors raised by plugin code are caught and logged by the manager so
one bad plugin can't take Anvil down.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable

from fastapi import APIRouter

from backend.plugins import bridge
from backend.plugins.bridge import PluginCallError, PluginUnavailable

if TYPE_CHECKING:  # pragma: no cover
    from backend.plugins.manager import PluginRecord

_CHAT_EXTRA = {"top_p", "top_k", "stop", "seed", "repeat_penalty", "tool_choice"}
BACKOFF = (1, 2, 5, 10, 30)
_CLEAN_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT", "WINDIR", "COMSPEC", "USER")
_SECRET_ENV_KEYS = ("LLAMA_API_KEY", "ANVIL_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _process_env(clean_env: bool) -> dict[str, str]:
    """Environment for a plugin subprocess. ``clean_env`` keeps only a small safe set."""
    if clean_env:
        full = {key: os.environ[key] for key in _CLEAN_ENV_KEYS if os.environ.get(key)}
        if "PATH" not in full:
            full["PATH"] = r"C:\Windows\System32" if sys.platform == "win32" else "/usr/bin:/bin"
    else:
        full = dict(os.environ)
    for key in _SECRET_ENV_KEYS:
        full.pop(key, None)
    return full


def _resource_preexec(memory_mb: int | None, cpu_seconds: int | None):
    """Linux rlimits applied in the child. None on Windows or when no limit was asked for."""
    mem = int(memory_mb or 0)
    cpu = int(cpu_seconds or 0)
    if sys.platform == "win32" or (mem <= 0 and cpu <= 0):
        return None

    def _apply() -> None:
        import resource

        if mem > 0:
            limit = mem * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        if cpu > 0:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))

    return _apply

__all__ = ["PluginContext", "PluginUnavailable", "PluginCallError", "Listener"]


class PluginLog:
    """``ctx.log``: logging-style methods (``%`` args allowed), tagged [plugin:<id>]."""

    def __init__(self, record: "PluginRecord") -> None:
        self._record = record
        self._logger = logging.getLogger(f"anvil.plugin.{record.id}")

    def _emit(self, level: str, msg: Any, *args: Any) -> None:
        try:
            text = (str(msg) % args) if args else str(msg)
        except Exception:  # noqa: BLE001
            text = f"{msg} {args}"
        text = text[:2000]
        self._record.add_log(level, text)
        getattr(self._logger, level.lower() if level != "WARN" else "warning", self._logger.info)(f"[plugin:{self._record.id}] {text}")
        if level in {"WARN", "ERROR"}:
            try:
                from backend.runner.manager import append_log

                append_log(level, f"plugin:{self._record.id}", "plugins", text)
            except Exception:  # noqa: BLE001
                pass

    def debug(self, msg: Any, *args: Any) -> None:
        self._emit("DEBUG", msg, *args)

    def info(self, msg: Any, *args: Any) -> None:
        self._emit("INFO", msg, *args)

    def warning(self, msg: Any, *args: Any) -> None:
        self._emit("WARN", msg, *args)

    warn = warning

    def error(self, msg: Any, *args: Any) -> None:
        self._emit("ERROR", msg, *args)

    def exception(self, msg: Any, *args: Any) -> None:
        import traceback

        self._emit("ERROR", f"{msg}\n{traceback.format_exc(limit=6)}", *args)


class KV:
    """``ctx.kv``: small JSON key-value store in the plugin's data folder."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def _read(self) -> dict:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._read().get(str(key), default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            data = self._read()
            data[str(key)] = value
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, self._path)

    def delete(self, key: str) -> None:
        with self._lock:
            data = self._read()
            if str(key) in data:
                data.pop(str(key))
                tmp = self._path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
                os.replace(tmp, self._path)

    def all(self) -> dict:
        with self._lock:
            return dict(self._read())


class Listener:
    """Handle returned by ``ctx.serve_http`` / ``ctx.serve_tcp``."""

    def __init__(self, ctx: "PluginContext", kind: str, host: str, port: int) -> None:
        self._ctx = ctx
        self.kind = kind
        self.host = host
        self.port = port
        self._stop: Callable[[], Any] | None = None
        self.stopped = False

    async def stop(self) -> None:
        if self.stopped:
            return
        self.stopped = True
        try:
            if self._stop is not None:
                await self._stop()
        finally:
            self._ctx._listeners.discard(self)

    def public(self) -> dict:
        return {"kind": self.kind, "host": self.host, "port": self.port}


def _quiet_uvicorn_server(config):
    import uvicorn

    class _PluginServer(uvicorn.Server):
        # Never touch the process signal handlers: Anvil's own server owns them.
        def install_signal_handlers(self) -> None:  # pragma: no cover - older uvicorn
            return None

        @contextlib.contextmanager
        def capture_signals(self):  # uvicorn >= 0.29
            yield

    return _PluginServer(config)


class _Status:
    def __init__(self, ctx: "PluginContext") -> None:
        self._ctx = ctx

    async def system(self) -> dict:
        self._ctx._need("status")
        return await asyncio.to_thread(bridge.system_status)

    async def servers(self) -> list[dict]:
        self._ctx._need("servers.read")
        return bridge.servers_status()

    async def workers(self) -> list[dict]:
        self._ctx._need("servers.read")
        return await asyncio.to_thread(bridge.workers_status)

    async def generation(self) -> dict:
        """Last generation stats. No prompt or reply text. Needs ``status``."""
        self._ctx._need("status")
        from backend import throughput

        return throughput.last_generation()

    def publish_temps(self, entries: list[dict]) -> int:
        """v1.6.2j: show temperatures on the dashboard Telemetry card.

        ``entries``: ``[{"label": "Inlet", "temp_c": 22, "warn_c": 35, "crit_c": 42}, ...]``.
        Entries expire about 60 s after the last publish unless refreshed. Needs ``status``.
        """
        self._ctx._need("status")
        from backend.telemetry import collector

        return collector.publish_plugin_temps(self._ctx._record.id, list(entries or []))

    def publish_stats(self, label: str, items: list[dict], *, state: str = "active") -> int:
        """v1.8.0g: show a subtle stats pill under Usage on the Telemetry card.

        ``items``: ``[{"value": "12", "label": "saved", "accent": True}, ...]`` (up to 6).
        No permission check — this is display-only, so existing plugins can publish without a
        manifest change. Stats stay until the plugin stops, is disabled, or unloads.
        """
        from backend.telemetry import collector

        return collector.publish_plugin_stats(self._ctx._record.id, label, list(items or []), state=state)


class _Servers:
    def __init__(self, ctx: "PluginContext") -> None:
        self._ctx = ctx

    async def start(self, server_id: str) -> dict:
        self._ctx._need("servers.control")
        return await bridge.server_start(str(server_id))

    async def stop(self, server_id: str) -> dict:
        self._ctx._need("servers.control")
        return await bridge.server_stop(str(server_id))

    async def switch_model(self, server_id: str, model: str) -> dict:
        self._ctx._need("servers.control")
        return await bridge.server_switch(str(server_id), str(model))

    async def list_presets(self) -> dict:
        """``{"builtin": [...], "presets": [...]}``. Needs ``servers.read``."""
        self._ctx._need("servers.read")
        from backend.presets import BUILTIN, list_presets

        return {"builtin": list(BUILTIN), "presets": list_presets()}

    async def apply_preset(self, server_id: str, preset: str) -> dict:
        """Apply a saved or built-in preset through the dashboard start path. Needs ``servers.control``."""
        self._ctx._need("servers.control")
        return await bridge.server_apply_preset(str(server_id), str(preset))


class _Storage:
    """v1.6.2d: read-only folder browser for mounted shares (permission ``storage.read``)."""

    def __init__(self, ctx: "PluginContext") -> None:
        self._ctx = ctx

    async def roots(self) -> dict:
        """Allowed roots: ``{"roots": [{name, path, read_only, mounted}], "message"?}``."""
        self._ctx._need("storage.read")
        from backend.storage import browse

        return await asyncio.to_thread(browse.list_roots)

    async def browse(self, path: str | None = None) -> dict:
        """Subfolders of *path* (``{path, name, parent, root, dirs, truncated}``); no path = roots.

        Raises ``backend.storage.browse.BrowseError`` (``status`` 400/403/404, ``message``).
        """
        self._ctx._need("storage.read")
        from backend.storage import browse

        return await asyncio.to_thread(browse.browse, path)


class PluginContext:
    def __init__(self, record: "PluginRecord", manager: Any) -> None:
        from backend import __version__
        from backend import config

        self._record = record
        self._manager = manager
        self.id: str = record.id
        self.version: str = record.manifest["version"]
        self.anvil_version: str = __version__
        self.data_dir: Path = Path(config.DATA_DIR) / "plugin_data" / record.id
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.kv = KV(self.data_dir / "kv.json")
        self.log = PluginLog(record)
        self.router = APIRouter()
        self._public_router = APIRouter()
        self._has_public = False
        self.stopping = asyncio.Event()
        self.status = _Status(self)
        self.servers = _Servers(self)
        self.storage = _Storage(self)
        self._handlers: dict[str, list[Callable]] = {}
        self._inference_routes: list[dict[str, Any]] = []
        self._tasks: set[asyncio.Task] = set()
        self._listeners: set[Listener] = set()
        self._processes: set[asyncio.subprocess.Process] = set()
        self._http = None

    # -------------------------------------------------------------- identity / helpers
    @property
    def is_pro(self) -> bool:
        """True only for a signed Pro plugin on a machine with a valid Pro licence."""
        return self._record.effective_tier == "pro" and self._manager.licence_is_pro()

    @property
    def settings(self):
        return MappingProxyType(self._manager.settings_for(self.id, include_secrets=True))

    def _need(self, permission: str) -> None:
        if permission not in self._record.manifest["permissions"]:
            raise PermissionError(f"Plugin {self.id} did not declare the '{permission}' permission in plugin.json.")

    def _need_pro_core(self, what: str) -> None:
        if not self._manager.licence_is_pro():
            raise PluginUnavailable(f"{what} needs a Pro licence.")

    # -------------------------------------------------------------- events
    def on(self, event: str, handler: Callable) -> None:
        self._handlers.setdefault(str(event), [])
        if handler not in self._handlers[str(event)]:
            self._handlers[str(event)].append(handler)

    def off(self, event: str, handler: Callable) -> None:
        items = self._handlers.get(str(event)) or []
        if handler in items:
            items.remove(handler)

    async def _dispatch(self, event: str, payload: dict) -> None:
        for handler in list(self._handlers.get(event) or []):
            try:
                result = handler(dict(payload))
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=60)
            except Exception as exc:  # noqa: BLE001
                self.log.error("event handler for %s failed: %s", event, exc)

    # -------------------------------------------------------------- models
    async def chat(self, messages: list[dict] | None = None, model: str = "default", max_tokens: int | None = 512,
                   temperature: float | None = 0.7, stream: bool = False, tools: list | None = None,
                   response_format: dict | None = None, second_slot: bool = False,
                   time_context: bool | None = None, timezone: str | None = None, **kwargs: Any):
        self._need("chat")
        unknown = set(kwargs) - _CHAT_EXTRA
        if unknown:
            raise TypeError(f"ctx.chat() got unexpected keyword(s): {', '.join(sorted(unknown))}")
        body: dict[str, Any] = {"messages": list(messages or []), "stream": bool(stream)}
        if model and model != "default":
            body["model"] = str(model)
        if max_tokens is not None:
            body["max_tokens"] = int(max_tokens)
        if temperature is not None:
            body["temperature"] = float(temperature)
        if tools:
            body["tools"] = tools
        if response_format is not None:
            body["response_format"] = response_format
        body.update({k: v for k, v in kwargs.items() if v is not None})
        if second_slot:
            body["_anvil_second_slot"] = True
        if time_context is not None:
            body["anvil_time_context"] = bool(time_context)
        if timezone:
            body["anvil_timezone"] = str(timezone)
        return await bridge.chat(self.id, body)

    async def second_slot(self, model: str = "default") -> dict:
        """Whether the server this chat would use has a working second slot.

        Needs ``chat``. Returns ``{"available": bool, "size": int, "server_id": str, "reason": str}``.
        ``available`` is False and ``reason`` is ``"no second slot"`` when the feature is off,
        the engine is not llama.cpp, or the build lacks the flags. Never raises for those cases.
        """
        self._need("chat")
        return await bridge.second_slot(self.id, model)

    async def embed(self, texts: list[str] | str, model: str = "default") -> list[list[float]]:
        self._need("embeddings")
        if isinstance(texts, str):
            texts = [texts]
        return await bridge.embed(self.id, list(texts), model)

    async def image(self, prompt: str, size: str = "1024x1024", **kwargs: Any) -> bytes:
        """PNG bytes from Anvil's built-in image engine (same as POST /v1/images/generations)."""
        self._need("images")
        self._need_pro_core("Image generation")
        body = {k: v for k, v in kwargs.items() if v is not None}
        body.update(prompt=str(prompt or ""), size=str(size or "1024x1024"))
        return await bridge.image(self.id, body)

    async def image_edit(self, image: bytes, prompt: str, size: str | None = None, strength: float | None = None,
                         **kwargs: Any) -> bytes:
        """img2img / edit (same as POST /v1/images/edits). Returns PNG bytes."""
        self._need("images")
        self._need_pro_core("Image generation")
        if not image:
            raise ValueError("ctx.image_edit() needs the source picture as bytes.")
        body = {k: v for k, v in kwargs.items() if v is not None}
        body.update(prompt=str(prompt or ""), _init_image_bytes=bytes(image))
        if size:
            body["size"] = str(size)
        if strength is not None:
            body["strength"] = float(strength)
        return await bridge.image(self.id, body)

    async def stt(self, audio: bytes, format: str = "wav", language: str | None = None) -> str:  # noqa: A002
        self._need("speech")
        self._need_pro_core("Speech-to-text")
        return await bridge.transcribe(audio, format, language)

    async def tts(self, text: str, voice: str = "default", format: str = "wav") -> bytes:  # noqa: A002
        self._need("speech")
        self._need_pro_core("Text-to-speech")
        return await bridge.speak(text, voice, format)

    async def tts_voices(self) -> list[dict]:
        self._need("speech")
        self._need_pro_core("Text-to-speech")
        return await bridge.tts_voices_async()

    def register_tts_provider(self, label: str, synthesize: Callable, list_voices: Callable | None = None,
                              id: str | None = None, default_voice: str | None = None) -> str:  # noqa: A002
        """Offer this plugin's own TTS engine as an Anvil Text-to-Speech backend (v1.6.2g).

        While the plugin runs, the backend (key ``plugin:<plugin id>``, or ``plugin:<plugin id>:<id>``)
        is listed beside Piper and Kokoro in Multi-Modal Engines; when selected, /v1/audio/speech, the
        test box and every plugin's ctx.tts() / ctx.tts_voices() use it. It is removed automatically when
        the plugin stops, is disabled or reloads (Anvil then falls back to Piper / Kokoro).

        ``synthesize(text, voice=None, format="wav", speed=None)`` returns audio bytes (or
        ``(bytes, media_type)``); ``list_voices()`` returns a list of ``{"id", "label", "language"}``
        dicts or voice id strings. Either may be sync or async. No extra permission is needed: a
        plugin can only register its own code. Returns the backend key.
        """
        from backend.engines import tts_providers

        key = tts_providers.register(self.id, label, synthesize, list_voices=list_voices, provider_id=id,
                                     default_voice=default_voice)
        self.log.info("registered Text-to-Speech backend %s (%s)", key, label)
        return key

    def unregister_tts_provider(self, id: str | None = None) -> bool:  # noqa: A002
        """Remove a TTS backend this plugin registered (all of them happens automatically on stop)."""
        from backend.engines import tts_providers

        key = tts_providers.make_key(self.id, id)
        provider = tts_providers.get(key)
        if provider is None or provider.owner != self.id:
            return False
        return tts_providers.unregister(key)

    async def models(self) -> list[dict]:
        self._need("models")
        return await bridge.models()

    # -------------------------------------------------------------- tools
    def tool(self, name: str, description: str = "", parameters: dict | None = None, read_only: bool = True):
        def decorator(fn: Callable) -> Callable:
            self.register_tool(name, fn, description=description, parameters=parameters, read_only=read_only)
            return fn

        return decorator

    def register_tool(self, name: str, fn: Callable, *, description: str = "", parameters: dict | None = None,
                      read_only: bool = True) -> str:
        """Functional form of ``@ctx.tool`` (for tools discovered at runtime). Returns the full name.

        Registering a name this plugin already registered replaces it and emits ``tools_changed``.
        """
        self._need("tools")
        from backend.plugins import tools

        return tools.register(self.id, name, fn, description=description, parameters=parameters, read_only=read_only)

    def update_tool(self, name: str, *, description: str | None = None, parameters: dict | None = None,
                    read_only: bool | None = None, fn: Callable | None = None) -> str:
        """Replace this plugin's live tool (description, schema or handler) without a restart."""
        self._need("tools")
        from backend.plugins import tools

        return tools.update(self.id, name, description=description, parameters=parameters, read_only=read_only, fn=fn)

    def remove_tool(self, name: str) -> None:
        from backend.plugins import tools

        tools.remove(self.id, name)

    async def tools(self) -> list[dict]:
        """Every tool currently offered to models (namespaced, sorted). No permission: the list is already public to models."""
        from backend.plugins import tools as registry

        return registry.catalog()

    async def call_tool(self, name: str, args: dict | None = None) -> Any:
        """Invoke a registered tool through the same path as /v1 tool calling.

        Raises ``ToolNotFound``, ``ToolValidation`` (message lists the current parameter names,
        types and defaults) or ``ToolFailed``. Write tools (``read_only=False``) still need the
        owner's approval setting. No extra permission: a plugin can only call tools models can call.
        """
        from backend.plugins import tools as registry

        return await registry.dispatch(name, args or {}, caller_plugin=self.id)

    def current_request(self) -> dict | None:
        """Current chat request ids, or None outside a chat request."""
        from backend.plugins.chat_meta import current_state

        state = current_state()
        if state is None:
            return None
        return {
            "request_id": state.request_id,
            "conversation_id": state.conversation_id,
            "conversation_key": state.conversation_key,
            "owner_scope": state.owner_scope,
        }

    def conversation_key(self, owner_scope: str, conversation_id: str | None) -> str:
        """Owner-scoped key for a conversation_id, matching the key sent to before_chat."""
        import hashlib

        owner = str(owner_scope or "local").strip() or "local"
        raw = str(conversation_id or "")[:512]
        return hashlib.sha256(f"{owner}\0{raw}".encode("utf-8")).hexdigest()

    def set_response_metadata(self, data: dict) -> None:
        """Store JSON metadata for the current chat request. Emitted as anvil_metadata.<plugin id>."""
        from backend.plugins.chat_meta import set_response_metadata

        set_response_metadata(self.id, data)

    # -------------------------------------------------------------- routes
    def inference_route(self, path: str, methods: list[str] | None = None):
        """Routes under /v1/plugins/<id>/<path>, protected by the inference API key."""
        clean = str(path or "").strip().strip("/")
        if not clean or ".." in clean or clean.startswith("/"):
            raise ValueError("inference_route path must be a relative path.")
        chosen = [str(item).upper() for item in (methods or ["GET"])]
        allowed = {"GET", "POST", "PATCH", "PUT", "DELETE"}
        if not chosen or any(item not in allowed for item in chosen):
            raise ValueError("inference_route methods must be GET, POST, PATCH, PUT, or DELETE.")

        def decorator(handler):
            if not hasattr(self, "_inference_routes") or isinstance(self._inference_routes, dict):
                self._inference_routes = []
            self._inference_routes.append({"path": clean, "methods": chosen, "handler": handler})
            return handler

        return decorator

    def public_route(self, path: str, methods: list[str] | None = None, **kwargs: Any):
        """Route without Anvil login at /api/plugins/<id>/public<path>. Check a secret yourself."""
        self._need("routes.public")
        self._has_public = True
        return self._public_router.api_route(path, methods=methods or ["GET"], **kwargs)

    # -------------------------------------------------------------- background work
    def background(self, fn: Callable, *args: Any) -> asyncio.Task:
        async def runner() -> None:
            attempt = 0
            while not self.stopping.is_set():
                started = time.monotonic()
                try:
                    params = [p for p in inspect.signature(fn).parameters.values()
                              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
                    call_args = args if args or not params else (self,)
                    result = fn(*call_args)
                    if inspect.isawaitable(result):
                        await result
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    if time.monotonic() - started > 120:
                        attempt = 0
                    delay = BACKOFF[min(attempt, len(BACKOFF) - 1)]
                    attempt += 1
                    self.log.error("background task crashed (%s); restarting in %ss", exc, delay)
                    if await self._wait_stopping(delay):
                        return

        task = asyncio.get_running_loop().create_task(runner(), name=f"plugin:{self.id}:bg")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _wait_stopping(self, seconds: float) -> bool:
        try:
            await asyncio.wait_for(self.stopping.wait(), timeout=max(0.0, float(seconds)))
            return True
        except asyncio.TimeoutError:
            return False

    async def sleep(self, seconds: float) -> bool:
        """Sleep, returning early (True) if the plugin is stopping."""
        return await self._wait_stopping(seconds)

    # -------------------------------------------------------------- own ports
    async def serve_http(self, app: Any, host: str = "127.0.0.1", port: int = 0) -> Listener:
        self._need("listen")
        import uvicorn

        family = socket.AF_INET6 if ":" in str(host) else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            if sys.platform != "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((str(host), int(port)))
            sock.listen(128)
            sock.setblocking(False)
        except OSError:
            sock.close()
            raise
        real_port = sock.getsockname()[1]
        config = uvicorn.Config(app, lifespan="off", log_level="warning", access_log=False)
        server = _quiet_uvicorn_server(config)
        task = asyncio.get_running_loop().create_task(server.serve(sockets=[sock]), name=f"plugin:{self.id}:http:{real_port}")
        for _ in range(100):
            if server.started or task.done():
                break
            await asyncio.sleep(0.05)
        if task.done():
            sock.close()
            exc = task.exception() if not task.cancelled() else None
            raise OSError(f"HTTP listener on {host}:{port} did not start: {exc}")
        listener = Listener(self, "http", str(host), int(real_port))

        async def _stop() -> None:
            server.should_exit = True
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=5)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                server.force_exit = True
                task.cancel()
            with contextlib.suppress(OSError):
                sock.close()

        listener._stop = _stop
        self._listeners.add(listener)
        self.log.info("listening (HTTP) on %s:%s", host, real_port)
        return listener

    async def serve_tcp(self, handler: Callable, host: str = "127.0.0.1", port: int = 0) -> Listener:
        self._need("listen")

        async def safe(reader, writer):
            try:
                await handler(reader, writer)
            except Exception as exc:  # noqa: BLE001
                self.log.error("TCP handler failed: %s", exc)
            finally:
                with contextlib.suppress(Exception):
                    writer.close()

        server = await asyncio.start_server(safe, host=str(host), port=int(port))
        real_port = server.sockets[0].getsockname()[1] if server.sockets else int(port)
        listener = Listener(self, "tcp", str(host), int(real_port))

        async def _stop() -> None:
            server.close()
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(server.wait_closed(), timeout=3)

        listener._stop = _stop
        self._listeners.add(listener)
        self.log.info("listening (TCP) on %s:%s", host, real_port)
        return listener

    # -------------------------------------------------------------- processes
    async def run_process(self, *args: str, env: dict | None = None, cwd: str | None = None,
                          stdin: int | None = asyncio.subprocess.PIPE, stdout: int | None = asyncio.subprocess.PIPE,
                          stderr: int | None = asyncio.subprocess.PIPE, clean_env: bool = False,
                          memory_mb: int | None = None, cpu_seconds: int | None = None,
                          timeout: float | None = None) -> asyncio.subprocess.Process:
        """Start an external program (permission ``subprocess``). It is stopped when the plugin stops.

        ``clean_env`` starts from a small environment (PATH, HOME, temp) instead of the
        Anvil process environment, and always drops API tokens. ``memory_mb`` and
        ``cpu_seconds`` set Linux ``RLIMIT_AS`` / ``RLIMIT_CPU`` when given. ``timeout``
        kills the process after that many seconds if it is still running.
        """
        self._need("subprocess")
        if not args:
            raise ValueError("run_process needs a program to run")
        full_env = _process_env(clean_env)
        full_env.update({str(k): str(v) for k, v in (env or {}).items()})
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        limits = _resource_preexec(memory_mb, cpu_seconds)
        if limits is not None:
            kwargs["preexec_fn"] = limits
        proc = await asyncio.create_subprocess_exec(*[str(a) for a in args], stdin=stdin, stdout=stdout, stderr=stderr,
                                                    env=full_env, cwd=cwd, **kwargs)
        self._processes.add(proc)
        if timeout is not None and float(timeout) > 0:
            self._watch_process_timeout(proc, float(timeout))
        return proc

    def _watch_process_timeout(self, proc: asyncio.subprocess.Process, seconds: float) -> None:
        async def _watch() -> None:
            try:
                await asyncio.sleep(seconds)
            except asyncio.CancelledError:
                return
            if proc.returncode is None:
                self.log.warning("run_process timed out after %ss; stopping it", seconds)
                with contextlib.suppress(ProcessLookupError, Exception):
                    proc.kill()

        task = asyncio.create_task(_watch())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # -------------------------------------------------------------- misc
    @property
    def http(self):
        self._need("network")
        if self._http is None:
            import httpx

            self._http = httpx.AsyncClient(timeout=30.0, follow_redirects=True,
                                           headers={"User-Agent": f"Anvil-LLM/{self.anvil_version} plugin/{self.id}"})
        return self._http

    async def notify(self, message: str, level: str = "info", detail: str = "") -> None:
        self._need("notify")
        bridge.notify(f"{self._record.manifest['name']}: {message}", detail, level)

    # -------------------------------------------------------------- shutdown (manager only)
    async def _shutdown(self) -> None:
        self.stopping.set()
        for task in list(self._tasks):
            task.cancel()
        for task in list(self._tasks):
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
                await asyncio.wait_for(task, timeout=2)
        for listener in list(self._listeners):
            with contextlib.suppress(Exception):
                await asyncio.wait_for(listener.stop(), timeout=6)
        for proc in list(self._processes):
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, Exception):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3)
                except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                    with contextlib.suppress(ProcessLookupError, Exception):
                        proc.kill()
        self._processes.clear()
        if self._http is not None:
            with contextlib.suppress(Exception):
                await self._http.aclose()
            self._http = None
        from backend.plugins import tools

        tools.clear(self.id)
        with contextlib.suppress(Exception):
            from backend.engines import tts_providers

            if tts_providers.unregister_owner(self.id):
                self.log.info("Text-to-Speech backend removed (plugin stopped); Anvil falls back to Piper / Kokoro")
        self._handlers.clear()

    def listeners(self) -> list[dict]:
        return [item.public() for item in self._listeners]
