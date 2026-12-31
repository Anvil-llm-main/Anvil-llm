"""Plugin ``before_chat`` hook (v1.8.0).

Enabled plugins register with ``ctx.on("before_chat", handler)``. Right before a chat
is sent to llama-server, each handler may inspect the payload and return a new
``messages`` list (or ``{"messages": [...]}``). A handler that raises or times out
is logged and skipped; the messages so far are what get sent.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
from typing import Any

log = logging.getLogger("anvil.plugins")

BEFORE_CHAT_TIMEOUT = 45.0
BEFORE_CHAT_TIMEOUT_MIN = 5
BEFORE_CHAT_TIMEOUT_MAX = 900


def before_chat_timeout() -> float:
    """Seconds a before_chat or route_model hook may run. Read on every call."""
    from backend.config import get_setting

    try:
        value = int(float(get_setting("before_chat_timeout_seconds", str(int(BEFORE_CHAT_TIMEOUT))) or BEFORE_CHAT_TIMEOUT))
    except (TypeError, ValueError):
        value = int(BEFORE_CHAT_TIMEOUT)
    return float(max(BEFORE_CHAT_TIMEOUT_MIN, min(BEFORE_CHAT_TIMEOUT_MAX, value)))
_depth: contextvars.ContextVar[int] = contextvars.ContextVar("anvil_before_chat", default=0)
# None = run every before_chat hook. frozenset({"*"}) = skip all. Otherwise skip those plugin ids.
_skip_before_chat: contextvars.ContextVar[frozenset[str] | None] = contextvars.ContextVar(
    "anvil_skip_before_chat", default=None
)
_SKIP_ALL = frozenset({"*"})
_direct_reply: contextvars.ContextVar[str | None] = contextvars.ContextVar("anvil_before_chat_reply", default=None)
_answering: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("anvil_before_chat_server", default=None)
_shortened: contextvars.ContextVar[bool] = contextvars.ContextVar("anvil_before_chat_shortened", default=False)
_chat_slots: contextvars.ContextVar[int] = contextvars.ContextVar("anvil_chat_slots", default=1)
_props_cache: dict[tuple[str, str], tuple[int, int]] = {}


def answering_server() -> dict[str, Any] | None:
    return _answering.get()


def chat_was_shortened() -> bool:
    return bool(_shortened.get())


def chat_slot_count() -> int:
    return int(_chat_slots.get() or 1)


def _content_size(messages: list) -> int:
    total = 0
    for item in messages:
        if isinstance(item, dict):
            total += len(str(item.get("content") or ""))
    return total


async def per_chat_context(runtime: Any) -> tuple[int, int]:
    """Tokens one chat can use, and slot count. Never raises."""
    configured = int(getattr(runtime, "context", 0) or 0)
    slots = int((getattr(runtime, "config", None) or {}).get("parallel") or getattr(runtime, "parallel", 0) or 1)
    if slots < 1:
        slots = 1
    if getattr(runtime, "emulated", False) or getattr(runtime, "status", "") != "running":
        return (configured // slots if configured else 0), slots
    cache_key = (str(getattr(runtime, "id", "")), f"{getattr(runtime, 'port', '')}:{getattr(runtime, 'model', '')}:{configured}:{slots}")
    cached = _props_cache.get(cache_key)
    if cached:
        return cached
    try:
        import httpx

        from backend.runner.router import _base_url, _headers_for

        base = _base_url(runtime)
        root = base[:-3] if base.endswith("/v1") else base
        async with httpx.AsyncClient(timeout=0.4) as client:
            resp = await client.get(f"{root}/props", headers=_headers_for(runtime))
        if resp.status_code < 400:
            data = resp.json()
            settings = data.get("default_generation_settings") if isinstance(data, dict) else None
            n_ctx = int((settings or {}).get("n_ctx") or 0) if isinstance(settings, dict) else 0
            total_slots = int(data.get("total_slots") or 0) if isinstance(data, dict) else 0
            if n_ctx > 0:
                if total_slots > 0:
                    slots = total_slots
                try:
                    from backend.second_slot import active as second_active

                    if second_active(runtime):
                        main = int(getattr(runtime, "second_slot_main", 1) or 1)
                        per = int(getattr(runtime, "context", 0) or 0) - int(getattr(runtime, "second_slot_tokens", 0) or 0)
                        if main > 0 and per > 0:
                            n_ctx = per // main
                            slots = main
                except Exception:  # noqa: BLE001
                    pass
                _props_cache[cache_key] = (n_ctx, slots)
                return n_ctx, slots
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend.second_slot import active as second_active

        if second_active(runtime):
            main = int(getattr(runtime, "second_slot_main", 1) or 1)
            per = int(getattr(runtime, "context", 0) or 0) - int(getattr(runtime, "second_slot_tokens", 0) or 0)
            if main > 0 and per > 0:
                return per // main, main
    except Exception:  # noqa: BLE001
        pass
    return (configured // slots if configured else 0), slots


def take_direct_reply() -> str | None:
    text = _direct_reply.get()
    _direct_reply.set(None)
    return text


def parse_skip_plugins(header: str | None) -> frozenset[str] | None:
    """Parse ``X-Anvil-Skip-Plugins``. ``*`` / ``all`` skip every before_chat hook."""
    text = str(header or "").strip()
    if not text:
        return None
    ids: list[str] = []
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if item.lower() in {"*", "all"}:
            return _SKIP_ALL
        ids.append(item.lower())
    return frozenset(ids) if ids else None


def bind_before_chat_skip(*, raw: bool = False, header: str | None = None):
    """Set the per-request skip set. ``/v1/raw`` always skips every before_chat hook."""
    if raw:
        return _skip_before_chat.set(_SKIP_ALL)
    return _skip_before_chat.set(parse_skip_plugins(header))


def reset_before_chat_skip(token) -> None:
    _skip_before_chat.reset(token)


def _plugin_skipped(plugin_id: str) -> bool:
    spec = _skip_before_chat.get()
    if not spec:
        return False
    if "*" in spec:
        return True
    return (plugin_id or "").strip().lower() in spec


def _messages_from(result: Any) -> list[dict] | None:
    if isinstance(result, dict) and "messages" in result:
        result = result.get("messages")
    if not isinstance(result, list) or not result:
        return None
    cleaned: list[dict] = []
    for item in result:
        if not isinstance(item, dict) or not isinstance(item.get("role"), str):
            return None
        cleaned.append(dict(item))
    return cleaned


_route_depth: contextvars.ContextVar[int] = contextvars.ContextVar("anvil_route_model", default=0)
_last_route_server: dict[str, str] = {}

_CREDENTIAL_HEADERS = {
    "authorization", "cookie", "x-api-key", "api-key", "proxy-authorization",
}


def safe_headers(headers: Any) -> dict[str, str]:
    out = {}
    try:
        items = headers.items()
    except Exception:  # noqa: BLE001
        return out
    for key, value in items:
        name = str(key).lower()
        if name in _CREDENTIAL_HEADERS or "token" in name or "secret" in name or "key" in name:
            continue
        out[name] = str(value)
    return out


async def apply_route_model(body: dict, headers: Any, session: str, servers: list) -> str | None:
    """Return a model name from route_model handlers, or None."""
    if _route_depth.get() or _plugin_skipped_all():
        return None
    try:
        from backend.plugins.manager import get_manager

        manager = get_manager()
    except Exception as exc:  # noqa: BLE001
        log.warning("route_model skipped (plugin host unavailable): %s", exc)
        return None
    pairs = []
    for rec in list(getattr(manager, "records", {}).values()):
        ctx = getattr(rec, "ctx", None)
        if getattr(rec, "state", "") != "running" or ctx is None:
            continue
        plugin_id = str(getattr(rec, "id", "") or "")
        if _plugin_skipped(plugin_id):
            continue
        for handler in list(getattr(ctx, "_handlers", {}).get("route_model") or []):
            pairs.append((ctx, handler))
    if not pairs:
        return None
    token = _route_depth.set(_route_depth.get() + 1)
    chosen = None
    reason = ""
    try:
        payload = {
            "body": json_copy(body),
            "headers": safe_headers(headers),
            "session": session,
            "servers": servers,
        }
        for ctx, handler in pairs:
            try:
                result = handler(payload)
                if inspect.isawaitable(result):
                    result = await asyncio.wait_for(result, timeout=before_chat_timeout())
            except asyncio.TimeoutError:
                ctx.log.warning("route_model timed out; leaving the request unchanged")
                continue
            except Exception as exc:  # noqa: BLE001
                ctx.log.warning("route_model failed (%s); leaving the request unchanged", exc)
                continue
            name = ""
            if isinstance(result, str):
                name = result.strip()
            elif isinstance(result, dict):
                name = str(result.get("model") or "").strip()
                reason = str(result.get("reason") or "")
            if name:
                chosen = name
                ctx.log.info("route_model chose %s%s", name, f" ({reason})" if reason else "")
    finally:
        _route_depth.reset(token)
    return chosen


def json_copy(body: dict) -> dict:
    import copy

    return copy.deepcopy(body) if isinstance(body, dict) else {}


def _plugin_skipped_all() -> bool:
    spec = _skip_before_chat.get()
    return bool(spec and "*" in spec)


def note_route_server(session: str, server_id: str) -> None:
    previous = _last_route_server.get(session)
    if previous and previous != server_id:
        log.warning("session %s moved from server %s to %s; its cache is lost", session[:12], previous, server_id)
    if session:
        _last_route_server[session] = server_id


async def apply_before_chat(messages: list | None, runtime: Any = None) -> list:
    """Return messages to send. Original list if no hook changes them or a hook fails."""
    original = list(messages or [])
    _shortened.set(False)
    if not original or _depth.get():
        return original
    try:
        from backend.plugins.manager import get_manager

        manager = get_manager()
    except Exception as exc:  # noqa: BLE001
        log.warning("before_chat skipped (plugin host unavailable): %s", exc)
        return original
    pairs: list[tuple[Any, Any]] = []
    for rec in list(getattr(manager, "records", {}).values()):
        ctx = getattr(rec, "ctx", None)
        if getattr(rec, "state", "") != "running" or ctx is None:
            continue
        plugin_id = str(getattr(rec, "id", "") or getattr(ctx, "id", "") or "")
        if _plugin_skipped(plugin_id):
            continue
        for handler in list(getattr(ctx, "_handlers", {}).get("before_chat") or []):
            pairs.append((ctx, handler))
    if runtime is not None:
        try:
            _context_tokens, slots = await per_chat_context(runtime)
            _chat_slots.set(slots)
        except Exception:  # noqa: BLE001
            pass
    if not pairs:
        return original
    token = _depth.set(_depth.get() + 1)
    current = original
    answer_token = None
    try:
        context_tokens, slots = await per_chat_context(runtime) if runtime is not None else (0, 1)
        _chat_slots.set(slots)
        if runtime is not None:
            answer_token = _answering.set({
                "server_id": str(getattr(runtime, "id", "") or ""),
                "model": str(getattr(runtime, "model_name", "") or ""),
                "context": context_tokens,
                "slots": slots,
            })
        for ctx, handler in pairs:
            try:
                payload = {"messages": [dict(item) if isinstance(item, dict) else item for item in current]}
                if runtime is not None:
                    payload["model"] = str(getattr(runtime, "model_name", "") or "")
                    payload["server_id"] = str(getattr(runtime, "id", "") or "")
                    payload["context"] = context_tokens
                try:
                    from backend.plugins.chat_meta import current_state

                    chat_state = current_state()
                except Exception:  # noqa: BLE001
                    chat_state = None
                if chat_state is not None:
                    payload["conversation_id"] = chat_state.conversation_id
                    payload["conversation_key"] = chat_state.conversation_key
                    payload["request_id"] = chat_state.request_id
                    payload["owner_scope"] = chat_state.owner_scope
                    payload["tools"] = list(chat_state.tools)
                result = handler(payload)
                if inspect.isawaitable(result):
                    result = await asyncio.wait_for(result, timeout=before_chat_timeout())
            except asyncio.TimeoutError:
                ctx.log.warning("before_chat timed out; sending the messages unchanged")
                continue
            except Exception as exc:  # noqa: BLE001
                ctx.log.warning("before_chat failed (%s); sending the messages unchanged", exc)
                continue
            if isinstance(result, dict) and isinstance(result.get("reply"), str) and "messages" not in result:
                _direct_reply.set(result["reply"])
                return current
            replacement = _messages_from(result)
            if replacement is not None:
                current = replacement
        if len(current) < len(original) or _content_size(current) < _content_size(original):
            _shortened.set(True)
    finally:
        if answer_token is not None:
            _answering.reset(answer_token)
        _depth.reset(token)
    return current


async def request_release_vram(gpu_index: int | None = None, reason: str = "") -> None:
    """v1.8.1h: best-effort GPU plugin unload before Anvil needs the card. Never raises."""
    try:
        from backend.plugins.manager import get_manager

        await get_manager().release_vram(gpu_index=gpu_index, reason=reason)
    except Exception as exc:  # noqa: BLE001
        log.warning("release_vram skipped: %s", exc)
