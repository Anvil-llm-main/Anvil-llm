"""Per-request plugin metadata for /v1 chat responses."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import logging
import uuid
from typing import Any

log = logging.getLogger("anvil.plugins")

AFTER_CHAT_TIMEOUT = 5.0
AFTER_CHAT_TIMEOUT_MIN = 1
AFTER_CHAT_TIMEOUT_MAX = 60

_state: contextvars.ContextVar["ChatRequestState | None"] = contextvars.ContextVar("anvil_chat_request", default=None)
_inner: contextvars.ContextVar[bool] = contextvars.ContextVar("anvil_chat_inner", default=False)


class ChatRequestState:
    def __init__(self) -> None:
        self.metadata: dict[str, Any] = {}
        self.conversation_id: str | None = None
        self.conversation_key = ""
        self.request_id = ""
        self.owner_scope = ""
        self.tools: list[Any] = []
        self.usage: dict[str, Any] | None = None
        self.stream = False
        self.model = ""
        self.server_id = ""
        self.context = 0
        self.after_done = False


def current_state() -> ChatRequestState | None:
    return _state.get()


def begin_chat_request(request: Any, body: dict[str, Any] | None, *, stream: bool) -> ChatRequestState:
    from backend.session_key import request_user, session_key

    body = body if isinstance(body, dict) else {}
    state = ChatRequestState()
    state.conversation_id = conversation_id_from(getattr(request, "headers", None), body)
    state.owner_scope = request_user(request)
    state.conversation_key = session_key(headers=getattr(request, "headers", None), body=body, user=state.owner_scope)
    state.request_id = uuid.uuid4().hex
    try:
        request.state.anvil_chat = state
        request.state.owner_scope = state.owner_scope
    except Exception:  # noqa: BLE001
        pass
    tools = body.get("tools")
    state.tools = list(tools) if isinstance(tools, list) else []
    state.stream = bool(stream)
    state.model = str(body.get("model") or "")
    _state.set(state)
    return state


def conversation_id_from(headers: Any, body: dict[str, Any] | None) -> str | None:
    header = ""
    try:
        header = str((headers.get("x-anvil-session") if headers is not None else "") or "").strip()
    except Exception:  # noqa: BLE001
        header = ""
    if header:
        return header[:512]
    user = str((body or {}).get("user") or "").strip()
    return user[:512] if user else None


def set_response_metadata(plugin_id: str, data: dict) -> None:
    if not isinstance(data, dict):
        raise TypeError("set_response_metadata() needs a dict.")
    json.dumps(data)
    state = current_state()
    if state is None or _inner.get():
        return
    state.metadata[str(plugin_id)] = data


def note_usage(payload: Any) -> None:
    state = current_state()
    if state is None or not isinstance(payload, dict):
        return
    usage = payload.get("usage")
    if isinstance(usage, dict):
        state.usage = usage


def after_chat_timeout() -> float:
    from backend.config import get_setting

    try:
        value = float(get_setting("after_chat_timeout_seconds", str(AFTER_CHAT_TIMEOUT)) or AFTER_CHAT_TIMEOUT)
    except (TypeError, ValueError):
        value = AFTER_CHAT_TIMEOUT
    return max(float(AFTER_CHAT_TIMEOUT_MIN), min(float(AFTER_CHAT_TIMEOUT_MAX), value))


async def apply_after_chat(runtime: Any = None) -> None:
    from backend.plugins import hooks

    state = current_state()
    if state is None or state.after_done or _inner.get() or hooks._depth.get():
        return
    state.after_done = True
    if runtime is not None:
        state.server_id = str(getattr(runtime, "id", "") or state.server_id)
        state.model = str(getattr(runtime, "model_name", "") or state.model)
        try:
            context_tokens, _slots = await hooks.per_chat_context(runtime)
            state.context = int(context_tokens or 0)
        except Exception:  # noqa: BLE001
            pass
    try:
        from backend.plugins.manager import get_manager

        manager = get_manager()
    except Exception as exc:  # noqa: BLE001
        log.warning("after_chat skipped (plugin host unavailable): %s", exc)
        return
    payload = {
        "conversation_id": state.conversation_id,
        "conversation_key": state.conversation_key,
        "request_id": state.request_id,
        "owner_scope": state.owner_scope,
        "model": state.model,
        "server_id": state.server_id,
        "context": state.context,
        "stream": state.stream,
        "usage": state.usage,
    }
    for rec in list(getattr(manager, "records", {}).values()):
        ctx = getattr(rec, "ctx", None)
        if getattr(rec, "state", "") != "running" or ctx is None:
            continue
        plugin_id = str(getattr(rec, "id", "") or "")
        if hooks._plugin_skipped(plugin_id):
            continue
        for handler in list(getattr(ctx, "_handlers", {}).get("after_chat") or []):
            try:
                result = handler(dict(payload))
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=after_chat_timeout())
            except asyncio.TimeoutError:
                ctx.log.warning("after_chat timed out")
            except Exception as exc:  # noqa: BLE001
                ctx.log.warning("after_chat failed (%s)", exc)


def metadata_payload() -> dict[str, Any] | None:
    state = current_state()
    if state is None or not state.metadata:
        return None
    return dict(state.metadata)


async def finish_json(data: Any, runtime: Any = None) -> Any:
    if _inner.get() or not isinstance(data, dict):
        return data
    note_usage(data)
    await apply_after_chat(runtime)
    meta = metadata_payload()
    if not meta:
        return data
    out = dict(data)
    out["anvil_metadata"] = meta
    return out


def metadata_sse_chunk(response_id: str = "") -> str | None:
    meta = metadata_payload()
    if not meta:
        return None
    chunk = {
        "id": response_id or "chatcmpl-anvil",
        "object": "chat.completion.chunk",
        "choices": [],
        "anvil_metadata": meta,
    }
    return f"data: {json.dumps(chunk)}\n\n"


async def finish_sse(chunks, runtime: Any = None):
    """Pass upstream SSE bytes through, then add one metadata chunk before [DONE]."""
    buffer = b""
    response_id = ""
    saw_done = False

    async def flush_event(event: bytes):
        nonlocal response_id, saw_done
        text = event.decode("utf-8", errors="replace")
        stripped = text.strip()
        if stripped == "data: [DONE]":
            saw_done = True
            await apply_after_chat(runtime)
            extra = metadata_sse_chunk(response_id)
            if extra:
                yield extra
            yield event if event.endswith(b"\n\n") else event + b"\n\n"
            return
        if stripped.startswith("data:"):
            raw = stripped[5:].strip()
            if raw and raw != "[DONE]":
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    note_usage(parsed)
                    if parsed.get("id"):
                        response_id = str(parsed.get("id"))
        yield event if event.endswith(b"\n\n") else event + b"\n\n"

    if hasattr(chunks, "__aiter__"):
        iterator = chunks
    else:
        async def _once():
            for item in chunks:
                yield item
        iterator = _once()

    async for piece in iterator:
        if isinstance(piece, str):
            piece = piece.encode("utf-8")
        buffer += piece
        while b"\n\n" in buffer:
            event, buffer = buffer.split(b"\n\n", 1)
            async for out in flush_event(event + b"\n\n"):
                yield out
    if buffer:
        async for out in flush_event(buffer):
            yield out
    if not saw_done:
        await apply_after_chat(runtime)
        extra = metadata_sse_chunk(response_id)
        if extra:
            yield extra


class inner_chat:
    def __enter__(self):
        self.token = _inner.set(True)
        return self

    def __exit__(self, *_exc):
        _inner.reset(self.token)
        return False
