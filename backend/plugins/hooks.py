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
_depth: contextvars.ContextVar[int] = contextvars.ContextVar("anvil_before_chat", default=0)
# None = run every before_chat hook. frozenset({"*"}) = skip all. Otherwise skip those plugin ids.
_skip_before_chat: contextvars.ContextVar[frozenset[str] | None] = contextvars.ContextVar(
    "anvil_skip_before_chat", default=None
)
_SKIP_ALL = frozenset({"*"})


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


async def apply_before_chat(messages: list | None) -> list:
    """Return messages to send. Original list if no hook changes them or a hook fails."""
    original = list(messages or [])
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
    if not pairs:
        return original
    token = _depth.set(_depth.get() + 1)
    current = original
    try:
        for ctx, handler in pairs:
            try:
                result = handler({"messages": [dict(item) if isinstance(item, dict) else item for item in current]})
                if inspect.isawaitable(result):
                    result = await asyncio.wait_for(result, timeout=BEFORE_CHAT_TIMEOUT)
            except asyncio.TimeoutError:
                ctx.log.warning("before_chat timed out; sending the messages unchanged")
                continue
            except Exception as exc:  # noqa: BLE001
                ctx.log.warning("before_chat failed (%s); sending the messages unchanged", exc)
                continue
            replacement = _messages_from(result)
            if replacement is not None:
                current = replacement
    finally:
        _depth.reset(token)
    return current


async def request_release_vram(gpu_index: int | None = None, reason: str = "") -> None:
    """v1.8.1h: best-effort GPU plugin unload before Anvil needs the card. Never raises."""
    try:
        from backend.plugins.manager import get_manager

        await get_manager().release_vram(gpu_index=gpu_index, reason=reason)
    except Exception as exc:  # noqa: BLE001
        log.warning("release_vram skipped: %s", exc)
