"""Add the current local time to chat requests.

The line is added on the server so the dashboard Chat tab, /v1 clients, and
plugin ctx.chat all get the same clock. Embeddings, rerank, image, and TTS
servers are left alone.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

TIME_PREFIX = "Current local time:"
SETTING_ENABLED = "chat_time_context_enabled"
SETTING_TIMEZONE = "chat_timezone"


def valid_timezone(name: str) -> bool:
    text = str(name or "").strip()
    if not text or len(text) > 80 or any(ch.isspace() for ch in text):
        return False
    try:
        ZoneInfo(text)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return False
    return True


def detect_server_timezone() -> str:
    """IANA zone for this host, or UTC when the host zone cannot be named."""
    candidates: list[str] = []
    env = str(os.environ.get("TZ") or "").strip().lstrip(":")
    if env:
        candidates.append(env)
    try:
        text = Path("/etc/timezone").read_text(encoding="utf-8").strip()
    except OSError:
        text = ""
    if text:
        candidates.append(text)
    try:
        localtime = Path("/etc/localtime")
        if localtime.is_symlink():
            target = os.readlink(localtime)
            marker = "zoneinfo/"
            if marker in target:
                candidates.append(target.split(marker, 1)[1])
    except OSError:
        pass
    local = datetime.now().astimezone().tzinfo
    key = getattr(local, "key", None)
    if key:
        candidates.append(str(key))
    for name in candidates:
        if valid_timezone(name):
            return name
    return "UTC"


def saved_timezone() -> str:
    from backend import config

    saved = str(config.get_setting(SETTING_TIMEZONE, "") or "").strip()
    if saved and valid_timezone(saved):
        return saved
    return detect_server_timezone()


def time_context_enabled() -> bool:
    from backend import config

    return config._as_bool(config.get_setting(SETTING_ENABLED, "true"), True)


def resolve_timezone(hint: str = "") -> str:
    text = str(hint or "").strip()
    if text and valid_timezone(text):
        return text
    return saved_timezone()


def format_time_line(zone: str, when: datetime | None = None) -> str:
    name = zone if valid_timezone(zone) else "UTC"
    now = when.astimezone(ZoneInfo(name)) if when is not None else datetime.now(ZoneInfo(name))
    stamp = f"{now.strftime('%A')} {now.day} {now.strftime('%B %Y, %H:%M')}"
    return f"{TIME_PREFIX} {stamp} ({name})."


def _content_has_time(content: Any) -> bool:
    if isinstance(content, str):
        return TIME_PREFIX in content
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and TIME_PREFIX in str(part.get("text") or ""):
                return True
            if isinstance(part, str) and TIME_PREFIX in part:
                return True
    return False


def messages_have_time(messages: list) -> bool:
    for message in messages:
        if isinstance(message, dict) and _content_has_time(message.get("content")):
            return True
    return False


def _prepend_system(messages: list, line: str) -> list:
    out = [dict(item) if isinstance(item, dict) else item for item in messages]
    for message in out:
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [{"type": "text", "text": line}, *content]
        elif isinstance(content, str) and content:
            message["content"] = f"{line}\n{content}"
        else:
            message["content"] = line
        return out
    return [{"role": "system", "content": line}, *out]


def _opt_out(value: Any) -> bool:
    if value is False or value == 0:
        return True
    if isinstance(value, str) and value.strip().lower() in {"0", "false", "no", "off"}:
        return True
    return False


def apply_chat_time(runtime: Any, body: dict[str, Any]) -> dict[str, Any]:
    """Return a chat body with the local-time line added when the request wants it."""
    from backend.runner.router import _chat_capable

    updated = dict(body)
    hint = str(updated.pop("anvil_timezone", "") or "")
    skip = _opt_out(updated.pop("anvil_time_context", True))
    messages = updated.get("messages")
    if not isinstance(messages, list):
        return updated
    if skip or not time_context_enabled() or not _chat_capable(runtime) or messages_have_time(messages):
        return updated
    line = format_time_line(resolve_timezone(hint))
    updated["messages"] = _prepend_system(messages, line)
    return updated
