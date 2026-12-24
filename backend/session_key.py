"""Deterministic chat session keys for KV cache and route_model.

Order: ``X-Anvil-Session``, then body ``user``, then a hash of the system prompt
plus the first user message. The stored key is a SHA-256 of the authenticated
Anvil user plus that value, so two users never share an entry and the raw name
is not used in a file name or log.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def raw_session_value(headers: Any, body: dict[str, Any] | None) -> str:
    header = ""
    try:
        header = str((headers.get("x-anvil-session") if headers is not None else "") or "").strip()
    except Exception:  # noqa: BLE001
        header = ""
    if header:
        return header[:512]
    body = body if isinstance(body, dict) else {}
    user = str(body.get("user") or "").strip()
    if user:
        return user[:512]
    system = ""
    first_user = ""
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role == "system" and not system:
            system = _text(message.get("content"))
        elif role == "user" and not first_user:
            first_user = _text(message.get("content"))
        if system and first_user:
            break
    blob = json.dumps({"system": system, "user": first_user}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def session_key(*, headers: Any = None, body: dict[str, Any] | None = None, user: str = "") -> str:
    owner = str(user or "local").strip() or "local"
    raw = raw_session_value(headers, body)
    return hashlib.sha256(f"{owner}\0{raw}".encode("utf-8")).hexdigest()


def request_user(request: Any) -> str:
    try:
        from backend.auth import user_from_request

        current = user_from_request(request)
        if current and current.get("username"):
            return str(current["username"])
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend.inference_key import current_user_key

        key_id = current_user_key()
        if key_id:
            return f"key:{key_id}"
    except Exception:  # noqa: BLE001
        pass
    return "local"
