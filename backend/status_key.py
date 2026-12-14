"""Optional read-only status key for dashboard status APIs (e.g. Boris)."""

from __future__ import annotations

import hmac
import secrets

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from backend.config import get_setting, set_setting

ENABLED_SETTING = "status_api_key_enabled"
KEY_SETTING = "status_api_key"
KEY_PREFIX = "anvil-st-"

# Exact paths only. /api/cluster/token and /api/cluster/join-command are secrets
# and must stay session-only. Writes and key-management routes are never allowed.
STATUS_KEY_ALLOW_GET = frozenset({
    "/api/servers",
    "/api/cluster",
    "/api/updates/status",
    "/api/updates/anvil/status",
    "/api/updates/overview",
    "/api/usage/stats",
})

router = APIRouter(tags=["status-key"])


def generate_key() -> str:
    return f"{KEY_PREFIX}{secrets.token_urlsafe(32)}"


def stored_key() -> str:
    return (get_setting(KEY_SETTING, "") or "").strip()


def is_enabled() -> bool:
    return (get_setting(ENABLED_SETTING, "false") or "false").strip().lower() in {"1", "true", "yes", "on"}


def active_key() -> str | None:
    """The key clients must present, or None when auth is off (or no key is set)."""
    if not is_enabled():
        return None
    key = stored_key()
    return key or None


def mask(key: str) -> str:
    if not key:
        return ""
    return f"{key[:len(KEY_PREFIX) + 4]}{'•' * 20}"


def redact(text: str) -> str:
    key = stored_key()
    if key and key in text:
        return text.replace(key, "[redacted]")
    return text


def _bearer(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def _keys_match(presented: str, key: str) -> bool:
    if not presented or not key:
        return False
    left = presented.encode("utf-8")
    right = key.encode("utf-8")
    if len(left) != len(right):
        return False
    return hmac.compare_digest(left, right)


def _normalize_path(path: str) -> str:
    text = (path or "").strip() or "/"
    if text != "/" and text.endswith("/"):
        return text.rstrip("/")
    return text


def status_key_allows(request: Request, path: str) -> bool:
    """True when a valid, enabled status key may read this path (GET/HEAD only)."""
    method = (request.scope.get("method") or request.method or "").upper()
    if method not in {"GET", "HEAD"}:
        return False
    if _normalize_path(path) not in STATUS_KEY_ALLOW_GET:
        return False
    key = active_key()
    if not key:
        return False
    return _keys_match(_bearer(request), key)


def state() -> dict:
    key = stored_key()
    return {"enabled": is_enabled(), "has_key": bool(key), "masked": mask(key)}


class KeyUpdate(BaseModel):
    enabled: bool | None = None
    regenerate: bool = False


@router.get("/api/status-key")
def read_key_state(response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return state()


@router.get("/api/status-key/reveal")
def reveal_key(response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    key = stored_key()
    if not key:
        raise HTTPException(status_code=404, detail="No status key has been generated yet.")
    return {"key": key}


@router.post("/api/status-key")
def update_key(body: KeyUpdate, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    rotated = False
    if body.regenerate or (body.enabled and not stored_key()):
        set_setting(KEY_SETTING, generate_key())
        rotated = True
    if body.enabled is not None:
        set_setting(ENABLED_SETTING, "true" if body.enabled else "false")
    payload = state()
    payload["rotated"] = rotated
    return payload
