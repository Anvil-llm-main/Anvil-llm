"""Optional inference API key for llama-server and the unified /v1 router."""

from __future__ import annotations

import hmac
import secrets

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.config import get_setting, set_setting

ENABLED_SETTING = "inference_api_key_enabled"
KEY_SETTING = "inference_api_key"
KEY_PREFIX = "anvil-sk-"

router = APIRouter(tags=["inference-key"])


class InvalidInferenceKey(Exception):
    """Raised when /v1 auth fails; rendered as an OpenAI-style 401."""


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


def auth_headers() -> dict[str, str]:
    key = active_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


def redact(text: str) -> str:
    key = stored_key()
    if key and key in text:
        return text.replace(key, "[redacted]")
    return text


def unauthorized_payload() -> dict:
    return {
        "error": {
            "message": "Invalid or missing API key",
            "type": "invalid_request_error",
            "code": "invalid_api_key",
        }
    }


def _bearer(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def verify_request(request: Request) -> None:
    key = active_key()
    if not key:
        return
    presented = _bearer(request)
    if not presented or not hmac.compare_digest(presented.encode("utf-8"), key.encode("utf-8")):
        raise InvalidInferenceKey()


async def require_inference_key(request: Request) -> None:
    """Dependency for every /v1/* route."""
    verify_request(request)


def unauthorized_response() -> JSONResponse:
    return JSONResponse(
        unauthorized_payload(),
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )


def state() -> dict:
    key = stored_key()
    return {"enabled": is_enabled(), "has_key": bool(key), "masked": mask(key)}


class KeyUpdate(BaseModel):
    enabled: bool | None = None
    regenerate: bool = False


@router.get("/api/inference-key")
def read_key_state(response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return state()


@router.get("/api/inference-key/reveal")
def reveal_key(response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    key = stored_key()
    if not key:
        raise HTTPException(status_code=404, detail="No inference API key has been generated yet.")
    return {"key": key}


@router.post("/api/inference-key")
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
    payload["restart_required"] = _restart_needed(rotated or body.enabled is not None)
    return payload


def _restart_needed(changed: bool) -> bool:
    if not changed:
        return False
    try:
        from backend.runner.manager import running_servers

        return any(not item.emulated for item in running_servers())
    except Exception:  # noqa: BLE001
        return False
