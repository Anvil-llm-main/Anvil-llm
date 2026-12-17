"""Optional inference API key for llama-server and the unified /v1 router."""

from __future__ import annotations

import contextvars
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
_current_user_key: contextvars.ContextVar[str] = contextvars.ContextVar("anvil_user_key", default="")


def current_user_key() -> str:
    return _current_user_key.get() or ""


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
    """Main inference key stays unrestricted. Extra per-user keys are optional and limited."""
    presented = _bearer(request)
    key = active_key()
    if key and presented and hmac.compare_digest(presented.encode("utf-8"), key.encode("utf-8")):
        return
    try:
        from backend import user_keys

        matched = user_keys.match(presented) if presented else None
    except Exception:  # noqa: BLE001
        matched = None
    if matched:
        reason = user_keys.check_limits(matched)
        if reason:
            raise InvalidInferenceKey()
        request.state.anvil_user_key = matched["id"]
        _current_user_key.set(matched["id"])
        return
    if not key:
        return
    raise InvalidInferenceKey()


def _normalize_path(path: str) -> str:
    text = (path or "").strip() or "/"
    if text != "/" and text.endswith("/"):
        return text.rstrip("/")
    return text


def _keys_match(presented: str, key: str) -> bool:
    if not presented or not key:
        return False
    left = presented.encode("utf-8")
    right = key.encode("utf-8")
    if len(left) != len(right):
        return False
    return hmac.compare_digest(left, right)


def _is_generated_file_path(path: str) -> bool:
    """True for /api/media/generated/{category}/{name} only (not listing, recent, clear or purge)."""
    prefix = "/api/media/generated/"
    if not path.startswith(prefix):
        return False
    rest = path[len(prefix):]
    category, sep, name = rest.partition("/")
    if not sep or not name or "/" in name:
        return False
    from backend.media.generated import is_generated_file_name

    return is_generated_file_name(category, name)


def inference_key_allows(request: Request, path: str) -> bool:
    """True when a valid, enabled inference key may read this path (GET/HEAD only)."""
    method = (request.scope.get("method") or request.method or "").upper()
    if method not in {"GET", "HEAD"}:
        return False
    normalised = _normalize_path(path)
    if normalised != "/api/media/generated/recent" and not _is_generated_file_path(normalised):
        return False
    key = active_key()
    if not key:
        return False
    return _keys_match(_bearer(request), key)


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
