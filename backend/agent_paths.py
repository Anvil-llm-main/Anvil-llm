"""Optional client name in /v1/<agent>/... and /v1/raw/<agent>/....

The name is only a label. Reserved first segments come from the registered /v1 routes.
"""

from __future__ import annotations

import contextvars
import re

from starlette.types import ASGIApp, Receive, Scope, Send

AGENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_current: contextvars.ContextVar[str] = contextvars.ContextVar("anvil_url_agent", default="")
_RESERVED: set[str] = set()


def current_agent() -> str:
    return _current.get()


def _route_paths(routes) -> list[str]:
    found: list[str] = []
    for route in routes or []:
        path = str(getattr(route, "path", "") or "")
        if path:
            found.append(path)
        nested = getattr(route, "routes", None)
        if nested:
            found.extend(_route_paths(nested))
        original = getattr(route, "original_router", None)
        if original is not None:
            found.extend(_route_paths(getattr(original, "routes", None)))
    return found


def reserved_segments(app) -> set[str]:
    found = {"raw"}
    for path in _route_paths(getattr(app, "routes", []) or []):
        text = path
        for prefix in ("/v1/raw/", "/v1/"):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        else:
            if not text.startswith("/"):
                continue
            text = text[1:]
        part = text.split("/", 1)[0]
        if part and "{" not in part:
            found.add(part)
    return found


def remember_reserved(app) -> None:
    _RESERVED.clear()
    _RESERVED.update(reserved_segments(app))


class AgentPathMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        token = _current.set("")
        try:
            rewritten = rewrite(path)
            if rewritten != path:
                scope = dict(scope)
                scope["path"] = rewritten
            await self.app(scope, receive, send)
        finally:
            _current.reset(token)


def rewrite(path: str) -> str:
    raw = path.startswith("/v1/raw/")
    prefix = "/v1/raw/" if raw else "/v1/"
    if not path.startswith(prefix):
        return path
    rest = path[len(prefix):]
    first, _, tail = rest.partition("/")
    reserved = _RESERVED
    if not reserved:
        try:
            from backend.main import app

            remember_reserved(app)
            reserved = _RESERVED
        except Exception:  # noqa: BLE001
            reserved = _RESERVED
    if not first or first in reserved or not AGENT_RE.fullmatch(first):
        return path
    if not tail:
        return path
    _current.set(first)
    return prefix + tail
