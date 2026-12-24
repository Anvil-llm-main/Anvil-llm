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


def reserved_segments(app) -> set[str]:
    found = set()
    for route in getattr(app, "routes", []) or []:
        path = str(getattr(route, "path", "") or "")
        for prefix in ("/v1/", "/v1/raw/"):
            if path.startswith(prefix):
                part = path[len(prefix):].split("/", 1)[0]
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
    if not first or first in _RESERVED or not AGENT_RE.fullmatch(first):
        return path
    if not tail:
        return path
    _current.set(first)
    return prefix + tail
