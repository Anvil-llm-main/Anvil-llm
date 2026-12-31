"""v1.5.3a: live in-flight /v1 inference requests (Token Throughput dropdown).

Everything is in memory, bounded, and never raises into a request path.
"""

from __future__ import annotations

import itertools
import re
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

MAX_TRACKED = 256
MAX_LISTED = 25
STALE_SECONDS = 15 * 60
_CLIENT_RE = re.compile(r"[^A-Za-z0-9 ._:/@()+-]+")

_LOCK = Lock()
_ACTIVE: dict[str, "InflightRequest"] = {}
_COUNTER = itertools.count(1)


@dataclass
class InflightRequest:
    id: str
    path: str
    model: str = ""
    instance_id: str = ""
    instance_name: str = ""
    client: str = ""
    source: str = ""
    stream: bool = False
    state: str = "running"  # running | swapping | queued
    started: float = field(default_factory=time.monotonic)
    started_at: float = field(default_factory=time.time)
    tokens: int = 0
    prompt_tokens: int = 0
    first_token_at: float | None = None
    cancelled: bool = False
    http_client: Any = None
    http_response: Any = None
    placement: str = ""
    second_slot: bool = False

    def view(self, now: float | None = None) -> dict[str, Any]:
        stamp = time.monotonic() if now is None else now
        elapsed = max(0.0, stamp - self.started)
        gen_window = max(0.0, stamp - (self.first_token_at or stamp))
        tps = self.tokens / gen_window if self.tokens > 1 and gen_window > 0.05 else 0.0
        placement = self.placement or _placement_for(self.instance_id)
        return {
            "id": self.id,
            "path": self.path,
            "model": self.model,
            "instance_id": self.instance_id,
            "instance": self.instance_name or self.instance_id,
            "placement": placement,
            "client": self.client,
            "source": self.source,
            "stream": self.stream,
            "state": self.state,
            "tokens": int(self.tokens),
            "prompt_tokens": int(self.prompt_tokens),
            "elapsed_s": round(elapsed, 1),
            "tps": round(tps, 1),
            "started_at": self.started_at,
        }


def clean_client(value: Any, limit: int = 64) -> str:
    text = _CLIENT_RE.sub("", str(value or "")).strip()
    return text[:limit]


def client_from_headers(headers: Any, remote: str = "", url_name: str = "") -> tuple[str, str]:
    """(client label, source). Order: URL name, X-Anvil-Agent, X-Anvil-Client, API key name, User-Agent."""
    try:
        explicit = headers.get("x-anvil-client") or ""
        named = headers.get("x-anvil-agent") or ""
        agent = headers.get("user-agent") or ""
        from backend.client_ip import client_ip

        forwarded = client_ip(remote, headers)
    except Exception:  # noqa: BLE001
        explicit = agent = forwarded = ""
    key_name = ""
    try:
        from backend.inference_key import current_user_key

        key_id = current_user_key() or ""
        key_name = key_id
        if key_id:
            try:
                from backend.user_keys import label_for

                key_name = label_for(key_id) or key_id
            except Exception:  # noqa: BLE001
                key_name = key_id
    except Exception:  # noqa: BLE001
        key_name = ""
    label = (
        clean_client(url_name)
        or clean_client(named)
        or clean_client(explicit)
        or clean_client(key_name)
        or clean_client(agent.split(" ")[0] if agent else "", 48)
    )
    source = clean_client(forwarded or remote, 64)
    return label or "unknown", source


def _placement_for_runtime(runtime: Any) -> str:
    try:
        from backend.runner.placement import placement_label

        return placement_label(runtime) or ""
    except Exception:  # noqa: BLE001
        return ""


def _placement_for(instance_id: str) -> str:
    if not instance_id:
        return ""
    try:
        from backend.runner.manager import get_runtime

        return _placement_for_runtime(get_runtime(instance_id))
    except Exception:  # noqa: BLE001
        return ""


def begin(path: str, *, model: str = "", runtime: Any = None, client: str = "", source: str = "", stream: bool = False, state: str = "running", second_slot: bool = False) -> InflightRequest:
    req = InflightRequest(
        id=f"req-{next(_COUNTER)}",
        path=str(path)[:64],
        model=str(model or "")[:160],
        client=clean_client(client) or "unknown",
        source=clean_client(source),
        stream=bool(stream),
        state=state,
        second_slot=bool(second_slot),
    )
    if runtime is not None:
        attach(req, runtime)
    with _LOCK:
        if len(_ACTIVE) >= MAX_TRACKED:
            oldest = min(_ACTIVE.values(), key=lambda item: item.started)
            _ACTIVE.pop(oldest.id, None)
        _ACTIVE[req.id] = req
    return req


def attach(req: InflightRequest | None, runtime: Any, state: str = "running") -> None:
    if req is None or runtime is None:
        return
    req.instance_id = str(getattr(runtime, "id", "") or "")
    req.instance_name = str(getattr(runtime, "name", "") or "")
    req.placement = _placement_for_runtime(runtime)
    if not req.model:
        req.model = str(getattr(runtime, "model_name", "") or "")
    req.state = state


def set_state(req: InflightRequest | None, state: str) -> None:
    if req is not None:
        req.state = state


def add_tokens(req: InflightRequest | None, count: int = 1) -> None:
    if req is None or count <= 0:
        return
    if req.first_token_at is None:
        req.first_token_at = time.monotonic()
    req.tokens += int(count)


def set_tokens(req: InflightRequest | None, count: int) -> None:
    if req is None:
        return
    if req.first_token_at is None:
        req.first_token_at = req.started
    req.tokens = max(req.tokens, int(count or 0))


def finish(req: InflightRequest | None) -> None:
    if req is None:
        return
    with _LOCK:
        _ACTIVE.pop(req.id, None)


def count_stream_tokens(chunk: bytes) -> int:
    """Approximate generated tokens in an SSE chunk (llama-server streams ~1 token per event)."""
    if not chunk:
        return 0
    count = 0
    for line in chunk.split(b"\n"):
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            continue
        if b'"content":""' in payload.replace(b" ", b"") and b"reasoning_content" not in payload:
            continue
        count += 1
    return count


def _image_views() -> list[dict[str, Any]]:
    try:
        from backend.engines.runners import list_running_image_jobs

        return list_running_image_jobs()
    except Exception:  # noqa: BLE001
        return []


def sweep_stale(max_age: float = STALE_SECONDS) -> int:
    """Drop entries that finished without a finish() call, or that outlived the request timeout."""
    cutoff = time.monotonic() - max(30.0, float(max_age))
    removed = 0
    with _LOCK:
        stale = [item_id for item_id, item in _ACTIVE.items() if item.started < cutoff]
        for item_id in stale:
            _ACTIVE.pop(item_id, None)
            removed += 1
    return removed


def active(limit: int = MAX_LISTED) -> list[dict[str, Any]]:
    sweep_stale()
    now = time.monotonic()
    with _LOCK:
        items = sorted(_ACTIVE.values(), key=lambda item: item.started)
    views = [item.view(now) for item in items] + _image_views()
    views.sort(key=lambda item: item.get("started_at") or 0)
    return views[: max(0, int(limit))]


def active_count() -> int:
    sweep_stale()
    with _LOCK:
        chat = len(_ACTIVE)
    try:
        from backend.engines.runners import running_image_job_count

        images = running_image_job_count()
    except Exception:  # noqa: BLE001
        images = 0
    return chat + images


def busy_instances() -> set[str]:
    with _LOCK:
        return {item.instance_id for item in _ACTIVE.values() if item.instance_id}


def reset() -> None:
    with _LOCK:
        _ACTIVE.clear()


def bind_http(req: InflightRequest | None, client: Any = None, response: Any = None) -> None:
    """Attach the upstream httpx client/response so stop-all can abort the request."""
    if req is None:
        return
    if client is not None:
        req.http_client = client
    if response is not None:
        req.http_response = response


async def cancel_all() -> int:
    """Abort tracked /v1 chat and completion requests. Does not stop llama-server processes."""
    import asyncio

    with _LOCK:
        items = [item for item in _ACTIVE.values() if not item.cancelled]
        for item in items:
            item.cancelled = True
            item.state = "cancelled"
    closed = 0
    for item in items:
        for obj in (item.http_response, item.http_client):
            if obj is None:
                continue
            try:
                close = getattr(obj, "aclose", None) or getattr(obj, "close", None)
                if close is None:
                    continue
                result = close()
                if asyncio.iscoroutine(result):
                    await result
            except Exception:  # noqa: BLE001
                pass
        finish(item)
        closed += 1
    return closed

