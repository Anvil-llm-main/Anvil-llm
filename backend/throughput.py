"""Live token throughput (tok/s) for the Dashboard telemetry.

Both generation (``tg tok/s``) and prompt processing (``pp tok/s``) are tracked.

Sources, merged per instance:
* llama-server ``/metrics`` (needs ``--metrics``), polled by the telemetry loop.
* Completion responses and SSE streams that pass through Anvil-LLM
  (``/v1/*`` and the built-in Chat), using ``timings`` when present.
* The Dev Emulator's simulated generations.

Everything here is in memory and never raises into the telemetry loop.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

HOLD_SECONDS = 3.0  # keep showing the finished generation's speed this long
METRICS_TIMEOUT = 0.8
METRICS_BACKOFF = 15.0
METRICS_FRESH = 3.0

_METRIC_LINE = re.compile(r"^(llamacpp:[A-Za-z0-9_]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+|NaN|[+-]?Inf)\s*$")
_METRIC_KEYS = {
    "llamacpp:predicted_tokens_seconds": "predicted_tps",
    "llamacpp:prompt_tokens_seconds": "prompt_tps",
    "llamacpp:requests_processing": "requests_processing",
    "llamacpp:tokens_predicted_total": "tokens_predicted_total",
    "llamacpp:prompt_tokens_total": "prompt_tokens_total",
}


def parse_metrics(text: str) -> dict[str, float]:
    """Parse the Prometheus text exposed by ``llama-server --metrics``."""
    out: dict[str, float] = {}
    for line in (text or "").splitlines():
        match = _METRIC_LINE.match(line.strip())
        if not match:
            continue
        key = _METRIC_KEYS.get(match.group(1))
        if not key:
            continue
        try:
            value = float(match.group(2))
        except ValueError:
            continue
        if value != value or value in (float("inf"), float("-inf")):
            continue
        out[key] = max(0.0, value)
    return out


def timings_from_response(payload: Any) -> tuple[float, float]:
    """(predicted tok/s, prompt tok/s) from a llama-server ``timings`` object, else zeros."""
    if not isinstance(payload, dict):
        return 0.0, 0.0
    timings = payload.get("timings")
    if not isinstance(timings, dict):
        return 0.0, 0.0
    return _num(timings.get("predicted_per_second")), _num(timings.get("prompt_per_second"))


def _num(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number == number and number >= 0 and number != float("inf") else 0.0


@dataclass
class _Instance:
    emulated: bool = False
    total_tokens: int = 0
    active: int = 0
    # most recent finished generation
    last_tps: float = 0.0
    last_prompt_tps: float = 0.0
    last_at: float = 0.0
    # live estimate while a stream is running
    live_tps: float = 0.0
    live_at: float = 0.0
    # /metrics
    metrics: dict[str, float] = field(default_factory=dict)
    metrics_at: float = 0.0
    metrics_baseline: float | None = None
    metrics_skip_until: float = 0.0


_STATE: dict[str, _Instance] = {}


def _inst(instance_id: str, emulated: bool | None = None) -> _Instance:
    item = _STATE.get(instance_id)
    if item is None:
        item = _Instance()
        _STATE[instance_id] = item
    if emulated is not None:
        item.emulated = bool(emulated)
    return item


def reset() -> None:
    _STATE.clear()


def forget(instance_id: str) -> None:
    _STATE.pop(instance_id, None)


def record_generation(
    instance_id: str,
    *,
    completion_tokens: int = 0,
    predicted_per_second: float = 0.0,
    prompt_per_second: float = 0.0,
    elapsed: float = 0.0,
    emulated: bool = False,
    now: float | None = None,
) -> float:
    """Record a finished generation. Returns the tok/s that was stored."""
    stamp = time.time() if now is None else now
    item = _inst(instance_id, emulated)
    tps = _num(predicted_per_second)
    if tps <= 0 and completion_tokens > 0 and elapsed > 0.001:
        tps = completion_tokens / elapsed
    tokens = max(0, int(completion_tokens or 0))
    item.total_tokens += tokens
    if tps > 0:
        item.last_tps = tps
        item.last_prompt_tps = _num(prompt_per_second)
        item.last_at = stamp
    item.live_tps = 0.0
    return tps


def record_from_response(instance_id: str, payload: Any, elapsed: float, emulated: bool = False) -> float:
    """Record a non-streaming completion response (``timings`` first, ``usage`` + elapsed as fallback)."""
    predicted, prompt = timings_from_response(payload)
    usage = payload.get("usage") if isinstance(payload, dict) else None
    tokens = 0
    if isinstance(usage, dict):
        tokens = int(_num(usage.get("completion_tokens")))
    if tokens == 0 and isinstance(payload, dict) and isinstance(payload.get("timings"), dict):
        tokens = int(_num(payload["timings"].get("predicted_n")))
    return record_generation(
        instance_id,
        completion_tokens=tokens,
        predicted_per_second=predicted,
        prompt_per_second=prompt,
        elapsed=elapsed,
        emulated=emulated,
    )


class StreamTracker:
    """Feed raw SSE bytes from a streaming completion; keeps tok/s live and records at the end."""

    def __init__(self, instance_id: str, emulated: bool = False) -> None:
        self.instance_id = instance_id
        self.emulated = emulated
        self._buffer = ""
        self._tokens = 0
        self._first_at: float | None = None
        self._started = time.perf_counter()
        self._predicted = 0.0
        self._prompt = 0.0
        self._usage_tokens = 0
        self._done = False
        _inst(instance_id, emulated).active += 1

    def feed(self, chunk: bytes) -> None:
        try:
            self._buffer += chunk.decode("utf-8", "replace")
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                self._line(line.strip())
        except Exception:  # noqa: BLE001
            pass

    def _line(self, line: str) -> None:
        if not line.startswith("data:"):
            return
        data = line[5:].strip()
        if not data or data == "[DONE]":
            return
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return
        predicted, prompt = timings_from_response(payload)
        if predicted > 0:
            self._predicted = predicted
            self._prompt = prompt
        usage = payload.get("usage")
        if isinstance(usage, dict) and usage.get("completion_tokens"):
            self._usage_tokens = int(_num(usage.get("completion_tokens")))
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            piece = delta.get("content") or delta.get("reasoning_content") or choice.get("text")
            if piece:
                now = time.perf_counter()
                self._tokens += 1
                if self._first_at is None:
                    self._first_at = now
                elif self._tokens >= 3 and now - self._first_at > 0.05:
                    item = _inst(self.instance_id)
                    item.live_tps = (self._tokens - 1) / (now - self._first_at)
                    item.live_at = time.time()

    def finish(self) -> None:
        if self._done:
            return
        self._done = True
        item = _inst(self.instance_id)
        item.active = max(0, item.active - 1)
        tokens = self._usage_tokens or self._tokens
        elapsed = 0.0
        if self._first_at is not None:
            elapsed = max(time.perf_counter() - self._first_at, 0.001)
        record_generation(
            self.instance_id,
            completion_tokens=tokens,
            predicted_per_second=self._predicted or ((self._tokens - 1) / elapsed if self._tokens > 1 and elapsed else 0.0),
            prompt_per_second=self._prompt,
            elapsed=elapsed,
            emulated=self.emulated,
        )


async def _poll_one(client: httpx.AsyncClient, runtime: Any, headers: dict[str, str]) -> None:
    item = _inst(runtime.id, False)
    now = time.time()
    if now < item.metrics_skip_until:
        return
    try:
        response = await client.get(f"http://127.0.0.1:{int(runtime.port)}/metrics", headers=headers)
    except Exception:  # noqa: BLE001
        item.metrics_skip_until = now + METRICS_BACKOFF
        return
    if response.status_code != 200:
        # Started without --metrics (501) or the key no longer matches: retry later.
        item.metrics_skip_until = now + METRICS_BACKOFF
        return
    parsed = parse_metrics(response.text)
    if not parsed:
        item.metrics_skip_until = now + METRICS_BACKOFF
        return
    item.metrics = parsed
    item.metrics_at = now
    total = parsed.get("tokens_predicted_total")
    if total is not None and item.metrics_baseline is None:
        item.metrics_baseline = total


async def poll_metrics() -> None:
    """Scrape every running live llama-server. Bounded so it can never stall telemetry."""
    try:
        from backend.runner.llama import get_runner
        from backend.runner.manager import running_servers

        targets = [r for r in running_servers() if r.status == "running" and not r.emulated]
        live_ids = {r.id for r in targets}
        for stale in [k for k, v in _STATE.items() if not v.emulated and k not in live_ids and v.active == 0]:
            if time.time() - max(_STATE[stale].last_at, _STATE[stale].metrics_at) > 60:
                _STATE.pop(stale, None)
        if not targets:
            return
        runner = get_runner()
        async with httpx.AsyncClient(timeout=METRICS_TIMEOUT) as client:
            await asyncio.wait_for(
                asyncio.gather(*[_poll_one(client, r, runner.upstream_headers(r)) for r in targets], return_exceptions=True),
                timeout=METRICS_TIMEOUT + 0.5,
            )
    except Exception:  # noqa: BLE001
        return


def _instance_view(item: _Instance, now: float) -> dict[str, float]:
    tps = 0.0
    prompt = 0.0
    if item.live_at and now - item.live_at <= 1.5 and item.active > 0:
        tps = item.live_tps
    if item.last_at and now - item.last_at <= HOLD_SECONDS:
        tps = max(tps, item.last_tps)
        prompt = max(prompt, item.last_prompt_tps)
    if item.metrics_at and now - item.metrics_at <= METRICS_FRESH:
        tps = max(tps, item.metrics.get("predicted_tps", 0.0))
        prompt = max(prompt, item.metrics.get("prompt_tps", 0.0))
    active = max(item.active, int(item.metrics.get("requests_processing", 0)) if now - item.metrics_at <= METRICS_FRESH else 0)
    total = item.total_tokens
    if item.metrics_baseline is not None and "tokens_predicted_total" in item.metrics:
        total = max(total, int(item.metrics["tokens_predicted_total"] - item.metrics_baseline))
    return {"tps": tps, "prompt": prompt, "active": active, "total": total}


def snapshot(now: float | None = None) -> dict[str, Any]:
    """The ``throughput`` object attached to every telemetry sample."""
    stamp = time.time() if now is None else now
    tps = prompt = 0.0
    active = total = 0
    emulated_active = False
    last_tps = 0.0
    last_prompt = 0.0
    last_at = 0.0
    for item in list(_STATE.values()):
        view = _instance_view(item, stamp)
        tps += view["tps"]
        prompt += view["prompt"]
        active += view["active"]
        total += view["total"]
        if (view["tps"] > 0 or view["active"] > 0) and item.emulated:
            emulated_active = True
        if item.last_at > last_at:
            last_at, last_tps, last_prompt = item.last_at, item.last_tps, item.last_prompt_tps
    busy = tps > 0 or active > 0
    source = "idle" if not busy else ("emulated" if emulated_active else "live")
    return {
        "tokens_per_sec": round(tps, 1),
        "prompt_tokens_per_sec": round(prompt, 1),
        "active_requests": int(active),
        "total_tokens": int(total),
        "last_tokens_per_sec": round(last_tps, 1),
        # v1.5.1: prompt processing (pp tok/s) of the most recent finished generation.
        "last_prompt_tokens_per_sec": round(last_prompt, 1),
        "last_at": last_at or None,
        "source": source,
        "last_updated": stamp,
        # v1.5.3a: live in-flight /v1 requests for the Token Throughput dropdown.
        **_inflight_view(),
    }


def _inflight_view() -> dict[str, Any]:
    try:
        from backend import inflight

        items = inflight.active()
        return {"requests": items, "inflight_count": inflight.active_count()}
    except Exception:  # noqa: BLE001
        return {"requests": [], "inflight_count": 0}
