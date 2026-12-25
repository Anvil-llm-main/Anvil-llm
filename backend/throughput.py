"""Live token throughput (tok/s) for the Dashboard telemetry.

Both generation (``tg tok/s``) and prompt processing (``pp tok/s``) are tracked.

Sources, merged per instance:
* llama-server ``/metrics`` (needs ``--metrics``), polled by the telemetry loop.
* llama-server ``/slots`` (disabled with ``--no-slots``), polled alongside ``/metrics``
  for per-server live stats on the Servers page.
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
# Ignore tiny time bases: a whole prompt-eval token jump divided by one poll
# interval (or a 1ms seconds-counter blip) produces absurd tok/s figures.
MIN_RATE_SECONDS = 0.05

_METRIC_LINE = re.compile(r"^(llamacpp:[A-Za-z0-9_]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+|NaN|[+-]?Inf)\s*$")
_METRIC_KEYS = {
    "llamacpp:predicted_tokens_seconds": "predicted_tps",
    "llamacpp:prompt_tokens_seconds": "prompt_tps",
    "llamacpp:requests_processing": "requests_processing",
    "llamacpp:tokens_predicted_total": "tokens_predicted_total",
    "llamacpp:tokens_predicted_seconds_total": "tokens_predicted_seconds_total",
    "llamacpp:prompt_tokens_total": "prompt_tokens_total",
    "llamacpp:prompt_seconds_total": "prompt_seconds_total",
    "llamacpp:prompt_tokens_cached_total": "prompt_tokens_cached_total",
    "llamacpp:kv_cache_usage_ratio": "kv_cache_usage_ratio",
    "llamacpp:kv_cache_tokens": "kv_cache_tokens",
}


_QENGINE_LINE = re.compile(r"^(qengine:[A-Za-z0-9_]+|qengine_[A-Za-z0-9_]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)\s*$")
_QENGINE_KEYS = {
    "qengine_decode_tokens_per_second": "predicted_tps",
    "qengine:decode_tokens_per_second": "predicted_tps",
    "qengine_tokens_total": "tokens_predicted_total",
}


def parse_strata_metrics(payload: Any) -> dict[str, float]:
    """Map Strata's nested JSON ``/metrics`` onto the llama.cpp metric keys Anvil already uses.

    ``live.prompt_read`` is the absolute prompt position, including any cached prefix.
    Newly read tokens are ``prompt_read - reused``. Totals only move when a request finishes,
    so live speeds come from ``live.prefill_tok_s_mean`` and ``live.tok_s``.
    """
    if not isinstance(payload, dict):
        return {}
    live = payload.get("live")
    totals = payload.get("totals")
    if not isinstance(live, dict) and not isinstance(totals, dict):
        return {}
    live = live if isinstance(live, dict) else {}
    totals = totals if isinstance(totals, dict) else {}
    state = str(live.get("state") or "")
    reading = state == "reading"
    generating = state == "generating"
    reused = _num(live.get("reused"))
    prompt_read = _num(live.get("prompt_read"))
    newly_read = max(0.0, prompt_read - reused)
    prompt_tokens = _num(live.get("prompt_tokens") or live.get("prompt_total"))
    out: dict[str, float] = {
        "requests_processing": 1.0 if reading or generating else 0.0,
        "predicted_tps": _num(live.get("tok_s")) if generating else 0.0,
        "prompt_tps": _num(live.get("prefill_tok_s_mean")) if reading else 0.0,
        "strata_live": 1.0,
        "strata_generated": _num(live.get("generated")),
        "strata_prompt_read": newly_read,
        "strata_prompt_cached": reused,
        "strata_prompt_tokens": prompt_tokens,
    }
    if "output_tokens" in totals:
        out["tokens_predicted_total"] = _num(totals.get("output_tokens"))
    if "prompt_tokens" in totals:
        cached_total = _num(totals.get("reused"))
        out["prompt_tokens_cached_total"] = cached_total
        # Strata's JSON prompt_tokens includes the cached prefix; llama.cpp's counter does not.
        out["prompt_tokens_total"] = max(0.0, _num(totals.get("prompt_tokens")) - cached_total)
    if "prompt_ms" in totals:
        out["prompt_seconds_total"] = _num(totals.get("prompt_ms")) / 1000.0
    if "decode_ms" in totals:
        out["tokens_predicted_seconds_total"] = _num(totals.get("decode_ms")) / 1000.0
    return out


def parse_engine_metrics(response: Any) -> dict[str, float]:
    """Strata JSON /metrics or QEngine Prometheus / JSON stats."""
    text = getattr(response, "text", "") or ""
    out: dict[str, float] = {}
    try:
        data = response.json()
    except Exception:  # noqa: BLE001
        data = None
    if isinstance(data, dict):
        for src, dest in (
            ("predicted_tps", "predicted_tps"),
            ("tok_s", "predicted_tps"),
            ("decode_tokens_per_second", "predicted_tps"),
            ("prompt_tps", "prompt_tps"),
            ("tokens_predicted_total", "tokens_predicted_total"),
        ):
            if src in data:
                try:
                    out[dest] = float(data[src])
                except (TypeError, ValueError):
                    pass
        return out
    for line in text.splitlines():
        match = _QENGINE_LINE.match(line.strip())
        if not match:
            continue
        key = _QENGINE_KEYS.get(match.group(1))
        if not key:
            continue
        try:
            out[key] = float(match.group(2))
        except ValueError:
            continue
    return out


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


def _int(value: Any, default: int = 0) -> int:
    number = _num(value)
    if number <= 0:
        try:
            return int(default)
        except (TypeError, ValueError):
            return 0
    return int(number)


def _next_token(slot: dict[str, Any]) -> dict[str, Any]:
    """llama.cpp has used both an object and a single-item list for ``next_token``."""
    raw = slot.get("next_token")
    if isinstance(raw, list):
        raw = raw[-1] if raw else {}
    return raw if isinstance(raw, dict) else {}


def parse_slot(raw: Any) -> dict[str, Any] | None:
    """Safe per-slot stats from a ``/slots`` entry. Prompts and sampling params are dropped."""
    if not isinstance(raw, dict):
        return None
    nxt = _next_token(raw)
    decoded = _int(nxt.get("n_decoded"), 0) or _int(raw.get("n_decoded"), 0)
    n_ctx = _int(raw.get("n_ctx"), 0)
    prompt_tokens = _int(raw.get("n_prompt_tokens"), 0)
    processed = _int(raw.get("n_prompt_tokens_processed"), 0)
    cached = _int(raw.get("n_prompt_tokens_cache"), 0)
    past = _int(raw.get("n_past"), 0)
    # Current context fill: n_prompt_tokens is cache + newly processed + decoded on current llama.cpp.
    used = prompt_tokens or past or (cached + processed + decoded)
    if n_ctx:
        used = min(used, n_ctx)
    busy = bool(raw.get("is_processing"))
    progress = None
    if busy and decoded <= 0 and prompt_tokens > 0:
        # Prompt-eval phase: show how much of the new (uncached) prompt has been read.
        pending = max(prompt_tokens - cached, 0)
        if pending > 0:
            progress = max(0.0, min(100.0, 100.0 * processed / pending))
        elif prompt_tokens > 0:
            progress = 100.0
    slot_id = raw.get("id")
    try:
        slot_id = int(slot_id)
    except (TypeError, ValueError):
        slot_id = 0
    return {
        "id": slot_id,
        "busy": busy,
        "n_ctx": n_ctx,
        "context_used": used,
        "tokens_generated": decoded,
        "prompt_tokens": prompt_tokens,
        "prompt_processed": processed,
        "prompt_cached": cached,
        "prompt_progress_percent": None if progress is None else round(progress, 1),
    }


def parse_slots(payload: Any) -> list[dict[str, Any]]:
    """Parse ``GET /slots``. Returns [] if the body is not a slot list."""
    if isinstance(payload, dict):
        # Some builds wrap the list; never treat an error object as slots.
        if "error" in payload:
            return []
        payload = payload.get("slots") or payload.get("data")
    if not isinstance(payload, list):
        return []
    out: list[dict[str, Any]] = []
    for item in payload:
        parsed = parse_slot(item)
        if parsed is not None:
            out.append(parsed)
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
    # /slots (v1.5.10b: per-server live stats on the Servers card)
    slots: list[dict[str, Any]] = field(default_factory=list)
    slots_at: float = 0.0
    slots_skip_until: float = 0.0
    # instantaneous tok/s from counter / slot deltas between polls
    delta_tps: float = 0.0
    delta_prompt_tps: float = 0.0
    delta_at: float = 0.0
    _rate_metrics: dict[str, float] = field(default_factory=dict)
    _rate_slots: list[dict[str, Any]] = field(default_factory=list)
    _rate_at: float = 0.0
    last_reply_tokens: int = 0


_STATE: dict[str, _Instance] = {}


def _inst(instance_id: str, emulated: bool | None = None) -> _Instance:
    item = _STATE.get(instance_id)
    if item is None:
        item = _Instance()
        _STATE[instance_id] = item
    if emulated is not None:
        item.emulated = bool(emulated)
    return item


_LAST_GEN: dict[str, Any] = {}


def last_generation() -> dict[str, Any]:
    return dict(_LAST_GEN)


def note_generation_stats(*, tokens_per_sec: float = 0, ttft_s: float | None = None, prompt_tokens: int = 0,
                          completion_tokens: int = 0, model: str = "", server: str = "") -> None:
    _LAST_GEN.clear()
    _LAST_GEN.update({
        "tokens_per_sec": round(float(tokens_per_sec or 0), 2),
        "ttft_s": None if ttft_s is None else round(float(ttft_s), 3),
        "prompt_tokens": int(prompt_tokens or 0),
        "completion_tokens": int(completion_tokens or 0),
        "model": str(model or "")[:200],
        "server": str(server or "")[:120],
    })


def reset() -> None:
    _STATE.clear()
    _LAST_GEN.clear()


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


def record_from_response(instance_id: str, payload: Any, elapsed: float, emulated: bool = False, client: str = "") -> float:
    """Record a non-streaming completion response (``timings`` first, ``usage`` + elapsed as fallback)."""
    predicted, prompt = timings_from_response(payload)
    try:
        usage_preview = payload.get("usage") if isinstance(payload, dict) else {}
        note_generation_stats(
            tokens_per_sec=predicted,
            prompt_tokens=int((usage_preview or {}).get("prompt_tokens") or 0),
            completion_tokens=int((usage_preview or {}).get("completion_tokens") or 0),
            model=str((payload or {}).get("model") or "") if isinstance(payload, dict) else "",
            server=instance_id,
        )
    except Exception:  # noqa: BLE001
        pass
    usage = payload.get("usage") if isinstance(payload, dict) else None
    tokens = 0
    prompt_tokens = 0
    if isinstance(usage, dict):
        tokens = int(_num(usage.get("completion_tokens")))
        prompt_tokens = int(_num(usage.get("prompt_tokens")))
    if isinstance(payload, dict) and isinstance(payload.get("timings"), dict):
        if tokens == 0:
            tokens = int(_num(payload["timings"].get("predicted_n")))
        if prompt_tokens == 0:
            prompt_tokens = int(_num(payload["timings"].get("prompt_n")))
    if not emulated and (tokens or prompt_tokens):
        from backend import token_usage

        token_usage.record(instance_id, prompt_tokens, tokens, client=client)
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

    def __init__(self, instance_id: str, emulated: bool = False, client: str = "") -> None:
        self.instance_id = instance_id
        self.client = client
        self.emulated = emulated
        self._buffer = ""
        self._tokens = 0
        self._first_at: float | None = None
        self._started = time.perf_counter()
        self._predicted = 0.0
        self._prompt = 0.0
        self._usage_tokens = 0
        self._prompt_tokens = 0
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
        if isinstance(usage, dict) and usage.get("prompt_tokens"):
            self._prompt_tokens = int(_num(usage.get("prompt_tokens")))
        timings = payload.get("timings")
        if isinstance(timings, dict) and timings.get("prompt_n") and not self._prompt_tokens:
            self._prompt_tokens = int(_num(timings.get("prompt_n")))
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
        if not self.emulated and (tokens or self._prompt_tokens):
            from backend import token_usage

            token_usage.record(self.instance_id, self._prompt_tokens, tokens, client=self.client)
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


def counter_rate(delta_tokens: float, delta_seconds: float) -> float:
    """Tokens / eval time. Zero if there is no work or the time base is too short."""
    tokens = _num(delta_tokens)
    seconds = _num(delta_seconds)
    if tokens <= 0 or seconds < MIN_RATE_SECONDS:
        return 0.0
    return tokens / seconds


def _refresh_rates(item: _Instance, now: float) -> None:
    """Compute live tok/s from /metrics counters and /slots token counts since the last poll."""
    dt = now - item._rate_at if item._rate_at else 0.0
    gen = prompt = 0.0
    if dt >= 0.2:
        prev_m = item._rate_metrics
        cur_m = item.metrics
        if prev_m and cur_m:
            dpred = cur_m.get("tokens_predicted_total", 0.0) - prev_m.get("tokens_predicted_total", 0.0)
            dpred_s = cur_m.get("tokens_predicted_seconds_total", 0.0) - prev_m.get("tokens_predicted_seconds_total", 0.0)
            dprom = cur_m.get("prompt_tokens_total", 0.0) - prev_m.get("prompt_tokens_total", 0.0)
            dprom_s = cur_m.get("prompt_seconds_total", 0.0) - prev_m.get("prompt_seconds_total", 0.0)
            # prompt_tokens_total already excludes cache hits. Divide by the
            # server's prompt/generation eval time, not the poll interval —
            # otherwise a finished prompt eval looks like thousands of tok/s.
            gen = counter_rate(dpred, dpred_s)
            prompt = counter_rate(dprom, dprom_s)
            if gen <= 0 and dpred > 0 and "tokens_predicted_seconds_total" not in cur_m:
                gen = counter_rate(dpred, dt)
            if prompt <= 0 and dprom > 0 and "prompt_seconds_total" not in cur_m:
                prompt = counter_rate(dprom, dt)
        if item.slots and item._rate_slots:
            prev_by_id = {int(s["id"]): s for s in item._rate_slots}
            ddec = 0
            for slot in item.slots:
                prev = prev_by_id.get(int(slot["id"]))
                if not prev:
                    continue
                ddec += max(0, int(slot["tokens_generated"]) - int(prev["tokens_generated"]))
            # Generation tokens trickle in, so a slot delta over the poll window
            # is a reasonable live fallback. Do not do the same for prompt
            # tokens: n_prompt_tokens_processed often jumps by the whole eval
            # at once, and is easy to confuse with cache hits.
            if gen <= 0 and ddec > 0:
                gen = counter_rate(ddec, dt)
    if gen > 0:
        item.delta_tps = gen
        item.delta_at = now
        item.last_tps = gen
        item.last_at = now
    if prompt > 0:
        item.delta_prompt_tps = prompt
        item.delta_at = now
        item.last_prompt_tps = prompt
        if not item.last_at:
            item.last_at = now
    if item.slots:
        busy_tokens = sum(int(s["tokens_generated"]) for s in item.slots if s.get("busy"))
        if busy_tokens > 0:
            item.last_reply_tokens = busy_tokens
    item._rate_metrics = dict(item.metrics)
    item._rate_slots = [dict(s) for s in item.slots]
    item._rate_at = now


async def _fetch_metrics(client: httpx.AsyncClient, runtime: Any, headers: dict[str, str], item: _Instance, now: float) -> None:
    if now < item.metrics_skip_until:
        return
    try:
        engine = str((getattr(runtime, "config", None) or {}).get("engine") or "llama.cpp")
        url = f"http://127.0.0.1:{int(runtime.port)}/metrics"
        if engine == "qengine":
            from backend.runner.qengine import metrics_url

            url = metrics_url(runtime) or url
        elif engine == "strata":
            from backend.runner.strata import metrics_url

            url = metrics_url(runtime) or url
        response = await client.get(url, headers=headers)
    except Exception:  # noqa: BLE001
        item.metrics_skip_until = now + METRICS_BACKOFF
        return
    if response.status_code != 200:
        # Started without --metrics (501) or the key no longer matches: retry later.
        item.metrics_skip_until = now + METRICS_BACKOFF
        return
    parsed = parse_metrics(response.text)
    if not parsed and engine == "strata":
        try:
            parsed = parse_strata_metrics(response.json())
        except Exception:  # noqa: BLE001
            parsed = {}
        if not parsed:
            # Older Strata builds have no /metrics/prometheus; a miss stays quiet.
            try:
                promo = await client.get(
                    f"http://127.0.0.1:{int(runtime.port)}/metrics/prometheus",
                    headers=headers,
                )
                if promo.status_code == 200:
                    parsed = parse_metrics(promo.text)
            except Exception:  # noqa: BLE001
                parsed = {}
    if not parsed:
        parsed = parse_engine_metrics(response)
    if not parsed:
        item.metrics_skip_until = now + METRICS_BACKOFF
        return
    item.metrics = parsed
    item.metrics_at = now
    total = parsed.get("tokens_predicted_total")
    if total is not None and item.metrics_baseline is None:
        item.metrics_baseline = total


async def _fetch_slots(client: httpx.AsyncClient, runtime: Any, headers: dict[str, str], item: _Instance, now: float) -> None:
    if now < item.slots_skip_until:
        return
    try:
        response = await client.get(f"http://127.0.0.1:{int(runtime.port)}/slots", headers=headers)
    except Exception:  # noqa: BLE001
        item.slots_skip_until = now + METRICS_BACKOFF
        return
    if response.status_code != 200:
        # --no-slots, older builds, or auth mismatch: retry later and hide slot-backed stats.
        item.slots_skip_until = now + METRICS_BACKOFF
        item.slots = []
        return
    try:
        payload = response.json()
    except Exception:  # noqa: BLE001
        item.slots_skip_until = now + METRICS_BACKOFF
        item.slots = []
        return
    parsed = parse_slots(payload)
    # An empty list is valid (no slots reported). A parse failure on a non-list error body
    # already returned [] from parse_slots; treat a JSON object error as unavailable.
    if not parsed and isinstance(payload, dict) and "error" in payload:
        item.slots_skip_until = now + METRICS_BACKOFF
        item.slots = []
        return
    item.slots = parsed
    item.slots_at = now


def _apply_strata_live(item: _Instance) -> None:
    """Fill Strata slot gaps from JSON ``live``: generated tokens and uncached prompt progress."""
    if not item.metrics.get("strata_live"):
        return
    generated = int(item.metrics.get("strata_generated") or 0)
    processed = int(item.metrics.get("strata_prompt_read") or 0)
    cached = int(item.metrics.get("strata_prompt_cached") or 0)
    prompt_tokens = int(item.metrics.get("strata_prompt_tokens") or 0)
    busy = int(item.metrics.get("requests_processing") or 0) > 0
    pending = max(prompt_tokens - cached, 0)
    progress = None
    if busy and generated <= 0 and pending > 0:
        progress = round(max(0.0, min(100.0, 100.0 * processed / pending)), 1)
    if not item.slots:
        if not busy and not prompt_tokens:
            return
        item.slots = [{
            "id": 0,
            "busy": busy,
            "n_ctx": 0,
            "context_used": prompt_tokens + generated,
            "tokens_generated": generated,
            "prompt_tokens": prompt_tokens,
            "prompt_processed": processed,
            "prompt_cached": cached,
            "prompt_progress_percent": progress,
        }]
        item.slots_at = item.metrics_at or item.slots_at
        return
    for slot in item.slots:
        if busy:
            slot["busy"] = True
        if not slot.get("busy") and not busy:
            slot["tokens_generated"] = 0
            slot["prompt_progress_percent"] = None
            continue
        if prompt_tokens:
            slot["prompt_tokens"] = prompt_tokens
            slot["context_used"] = prompt_tokens + generated
        slot["tokens_generated"] = generated
        slot["prompt_processed"] = processed
        slot["prompt_cached"] = cached
        slot["prompt_progress_percent"] = progress


async def _poll_one(client: httpx.AsyncClient, runtime: Any, headers: dict[str, str]) -> None:
    item = _inst(runtime.id, False)
    now = time.time()
    await asyncio.gather(
        _fetch_metrics(client, runtime, headers, item, now),
        _fetch_slots(client, runtime, headers, item, now),
        return_exceptions=True,
    )
    _apply_strata_live(item)
    _refresh_rates(item, time.time())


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


def _instance_busy(item: _Instance, now: float, inflight_tps: float = 0.0) -> bool:
    if item.active > 0 or inflight_tps > 0:
        return True
    if _fresh(item, "metrics_at", now) and int(item.metrics.get("requests_processing", 0) or 0) > 0:
        return True
    if _fresh(item, "slots_at", now) and any(slot.get("busy") for slot in item.slots):
        return True
    return False


def _inflight_tps_by_instance() -> dict[str, float]:
    """Live tok/s already computed for the in-flight request list, keyed by server id."""
    rates: dict[str, float] = {}
    try:
        from backend import inflight

        for entry in inflight.active():
            if entry.get("kind") == "image":
                continue
            instance_id = str(entry.get("instance_id") or "")
            tps = _num(entry.get("tps"))
            if instance_id and tps > 0:
                rates[instance_id] = rates.get(instance_id, 0.0) + tps
    except Exception:  # noqa: BLE001
        return {}
    return rates


def _instance_view(item: _Instance, now: float, inflight_tps: float = 0.0) -> dict[str, float]:
    tps = 0.0
    prompt = 0.0
    busy = _instance_busy(item, now, inflight_tps)
    if item.live_at and now - item.live_at <= 1.5 and item.active > 0:
        tps = item.live_tps
    # llama-server /metrics gauges are often 0 mid-request (bucket resets on scrape).
    # Use slot/counter deltas and the in-flight tracker for a live reading.
    if inflight_tps > 0:
        tps = max(tps, inflight_tps)
    if item.delta_at and (busy or now - item.delta_at <= HOLD_SECONDS):
        tps = max(tps, item.delta_tps)
        prompt = max(prompt, item.delta_prompt_tps)
    if item.last_at and now - item.last_at <= HOLD_SECONDS:
        tps = max(tps, item.last_tps)
        prompt = max(prompt, item.last_prompt_tps)
    if item.metrics_at and now - item.metrics_at <= METRICS_FRESH:
        # The Prometheus gauges can also divide a whole prompt-eval jump by the
        # time since the last scrape. Only use them when we have no better rate.
        if tps <= 0:
            tps = item.metrics.get("predicted_tps", 0.0)
        if prompt <= 0:
            prompt = item.metrics.get("prompt_tps", 0.0)
    # Hold the last prompt rate for the rest of a generation (prompt eval has finished).
    if busy and prompt <= 0 and item.last_prompt_tps > 0:
        prompt = item.last_prompt_tps
    active = max(item.active, int(item.metrics.get("requests_processing", 0)) if now - item.metrics_at <= METRICS_FRESH else 0)
    if inflight_tps > 0:
        active = max(active, 1)
    if busy:
        active = max(active, 1)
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
    inflight_rates = _inflight_tps_by_instance()
    for instance_id, item in list(_STATE.items()):
        view = _instance_view(item, stamp, inflight_rates.pop(instance_id, 0.0))
        tps += view["tps"]
        prompt += view["prompt"]
        active += view["active"]
        total += view["total"]
        if (view["tps"] > 0 or view["active"] > 0) and item.emulated:
            emulated_active = True
        if item.last_at > last_at:
            last_at, last_tps, last_prompt = item.last_at, item.last_tps, item.last_prompt_tps
    # In-flight requests whose server has no throughput state yet.
    for extra_tps in inflight_rates.values():
        if extra_tps > 0:
            tps += extra_tps
            active += 1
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


def _fresh(item: _Instance, attr_at: str, now: float, window: float = METRICS_FRESH) -> bool:
    stamp = float(getattr(item, attr_at, 0) or 0)
    return bool(stamp) and now - stamp <= window


def live_stats() -> dict[str, Any]:
    """Per-running-llama-server live stats for the Servers page (no prompts or keys)."""
    try:
        from backend.runner.manager import running_servers
    except Exception:  # noqa: BLE001
        return {}
    now = time.time()
    out: dict[str, Any] = {}
    for runtime in running_servers():
        if runtime.emulated or (getattr(runtime, "kind", "llama") or "llama") == "diffusion":
            continue
        if runtime.status != "running":
            continue
        item = _STATE.get(runtime.id)
        out[runtime.id] = _live_view(item, runtime, now)
    return out


def _live_view(item: _Instance | None, runtime: Any, now: float) -> dict[str, Any]:
    hidden = {
        "available": False,
        "prompt_tokens_per_sec": 0.0,
        "tokens_per_sec": 0.0,
        "tokens_generated": 0,
        "prompt_progress_percent": None,
        "context_used": None,
        "context_total": None,
        "slots": [],
        "busy_slots": 0,
        "idle_slots": 0,
        "slot_count": 0,
        "busy": False,
        "active_requests": 0,
    }
    if item is None:
        return hidden
    metrics_ok = _fresh(item, "metrics_at", now)
    slots_ok = _fresh(item, "slots_at", now) and bool(item.slots or item.slots_at)
    # slots_at with an empty list still means /slots is available
    if not slots_ok:
        slots_ok = _fresh(item, "slots_at", now)
    if not metrics_ok and not slots_ok:
        return hidden

    tps = 0.0
    prompt = 0.0
    if metrics_ok:
        tps = max(tps, item.metrics.get("predicted_tps", 0.0))
        prompt = max(prompt, item.metrics.get("prompt_tps", 0.0))
    if item.delta_at and now - item.delta_at <= HOLD_SECONDS:
        tps = max(tps, item.delta_tps)
        prompt = max(prompt, item.delta_prompt_tps)
    if item.last_at and now - item.last_at <= HOLD_SECONDS:
        tps = max(tps, item.last_tps)
        prompt = max(prompt, item.last_prompt_tps)

    slots = [dict(s) for s in item.slots] if slots_ok else []
    try:
        from backend.voice_slot import active_slot

        voice_id = active_slot(runtime)
    except Exception:  # noqa: BLE001
        voice_id = None
    if voice_id is not None:
        for slot in slots:
            if int(slot.get("id") or 0) == voice_id:
                slot["voice"] = True
    busy_slots = sum(1 for s in slots if s.get("busy"))
    slot_count = len(slots)
    idle_slots = max(0, slot_count - busy_slots)
    processing = 0
    if metrics_ok:
        processing = int(item.metrics.get("requests_processing", 0) or 0)
    busy = busy_slots > 0 or processing > 0 or tps > 0 or prompt > 0

    tokens_generated = 0
    progress = None
    context_used = None
    context_total = None
    if slots:
        tokens_generated = sum(int(s.get("tokens_generated") or 0) for s in slots if s.get("busy"))
        if tokens_generated <= 0 and item.last_reply_tokens and now - item.delta_at <= HOLD_SECONDS:
            tokens_generated = int(item.last_reply_tokens)
        used = sum(int(s.get("context_used") or 0) for s in slots)
        total = sum(int(s.get("n_ctx") or 0) for s in slots)
        if total > 0:
            context_used = used
            context_total = total
        for slot in slots:
            pct = slot.get("prompt_progress_percent")
            if pct is None:
                continue
            progress = pct if progress is None else max(progress, float(pct))
    if context_total is None:
        configured = int(getattr(runtime, "context", 0) or 0)
        if configured > 0 and metrics_ok:
            ratio = item.metrics.get("kv_cache_usage_ratio")
            tokens = item.metrics.get("kv_cache_tokens")
            if ratio is not None and 0 <= ratio <= 1:
                context_total = configured
                context_used = int(round(configured * ratio))
            elif tokens is not None and tokens >= 0:
                context_total = configured
                context_used = min(int(tokens), configured)

    if not busy and tokens_generated and now - item.delta_at > HOLD_SECONDS:
        tokens_generated = 0
        tps = 0.0
        # keep last prompt rate only while holding
        if not (item.last_at and now - item.last_at <= HOLD_SECONDS) and not (item.delta_at and now - item.delta_at <= HOLD_SECONDS):
            prompt = 0.0

    return {
        "available": True,
        "prompt_tokens_per_sec": round(prompt, 1),
        "tokens_per_sec": round(tps, 1),
        "tokens_generated": int(tokens_generated),
        "prompt_progress_percent": None if progress is None else round(float(progress), 1),
        "context_used": context_used,
        "context_total": context_total,
        "slots": slots,
        "busy_slots": int(busy_slots),
        "idle_slots": int(idle_slots),
        "slot_count": int(slot_count),
        "busy": bool(busy),
        "active_requests": int(max(busy_slots, processing, 1 if busy else 0)),
    }

