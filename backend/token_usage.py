"""v1.6.1: token usage tracking (Pro detailed view).

Every completion that goes through Anvil-LLM records its prompt and completion tokens into a
small SQLite table aggregated per day, model, server and kind (chat / image). Recording is
always on and local (nothing leaves the machine); the per-day / per-model breakdown is a Pro
view (feature ``token_tracking``), Free sees the totals only.

v1.6.2h: a second table keeps lifetime totals per client (X-Anvil-Client / User-Agent) and model, and
GET /api/usage/stats serves the dashboard Usage card (totals, per-client breakdown, live tok/s and the
estimated saving against a paid API).
"""
from __future__ import annotations

import sqlite3
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/usage", tags=["usage"])
_LOCK = threading.Lock()
_READY: set[str] = set()


def _db_path() -> Path:
    from backend.config import DATA_DIR

    return Path(DATA_DIR) / "token_usage.db"


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5)
    if str(path) not in _READY:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS token_usage (
                day TEXT NOT NULL, model TEXT NOT NULL, server TEXT NOT NULL, kind TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0, prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (day, model, server, kind))"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS usage_clients (
                client TEXT NOT NULL, model TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0, prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0, first_at REAL NOT NULL DEFAULT 0,
                last_at REAL NOT NULL DEFAULT 0, PRIMARY KEY (client, model))"""
        )
        _READY.add(str(path))
    return conn


def _model_for(instance_id: str) -> tuple[str, str]:
    try:
        from backend.runner.manager import get_runtime

        rt = get_runtime(instance_id)
    except Exception:  # noqa: BLE001
        rt = None
    if rt is None:
        return instance_id or "unknown", instance_id or ""
    model = str(getattr(rt, "model_name", "") or Path(str(getattr(rt, "model", "") or "")).stem or instance_id)
    return model[:200], str(getattr(rt, "name", "") or instance_id)[:120]


def record(instance_id: str, prompt_tokens: int = 0, completion_tokens: int = 0, *, kind: str = "chat",
           model: str = "", now: float | None = None, client: str = "") -> None:
    """Add one request. Never raises: tracking must not break a completion."""
    try:
        prompt = max(0, int(prompt_tokens or 0))
        completion = max(0, int(completion_tokens or 0))
        name, server = _model_for(instance_id)
        if model:
            name = str(model)[:200]
        day = datetime.fromtimestamp(time.time() if now is None else now).date().isoformat()
        with _LOCK, _connect() as conn:
            conn.execute(
                """INSERT INTO token_usage (day, model, server, kind, requests, prompt_tokens, completion_tokens)
                   VALUES (?, ?, ?, ?, 1, ?, ?)
                   ON CONFLICT(day, model, server, kind) DO UPDATE SET
                     requests = requests + 1,
                     prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                     completion_tokens = completion_tokens + excluded.completion_tokens""",
                (day, name, server, kind[:12], prompt, completion),
            )
            try:
                from backend.inference_key import current_user_key
                from backend.user_keys import record_use

                key_id = current_user_key()
                if key_id:
                    record_use(key_id, prompt_tokens=prompt, completion_tokens=completion)
            except Exception:  # noqa: BLE001
                pass
            if kind == "chat":
                stamp = time.time() if now is None else now
                label = (str(client or "").strip() or "unknown")[:64]
                try:
                    limit = int(__import__("backend.config", fromlist=["get_setting"]).get_setting("usage_client_limit", "200") or 200)
                except (TypeError, ValueError):
                    limit = 200
                limit = max(10, min(5000, limit))
                known = conn.execute("SELECT 1 FROM usage_clients WHERE client = ? LIMIT 1", (label,)).fetchone()
                distinct = conn.execute("SELECT COUNT(DISTINCT client) FROM usage_clients").fetchone()[0]
                if not known and int(distinct or 0) >= limit:
                    label = "other"
                conn.execute(
                    """INSERT INTO usage_clients (client, model, requests, prompt_tokens, completion_tokens, first_at, last_at)
                       VALUES (?, ?, 1, ?, ?, ?, ?)
                       ON CONFLICT(client, model) DO UPDATE SET
                         requests = requests + 1,
                         prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                         completion_tokens = completion_tokens + excluded.completion_tokens,
                         last_at = excluded.last_at""",
                    (label, name, prompt, completion, stamp, stamp),
                )
    except Exception:  # noqa: BLE001
        pass


def _rows(since: str) -> list[dict[str, Any]]:
    with _LOCK, _connect() as conn:
        cur = conn.execute(
            "SELECT day, model, server, kind, requests, prompt_tokens, completion_tokens FROM token_usage WHERE day >= ? ORDER BY day",
            (since,),
        )
        keys = ["day", "model", "server", "kind", "requests", "prompt_tokens", "completion_tokens"]
        return [dict(zip(keys, row)) for row in cur.fetchall()]


def _sum(rows: list[dict[str, Any]]) -> dict[str, int]:
    out = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for row in rows:
        for key in out:
            out[key] += int(row[key] or 0)
    out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


def summary(days: int = 30, *, detailed: bool) -> dict[str, Any]:
    days = max(1, min(366, int(days)))
    today = date.today()
    since = (today - timedelta(days=days - 1)).isoformat()
    rows = _rows(since)
    week = (today - timedelta(days=6)).isoformat()
    payload: dict[str, Any] = {
        "days": days,
        "pro": detailed,
        "today": _sum([r for r in rows if r["day"] == today.isoformat()]),
        "last_7_days": _sum([r for r in rows if r["day"] >= week]),
        "period": _sum(rows),
    }
    if not detailed:
        return payload
    per_day: dict[str, list] = {}
    per_model: dict[str, list] = {}
    for row in rows:
        per_day.setdefault(row["day"], []).append(row)
        per_model.setdefault(row["model"], []).append(row)
    payload["per_day"] = [{"day": day, **_sum(items)} for day, items in sorted(per_day.items(), reverse=True)]
    payload["per_model"] = sorted(
        ({"model": model, "kinds": sorted({r["kind"] for r in items}), **_sum(items)} for model, items in per_model.items()),
        key=lambda item: item["total_tokens"], reverse=True,
    )
    grouped: dict[str, dict[str, int]] = {}
    for row in clients():
        item = grouped.setdefault(row["client"], {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0})
        item["requests"] += int(row["requests"])
        item["prompt_tokens"] += int(row["prompt_tokens"])
        item["completion_tokens"] += int(row["completion_tokens"])
    payload["per_client"] = sorted(
        ({"client": name, **vals, "total_tokens": vals["prompt_tokens"] + vals["completion_tokens"]} for name, vals in grouped.items()),
        key=lambda item: item["total_tokens"], reverse=True,
    )
    return payload


@router.get("/tokens")
def get_tokens(days: int = Query(default=30, ge=1, le=366)) -> dict[str, Any]:
    from backend.licensing.gate import feature_allowed

    return summary(days, detailed=feature_allowed("token_tracking"))


@router.delete("/tokens")
def clear_tokens() -> dict[str, Any]:
    with _LOCK, _connect() as conn:
        conn.execute("DELETE FROM token_usage")
        conn.execute("DELETE FROM usage_clients")
    return {"ok": True}


# ---------------------------------------------------------------------------------------------
# v1.6.2h: Usage card (lifetime totals, per-client breakdown, live tok/s, estimated saving)
# ---------------------------------------------------------------------------------------------
DEFAULT_PRICES = {"input_per_million": 3.0, "output_per_million": 15.0, "currency": "$"}
PRICE_LABEL = "Example: Claude Sonnet-class API pricing"
_PRICE_KEYS = {"input_per_million": "usage_price_input", "output_per_million": "usage_price_output", "currency": "usage_currency"}
MAX_PRICE = 100000.0


def _price(raw: Any, default: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if 0 <= value <= MAX_PRICE else default


def get_prices() -> dict[str, Any]:
    from backend import config

    def read(name: str) -> str | None:
        try:
            return config.get_setting(_PRICE_KEYS[name])
        except Exception:  # noqa: BLE001
            return None

    currency = (read("currency") or DEFAULT_PRICES["currency"]).strip()[:4] or DEFAULT_PRICES["currency"]
    return {
        "input_per_million": _price(read("input_per_million"), DEFAULT_PRICES["input_per_million"]),
        "output_per_million": _price(read("output_per_million"), DEFAULT_PRICES["output_per_million"]),
        "currency": currency,
        "label": PRICE_LABEL,
        "is_default": all(read(name) is None for name in _PRICE_KEYS),
    }


def savings(prompt_tokens: int, completion_tokens: int, prices: dict[str, Any] | None = None) -> float:
    """What the same tokens would have cost on a paid API (price per 1M tokens)."""
    prices = prices or get_prices()
    cost = (max(0, int(prompt_tokens or 0)) * float(prices["input_per_million"])
            + max(0, int(completion_tokens or 0)) * float(prices["output_per_million"])) / 1_000_000
    return round(cost, 6)


def lifetime() -> dict[str, Any]:
    """Persistent all-time totals (survive restarts; only Reset clears them)."""
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT COALESCE(SUM(requests),0), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0) FROM token_usage").fetchone()
        first = conn.execute("SELECT MIN(day) FROM token_usage").fetchone()
    out: dict[str, Any] = {"requests": int(row[0]), "prompt_tokens": int(row[1]), "completion_tokens": int(row[2])}
    out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    out["since"] = first[0] if first and first[0] else None
    return out


def clients() -> list[dict[str, Any]]:
    with _LOCK, _connect() as conn:
        cur = conn.execute(
            "SELECT client, model, requests, prompt_tokens, completion_tokens, last_at FROM usage_clients ORDER BY (prompt_tokens + completion_tokens) DESC LIMIT 200"
        )
        rows = cur.fetchall()
    prices = get_prices()
    return [
        {
            "client": r[0], "model": r[1], "requests": int(r[2]), "prompt_tokens": int(r[3]), "completion_tokens": int(r[4]),
            "total_tokens": int(r[3]) + int(r[4]), "last_at": r[5], "saved": savings(r[3], r[4], prices),
        }
        for r in rows
    ]


def live() -> dict[str, Any]:
    """Live read (prompt) and write (generation) tok/s: totals, per server and per active request."""
    out: dict[str, Any] = {"read_tps": 0.0, "write_tps": 0.0, "active": 0, "servers": {}, "requests": []}
    try:
        from backend import inflight, throughput

        snap = throughput.snapshot()
        out["read_tps"] = float(snap.get("prompt_tokens_per_sec") or 0)
        out["write_tps"] = float(snap.get("tokens_per_sec") or 0)
        for sid, st in throughput.live_stats().items():
            out["servers"][sid] = {
                "read_tps": float(st.get("prompt_tokens_per_sec") or 0),
                "write_tps": float(st.get("tokens_per_sec") or 0),
                "busy": bool(st.get("busy")),
            }
        rows = inflight.active()
        out["active"] = max(int(snap.get("active_requests") or 0), len(rows))
        out["requests"] = [
            {"id": r.get("id"), "client": r.get("client"), "model": r.get("model"), "instance": r.get("instance"),
             "state": r.get("state"), "tokens": r.get("tokens"), "write_tps": r.get("tps")}
            for r in rows
        ]
        # Tokens already produced by requests that have not been written to the database yet.
        out["inflight_written"] = sum(int(r.get("tokens") or 0) for r in rows)
        out["inflight_read"] = sum(int(r.get("prompt_tokens") or 0) for r in rows)
    except Exception:  # noqa: BLE001
        pass
    return out


def stats() -> dict[str, Any]:
    totals = lifetime()
    prices = get_prices()
    live_data = live()
    return {
        "totals": totals,
        "saved": savings(
            totals["prompt_tokens"] + int(live_data.get("inflight_read") or 0),
            totals["completion_tokens"] + int(live_data.get("inflight_written") or 0),
            prices,
        ),
        "prices": prices,
        "clients": clients(),
        "live": live_data,
        "client_note": "Per-client counts start from v1.6.2h; lifetime totals include earlier usage.",
    }


class PricesBody(BaseModel):
    input_per_million: float | None = Field(default=None, ge=0, le=MAX_PRICE)
    output_per_million: float | None = Field(default=None, ge=0, le=MAX_PRICE)
    currency: str | None = Field(default=None, max_length=4)


@router.get("/stats")
def get_stats() -> dict[str, Any]:
    return stats()


@router.put("/prices")
def put_prices(body: PricesBody) -> dict[str, Any]:
    from backend import config

    if body.input_per_million is not None:
        config.set_setting(_PRICE_KEYS["input_per_million"], repr(float(body.input_per_million)))
    if body.output_per_million is not None:
        config.set_setting(_PRICE_KEYS["output_per_million"], repr(float(body.output_per_million)))
    if body.currency is not None:
        symbol = body.currency.strip()
        if not symbol:
            raise HTTPException(status_code=422, detail="Currency symbol cannot be empty.")
        config.set_setting(_PRICE_KEYS["currency"], symbol[:4])
    return stats()
