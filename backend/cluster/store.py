"""Cluster worker registry + join token (master side).

Part of Cluster Control, a Pro feature; the gate is applied in master.py.

Workers live in ``DATA_DIR/cluster/workers.json`` (0600). Each worker gets its own random
secret at join time; only its SHA-256 is stored. The join token lives in the settings table.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
import uuid
from pathlib import Path
from threading import RLock
from typing import Any

JOIN_TOKEN_KEY = "cluster_join_token"
JOIN_TOKEN_EXPIRES_KEY = "cluster_join_token_expires"
JOIN_TOKEN_TTL_KEY = "cluster_join_token_ttl_hours"
DEFAULT_JOIN_TOKEN_TTL_HOURS = 168  # 7 days; Cluster tab can change this
DEFAULT_RPC_PORT = 50052
DEFAULT_AGENT_PORT = 50070
NAME_RE = re.compile(r"[^A-Za-z0-9 _.\-]")
HOST_RE = re.compile(r"^[A-Za-z0-9_.:\-\[\]%]{1,255}$")

_LOCK = RLock()
_WORKERS: dict[str, dict[str, Any]] | None = None
_LOADED_FROM: str | None = None
_LAST_SAVE = 0.0


def _env_float(name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def heartbeat_interval() -> float:
    """Seconds between worker heartbeats (told to the agent at join/heartbeat)."""
    return _env_float("ANVIL_CLUSTER_HEARTBEAT", 2.0, 1.0, 300.0)


def stale_after() -> float:
    """No heartbeat for this long: the worker is *stale* (not used for new RPC launches)."""
    return _env_float("ANVIL_CLUSTER_STALE_AFTER", 30.0, 2.0, 3600.0)


def offline_after() -> float:
    """No heartbeat for this long: the worker is *offline* (servers using it are recovered)."""
    return max(stale_after(), _env_float("ANVIL_CLUSTER_OFFLINE_AFTER", 60.0, 2.0, 7200.0))


def _dir() -> Path:
    from backend import config

    path = Path(config.DATA_DIR) / "cluster"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path() -> Path:
    return _dir() / "workers.json"


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def clean_name(value: Any, fallback: str = "worker") -> str:
    text = NAME_RE.sub("", str(value or "")).strip()[:60]
    return text or fallback


def clean_host(value: Any) -> str:
    text = str(value or "").strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return text if text and HOST_RE.match(text) else ""


def clean_port(value: Any, default: int) -> int:
    try:
        port = int(value)
    except (TypeError, ValueError):
        return default
    return port if 1 <= port <= 65535 else default


# ---------------------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------------------
def _load() -> dict[str, dict[str, Any]]:
    global _WORKERS, _LOADED_FROM
    path = str(_path())
    if _WORKERS is not None and _LOADED_FROM == path:
        return _WORKERS
    workers: dict[str, dict[str, Any]] = {}
    try:
        raw = json.loads(Path(path).read_text())
        if isinstance(raw, dict):
            for wid, item in (raw.get("workers") or {}).items():
                if isinstance(item, dict) and item.get("secret_hash"):
                    workers[str(wid)] = item
    except (OSError, ValueError):
        pass
    _WORKERS = workers
    _LOADED_FROM = path
    return workers


def _save(force: bool = True) -> None:
    global _LAST_SAVE
    now = time.monotonic()
    if not force and now - _LAST_SAVE < 30.0:
        return
    workers = _load()
    path = _path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": 1, "workers": workers}, indent=1, sort_keys=True))
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    _LAST_SAVE = now


def reset_cache() -> None:
    """Tests / data-dir switches: drop the in-memory copy."""
    global _WORKERS, _LOADED_FROM
    with _LOCK:
        _WORKERS = None
        _LOADED_FROM = None


# ---------------------------------------------------------------------------------------
# join token
# ---------------------------------------------------------------------------------------
def join_token_ttl_hours() -> int:
    from backend.config import get_setting

    try:
        hours = int(float(get_setting(JOIN_TOKEN_TTL_KEY, str(DEFAULT_JOIN_TOKEN_TTL_HOURS)) or DEFAULT_JOIN_TOKEN_TTL_HOURS))
    except (TypeError, ValueError):
        hours = DEFAULT_JOIN_TOKEN_TTL_HOURS
    return max(1, min(hours, 24 * 365))


def set_join_token_ttl_hours(hours: int) -> int:
    from backend.config import set_setting

    value = max(1, min(int(hours), 24 * 365))
    set_setting(JOIN_TOKEN_TTL_KEY, str(value))
    return value


def join_token_expires_at() -> int:
    from backend.config import get_setting, set_setting

    raw = (get_setting(JOIN_TOKEN_EXPIRES_KEY, "") or "").strip()
    try:
        expires = int(raw)
    except (TypeError, ValueError):
        expires = 0
    if expires <= 0 and (get_setting(JOIN_TOKEN_KEY, "") or "").strip():
        expires = int(time.time()) + join_token_ttl_hours() * 3600
        set_setting(JOIN_TOKEN_EXPIRES_KEY, str(expires))
    return expires


def join_token() -> str:
    from backend.config import get_setting, set_setting

    token = (get_setting(JOIN_TOKEN_KEY, "") or "").strip()
    if not token:
        token = "anvj_" + secrets.token_urlsafe(24)
        set_setting(JOIN_TOKEN_KEY, token)
        set_setting(JOIN_TOKEN_EXPIRES_KEY, str(int(time.time()) + join_token_ttl_hours() * 3600))
    else:
        join_token_expires_at()
    return token


def rotate_join_token() -> str:
    from backend.config import set_setting

    token = "anvj_" + secrets.token_urlsafe(24)
    set_setting(JOIN_TOKEN_KEY, token)
    set_setting(JOIN_TOKEN_EXPIRES_KEY, str(int(time.time()) + join_token_ttl_hours() * 3600))
    return token


def join_token_expired(now: float | None = None) -> bool:
    expires = join_token_expires_at()
    if expires <= 0:
        return False
    return (time.time() if now is None else now) > expires


def check_join_token(candidate: str) -> bool:
    expected = join_token()
    if join_token_expired():
        return False
    return bool(candidate) and hmac.compare_digest(str(candidate).strip().encode(), expected.encode())


def mask(token: str) -> str:
    return (token[:9] + "…" + token[-4:]) if len(token) > 16 else "…"


# ---------------------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------------------
def all_workers() -> list[dict[str, Any]]:
    with _LOCK:
        return [dict(item) for item in _load().values()]


def get_worker(worker_id: str) -> dict[str, Any] | None:
    with _LOCK:
        item = _load().get(str(worker_id))
        return dict(item) if item else None


def register(*, name: str, host: str, rpc_port: int, agent_port: int, info: dict | None = None,
             machine_id: str = "") -> tuple[dict[str, Any], str]:
    """Add (or re-join) a worker; returns (record, plaintext secret)."""
    secret = "anvw_" + secrets.token_urlsafe(32)
    now = time.time()
    with _LOCK:
        workers = _load()
        existing = None
        for item in workers.values():
            same_machine = machine_id and item.get("machine_id") == machine_id
            same_addr = item.get("host") == host and int(item.get("rpc_port") or 0) == rpc_port
            if same_machine or same_addr:
                existing = item
                break
        record = existing or {"id": "w-" + uuid.uuid4().hex[:10], "joined_at": now, "enabled": True}
        record.update({
            "name": clean_name(name, host or "worker"),
            "host": host,
            "rpc_port": rpc_port,
            "agent_port": agent_port,
            "machine_id": machine_id or record.get("machine_id") or "",
            "secret_hash": _hash(secret),
            "info": info or {},
            "last_seen": now,
            "rejoined_at": now if existing else None,
        })
        workers[record["id"]] = record
        _save()
        return dict(record), secret


def authenticate(worker_id: str, secret: str) -> dict[str, Any] | None:
    with _LOCK:
        item = _load().get(str(worker_id or ""))
        if not item or not secret:
            return None
        if not hmac.compare_digest(item.get("secret_hash", ""), _hash(secret)):
            return None
        return item


def heartbeat(worker_id: str, payload: dict[str, Any], *, host: str = "") -> dict[str, Any] | None:
    with _LOCK:
        item = _load().get(worker_id)
        if not item:
            return None
        item["last_seen"] = time.time()
        for key in ("telemetry", "rpc", "info"):
            value = payload.get(key)
            if isinstance(value, dict):
                item[key] = value
        endpoints = payload.get("endpoints")
        if isinstance(endpoints, list):
            item["endpoints"] = [
                {"model": str(e.get("model") or "")[:200], "url": str(e.get("url") or "")[:500], "api_key": str(e.get("api_key") or "")[:300]}
                for e in endpoints[:32]
                if isinstance(e, dict) and e.get("model") and str(e.get("url") or "").startswith(("http://", "https://"))
            ]
        advertised = clean_host(payload.get("host"))
        if advertised and advertised != item.get("host"):
            item["host"] = advertised
        elif host and not item.get("host"):
            item["host"] = host
        if payload.get("rpc_port"):
            item["rpc_port"] = clean_port(payload.get("rpc_port"), item.get("rpc_port") or DEFAULT_RPC_PORT)
        # v1.5.10i: worker agent version on every heartbeat (older agents only send it once, in "info").
        version = str(payload.get("agent_version") or "")[:20]
        if version:
            item["agent_version"] = version
        reported = payload.get("cache_clear")
        if isinstance(reported, dict):
            item["cache_clear_report"] = {
                "id": str(reported.get("id") or "")[:64],
                "state": str(reported.get("state") or "")[:20],
                "freed_bytes": max(0, int(reported.get("freed_bytes") or 0)) if str(reported.get("freed_bytes") or "0").lstrip("-").isdigit() else 0,
                "error": str(reported.get("error") or "")[:300],
                "source": str(reported.get("source") or "")[:20],
                "ts": float(reported.get("ts") or 0) if isinstance(reported.get("ts"), (int, float)) else 0.0,
            }
        # v1.6.1: rpc-server auto-update and master → worker model copy reports.
        for key, fields in (("rpc_update", ("state", "build", "from", "message")), ("model_copy", ("id", "state", "path", "error"))):
            reported = payload.get(key)
            if isinstance(reported, dict):
                clean = {name: str(reported.get(name) or "")[:300] for name in fields}
                for num in ("bytes", "total", "ts"):
                    value = reported.get(num)
                    if isinstance(value, (int, float)) and value >= 0:
                        clean[num] = value
                item[f"{key}_report"] = clean
        item["heartbeats"] = int(item.get("heartbeats") or 0) + 1
        _save(force=False)
        return dict(item)


def update(worker_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
    with _LOCK:
        item = _load().get(worker_id)
        if not item:
            return None
        for key, value in patch.items():
            item[key] = value
        _save()
        return dict(item)


def remove(worker_id: str) -> bool:
    with _LOCK:
        workers = _load()
        if worker_id not in workers:
            return False
        workers.pop(worker_id)
        _save()
        return True


def status_of(item: dict[str, Any], now: float | None = None) -> str:
    """online / degraded / stale / offline / disabled."""
    if not item.get("enabled", True):
        return "disabled"
    now = time.time() if now is None else now
    age = now - float(item.get("last_seen") or 0)
    if age > offline_after():
        return "offline"
    if age > stale_after():
        return "stale"
    rpc = item.get("rpc") or {}
    probe = item.get("probe") or {}
    in_use = bool(rpc.get("in_use") or probe.get("in_use"))
    running = bool(rpc.get("running") or in_use)
    if rpc and not running:
        return "degraded"
    # A failed TCP probe is normal while the master already holds the single RPC
    # connection; treat that as healthy when the worker reports running / in use.
    if probe and probe.get("ok") is False and not running:
        return "degraded"
    return "online"


def public(item: dict[str, Any], now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    last = float(item.get("last_seen") or 0)
    return {
        "id": item.get("id"),
        "name": item.get("name"),
        "host": item.get("host"),
        "rpc_port": int(item.get("rpc_port") or DEFAULT_RPC_PORT),
        "agent_port": int(item.get("agent_port") or DEFAULT_AGENT_PORT),
        "rpc_endpoint": rpc_endpoint(item),
        "enabled": bool(item.get("enabled", True)),
        "status": status_of(item, now),
        "last_seen": last,
        "last_seen_ago": max(0.0, round(now - last, 1)) if last else None,
        "joined_at": item.get("joined_at"),
        "info": item.get("info") or {},
        "telemetry": item.get("telemetry") or {},
        "rpc": item.get("rpc") or {},
        "probe": item.get("probe") or {},
        "endpoints": [{"model": e.get("model"), "url": e.get("url")} for e in (item.get("endpoints") or [])],
        "failures": int(item.get("failures") or 0),
        "status_page": f"http://{_url_host(item.get('host') or '')}:{int(item.get('agent_port') or DEFAULT_AGENT_PORT)}/",
    }


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def rpc_endpoint(item: dict[str, Any]) -> str:
    return f"{_url_host(str(item.get('host') or ''))}:{int(item.get('rpc_port') or DEFAULT_RPC_PORT)}"


def online_worker_gpus(now: float | None = None) -> list[dict[str, Any]]:
    """v1.6.2: GPUs of online cluster workers from their last heartbeat (VRAM in MB) for the
    dashboard telemetry and plugins' ctx.status.system()."""
    def num(value: Any) -> float | None:
        try:
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return None

    out: list[dict[str, Any]] = []
    for item in all_workers():
        if status_of(item, now) not in {"online", "degraded"}:
            continue
        for gpu in (item.get("telemetry") or {}).get("gpus") or []:
            used, total = num(gpu.get("vram_used")), num(gpu.get("vram_total"))
            out.append({
                "worker": item.get("name") or item.get("host") or item.get("id"),
                "worker_id": item.get("id"),
                "index": gpu.get("index"),
                "name": gpu.get("name"),
                "vram_used": int(used / 1048576) if used is not None else None,
                "vram_total": int(total / 1048576) if total is not None else None,
                "temp": num(gpu.get("temp")),
                "util": num(gpu.get("util")),
            })
    return out
