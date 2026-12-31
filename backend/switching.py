"""v1.5.3a: Dynamic Model Switching (Pro).

* Auto-swap on OpenAI-compatible ``/v1/*`` requests when the requested ``model`` is in the
  local Library but not loaded on any running instance.
* ``POST /v1/anvil/switch`` for an explicit switch (``model``, ``server_id``, ``ctx_size``, ...).
* One asyncio lock per instance serialises swaps; streaming clients get SSE keepalive
  comments (``: anvil-swapping``) while they wait so they do not time out.
* LRU eviction of idle instances, a pre-load memory check, per-client defaults and
  non-blocking swap webhooks.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import config

router = APIRouter(prefix="/api/switching", tags=["switching"])

SETTINGS_DEFAULTS: dict[str, str] = {
    "switch_enabled": "true",
    "switch_default_ctx": "0",
    "switch_lru_evict": "true",
    "switch_memory_check": "true",
    "switch_memory_headroom_mb": "1024",
    "switch_keepalive_seconds": "5",
    "switch_timeout_seconds": "600",
    "switch_max_loaded": "0",
}
WEBHOOKS_KEY = "switch_webhooks"
WEBHOOK_EVENTS = ("swap_start", "swap_complete", "swap_failed", "failover")
MAX_WEBHOOKS = 8
WEBHOOK_TIMEOUT = 5.0
KV_BYTES_PER_TOKEN = 160 * 1024  # rough f16 KV-cache estimate for a 7-14B GQA model
MODEL_OVERHEAD = 1.05
LIBRARY_CACHE_SECONDS = 20.0
MATCH_TYPES = ("client", "user_agent", "ip")

CLIENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS switch_client_defaults (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_type TEXT NOT NULL DEFAULT 'client',
    pattern TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    ctx_size INTEGER NOT NULL DEFAULT 0,
    server_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0
);
"""

_LOCKS: dict[str, asyncio.Lock] = {}
_LAST_USED: dict[str, float] = {}
_EVENTS: list[dict[str, Any]] = []
_EVENT_LIMIT = 50
_library_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])
_webhook_tasks: set[asyncio.Task] = set()


class SwitchError(HTTPException):
    pass


# --------------------------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------------------------
def _int_setting(key: str, low: int, high: int) -> int:
    try:
        value = int(config.get_setting(key, SETTINGS_DEFAULTS[key]) or SETTINGS_DEFAULTS[key])
    except (TypeError, ValueError):
        value = int(SETTINGS_DEFAULTS[key])
    return max(low, min(high, value))


def get_settings() -> dict[str, Any]:
    return {
        "enabled": config._as_bool(config.get_setting("switch_enabled", "true"), True),
        "default_ctx": _int_setting("switch_default_ctx", 0, 1_048_576),
        "lru_evict": config._as_bool(config.get_setting("switch_lru_evict", "true"), True),
        "memory_check": config._as_bool(config.get_setting("switch_memory_check", "true"), True),
        "memory_headroom_mb": _int_setting("switch_memory_headroom_mb", 0, 1_048_576),
        "keepalive_seconds": _int_setting("switch_keepalive_seconds", 1, 60),
        "timeout_seconds": _int_setting("switch_timeout_seconds", 10, 3600),
        "max_loaded": _int_setting("switch_max_loaded", 0, 256),
        "webhooks": get_webhooks(),
        "pro": is_pro(),
    }


def is_pro() -> bool:
    try:
        from backend.licensing import feature_allowed

        return feature_allowed("dynamic_switching")
    except Exception:  # noqa: BLE001
        return False


def active() -> bool:
    settings = get_settings()
    return bool(settings["enabled"] and settings["pro"])


def validate_webhook_url(raw: str) -> str:
    text = str(raw or "").strip()
    if not text or len(text) > 500 or any(ch in text for ch in "\x00\r\n\t "):
        raise ValueError("Webhook URL must be a single http(s) URL up to 500 characters.")
    parts = urlsplit(text)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("Webhook URL must start with http:// or https:// and include a host.")
    if parts.username or parts.password:
        raise ValueError("Put webhook credentials in the path or query, not user:pass@host.")
    return text


def get_webhooks() -> list[dict[str, Any]]:
    try:
        data = json.loads(config.get_setting(WEBHOOKS_KEY, "[]") or "[]")
    except ValueError:
        data = []
    out = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        events = [e for e in (item.get("events") or WEBHOOK_EVENTS) if e in WEBHOOK_EVENTS]
        out.append({"url": str(item["url"]), "events": events or list(WEBHOOK_EVENTS)})
    return out[:MAX_WEBHOOKS]


def set_webhooks(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    for item in items[:MAX_WEBHOOKS]:
        url = validate_webhook_url(item.get("url") if isinstance(item, dict) else item)
        events = item.get("events") if isinstance(item, dict) else None
        events = [e for e in (events or WEBHOOK_EVENTS) if e in WEBHOOK_EVENTS] or list(WEBHOOK_EVENTS)
        clean.append({"url": url, "events": events})
    config.set_setting(WEBHOOKS_KEY, json.dumps(clean))
    return get_webhooks()


def redact_url(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or "?"
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{host}{port}/…"


# --------------------------------------------------------------------------------------------
# per-client defaults
# --------------------------------------------------------------------------------------------
def init_schema(conn) -> None:
    conn.executescript(CLIENT_SCHEMA)


def list_client_defaults() -> list[dict[str, Any]]:
    with config.connect() as conn:
        init_schema(conn)
        rows = conn.execute("SELECT * FROM switch_client_defaults ORDER BY id").fetchall()
    return [dict(row) for row in rows]


_PATTERN_RE = re.compile(r"^[A-Za-z0-9 ._:/@()+\-]{1,120}$")
_SERVER_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{0,80}$")


def add_client_default(match_type: str, pattern: str, model: str = "", ctx_size: int = 0, server_id: str = "") -> dict[str, Any]:
    match_type = str(match_type or "client").strip().lower()
    if match_type not in MATCH_TYPES:
        raise ValueError("match_type must be client, user_agent or ip.")
    pattern = str(pattern or "").strip()
    if not _PATTERN_RE.match(pattern):
        raise ValueError("Pattern must be 1-120 letters, digits, spaces or ._:/@()+- characters.")
    if match_type == "ip":
        try:
            ipaddress.ip_network(pattern, strict=False)
        except ValueError as exc:
            raise ValueError("IP pattern must be an IP address or CIDR range.") from exc
    model = str(model or "").strip()[:4096]
    if "\x00" in model:
        raise ValueError("Invalid model.")
    server_id = str(server_id or "").strip()
    if not _SERVER_ID_RE.match(server_id):
        raise ValueError("Invalid server id.")
    ctx = int(ctx_size or 0)
    if ctx and not 256 <= ctx <= 1_048_576:
        raise ValueError("ctx_size must be 0 (default) or 256-1048576.")
    if not model and not ctx and not server_id:
        raise ValueError("Set at least a default model, ctx_size or instance.")
    with config.connect() as conn:
        init_schema(conn)
        count = conn.execute("SELECT COUNT(*) FROM switch_client_defaults").fetchone()[0]
        if count >= 100:
            raise ValueError("At most 100 client defaults.")
        cur = conn.execute(
            "INSERT INTO switch_client_defaults (match_type, pattern, model, ctx_size, server_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (match_type, pattern, model, ctx, server_id, time.time()),
        )
        row = conn.execute("SELECT * FROM switch_client_defaults WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


def delete_client_default(item_id: int) -> bool:
    with config.connect() as conn:
        init_schema(conn)
        return conn.execute("DELETE FROM switch_client_defaults WHERE id = ?", (int(item_id),)).rowcount > 0


def match_client_default(client: str = "", user_agent: str = "", ip: str = "") -> dict[str, Any] | None:
    try:
        rows = list_client_defaults()
    except Exception:  # noqa: BLE001
        return None
    client_l = (client or "").strip().lower()
    agent_l = (user_agent or "").strip().lower()
    for row in rows:
        pattern = str(row["pattern"]).strip()
        kind = row["match_type"]
        if kind == "client" and client_l and client_l == pattern.lower():
            return row
        if kind == "user_agent" and agent_l and agent_l.startswith(pattern.lower()):
            return row
        if kind == "ip" and ip:
            try:
                if ipaddress.ip_address(ip) in ipaddress.ip_network(pattern, strict=False):
                    return row
            except ValueError:
                continue
    return None


# --------------------------------------------------------------------------------------------
# library + memory
# --------------------------------------------------------------------------------------------
def library_models(force: bool = False) -> list[dict[str, Any]]:
    global _library_cache
    stamp, items = _library_cache
    if not force and items and time.monotonic() - stamp < LIBRARY_CACHE_SECONDS:
        return items
    from backend.models.scanner import scan_all_models

    try:
        items = [item for item in scan_all_models() if not item.get("is_projector") and item.get("kind") != "diffusion"]
    except Exception:  # noqa: BLE001
        items = []
    _library_cache = (time.monotonic(), items)
    return items


def _norm(text: str) -> str:
    value = str(text or "").strip().lower()
    return value[:-5] if value.endswith(".gguf") else value


_last_rescan = 0.0
RESCAN_MIN_SECONDS = 10.0


def find_library_model(name: str, *, rescan: bool = True) -> dict[str, Any] | None:
    global _last_rescan
    needle = str(name or "").strip()
    if not needle:
        return None
    passes = [False]
    if rescan and time.monotonic() - _last_rescan >= RESCAN_MIN_SECONDS:
        passes.append(True)
    for force in passes:
        if force:
            _last_rescan = time.monotonic()
        items = library_models(force=force)
        for item in items:
            if needle in {item.get("id"), item.get("path"), item.get("filename"), item.get("name")}:
                return item
        low = _norm(needle)
        for item in items:
            if low in {_norm(item.get("filename") or ""), _norm(item.get("name") or ""), _norm(Path(item.get("path") or "").name)}:
                return item
    return None


_CACHE_VALUE_BYTES = {
    "f32": 4.0, "fp32": 4.0,
    "f16": 2.0, "fp16": 2.0, "bf16": 2.0,
    "q8_0": 1.0, "q8_1": 1.0, "q8_k": 1.0, "int8": 1.0,
    "q5_0": 0.625, "q5_1": 0.625, "q5_k": 0.625,
    "q4_0": 0.5, "q4_1": 0.5, "q4_k": 0.5, "iq4_nl": 0.5, "iq4_xs": 0.5, "q4": 0.5,
}
_MEASURED_VRAM = config.DATA_DIR / "switch_measured_vram.json"


def _flag_tokens(flags: str) -> list[str]:
    return str(flags or "").replace("=", " ").split()


def _flag_value(flags: str, names: tuple[str, ...]) -> str:
    tokens = _flag_tokens(flags)
    lowered = {name.lower() for name in names}
    for index, token in enumerate(tokens):
        if token.lower() in lowered and index + 1 < len(tokens) and not tokens[index + 1].startswith("-"):
            return tokens[index + 1].strip().lower()
    return ""


def cache_value_bytes(payload: dict[str, Any] | None, which: str) -> float:
    """Bytes per KV value. f16 is 2, q8_0 is 1, q4 is 0.5."""
    payload = payload or {}
    flags = str(payload.get("extra_flags") or "")
    names = ("-ctk", "--cache-type-k", "--cache-type-k-") if which == "k" else ("-ctv", "--cache-type-v")
    named = _flag_value(flags, names)
    if named in _CACHE_VALUE_BYTES:
        return _CACHE_VALUE_BYTES[named]
    if which == "k" and payload.get("cache_type_k_q8"):
        return 1.0
    if which == "v" and payload.get("cache_type_v_q8"):
        return 1.0
    return 2.0


def _file_bytes(path: str) -> int:
    try:
        return max(0, int(Path(path).stat().st_size))
    except OSError:
        return 0


def _projector_path(model: dict[str, Any], payload: dict[str, Any]) -> str:
    choice = str(payload.get("mmproj") or "auto").strip()
    if choice.lower() in {"none", "off", "false", "cpu"}:
        return ""
    if choice and choice.lower() not in {"auto", ""}:
        return choice
    return str(model.get("mmproj") or "")


def _projector_on_gpu(payload: dict[str, Any]) -> bool:
    flags = str(payload.get("extra_flags") or "").lower()
    if "--no-mmproj-offload" in flags or "--no-mmproj" in flags:
        return False
    choice = str(payload.get("mmproj") or "auto").strip().lower()
    if choice in {"none", "off", "false", "cpu"}:
        return False
    try:
        layers = int(payload.get("layers") if payload.get("layers") is not None else 0)
    except (TypeError, ValueError):
        layers = 0
    device = str(payload.get("llama_device") or "auto").strip().lower()
    if layers <= 0 or device in {"cpu", "none"}:
        return False
    return True


def _draft_bytes(payload: dict[str, Any]) -> int:
    path = str(payload.get("spec_draft_model") or "").strip()
    if not path:
        return 0
    try:
        layers = int(payload.get("spec_draft_gpu_layers") or 0)
    except (TypeError, ValueError):
        layers = 0
    if layers <= 0:
        return 0
    return _file_bytes(path)


def estimate_bytes(model: dict[str, Any], ctx_size: int, payload: dict[str, Any] | None = None) -> int:
    size = int(model.get("size_bytes") or 0)
    if not size:
        size = _file_bytes(str(model.get("path") or ""))
    payload = payload or {}
    if payload and _projector_on_gpu(payload):
        projector = _projector_path(model, payload)
        if projector:
            size += _file_bytes(projector)
    if payload:
        size += _draft_bytes(payload)
    k_bytes = cache_value_bytes(payload, "k") if payload else 2.0
    v_bytes = cache_value_bytes(payload, "v") if payload else 2.0
    per_token = 0
    meta = model.get("context_meta") if isinstance(model.get("context_meta"), dict) else {}
    if meta and (k_bytes != 2.0 or v_bytes != 2.0):
        try:
            from backend.models.gguf_info import kv_bytes_per_token

            per_token = kv_bytes_per_token(meta, k_bytes=k_bytes, v_bytes=v_bytes)
        except Exception:  # noqa: BLE001
            per_token = 0
    if not per_token:
        base = int(model.get("kv_bytes_per_token") or 0) or KV_BYTES_PER_TOKEN
        # The stored figure is f16. Scale it by the cache types actually in use.
        per_token = int(base * ((k_bytes + v_bytes) / 4.0))
    return int(size * MODEL_OVERHEAD) + int(max(0, ctx_size) * per_token)


def _measured_key(server_id: str, model: dict[str, Any], ctx: int, payload: dict[str, Any]) -> str:
    parts = [
        server_id,
        str(model.get("path") or model.get("id") or ""),
        str(ctx),
        str(payload.get("layers") or ""),
        str(payload.get("tensor_split") or ""),
        str(payload.get("extra_flags") or ""),
        str(payload.get("mmproj") or ""),
        str(bool(payload.get("cache_type_k_q8"))),
        str(bool(payload.get("cache_type_v_q8"))),
        str(payload.get("spec_draft_model") or ""),
        str(payload.get("spec_draft_gpu_layers") or 0),
    ]
    return "|".join(parts)


def _load_measured() -> dict[str, Any]:
    try:
        data = json.loads(_MEASURED_VRAM.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def measured_vram(server_id: str, model: dict[str, Any], ctx: int, payload: dict[str, Any]) -> dict[str, Any] | None:
    row = _load_measured().get(_measured_key(server_id, model, ctx, payload))
    if not isinstance(row, dict):
        return None
    gpus = row.get("gpus") if isinstance(row.get("gpus"), dict) else {}
    cleaned = {}
    for key, value in gpus.items():
        try:
            cleaned[str(int(key))] = max(0, int(value))
        except (TypeError, ValueError):
            continue
    if not cleaned:
        return None
    return {"gpus": cleaned, "total": sum(cleaned.values())}


def gpu_used_bytes() -> dict[int, int]:
    used: dict[int, int] = {}
    try:
        from backend.telemetry.collector import get_snapshot

        snap = get_snapshot("all") or {}
        if snap.get("emulated"):
            return used
        for position, gpu in enumerate(snap.get("gpus") or []):
            mem = gpu.get("memory") or {}
            index = int(gpu.get("index") if gpu.get("index") is not None else position)
            used[index] = max(0, int(mem.get("used_mb") or 0)) * 1024 * 1024
    except Exception:  # noqa: BLE001
        return used
    return used


def record_measured_vram(server_id: str, model: dict[str, Any], ctx: int, payload: dict[str, Any], before: dict[int, int], after: dict[int, int]) -> None:
    gpus = {}
    for index, now in after.items():
        delta = max(0, int(now) - int(before.get(index, 0)))
        if delta > 0:
            gpus[str(index)] = delta
    if not gpus:
        return
    data = _load_measured()
    data[_measured_key(server_id, model, ctx, payload)] = {"gpus": gpus, "total": sum(gpus.values()), "at": time.time()}
    try:
        _MEASURED_VRAM.parent.mkdir(parents=True, exist_ok=True)
        _MEASURED_VRAM.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        return


def gpu_free_bytes() -> dict[int, int]:
    """Free VRAM in bytes, keyed by GPU index."""
    free: dict[int, int] = {}
    try:
        from backend.telemetry.collector import get_snapshot

        snap = get_snapshot("all") or {}
        if snap.get("emulated"):
            return free
        for position, gpu in enumerate(snap.get("gpus") or []):
            mem = gpu.get("memory") or {}
            index = int(gpu.get("index") if gpu.get("index") is not None else position)
            free[index] = max(0, int(mem.get("total_mb") or 0) - int(mem.get("used_mb") or 0)) * 1024 * 1024
    except Exception:  # noqa: BLE001
        return free
    return free


def available_memory_bytes() -> int:
    """Free system RAM plus free VRAM across GPUs (llama.cpp offloads layers to VRAM)."""
    total = 0
    try:
        import psutil

        total += int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend.telemetry.collector import get_snapshot

        snap = get_snapshot("all") or {}
        if not snap.get("emulated"):
            for gpu in snap.get("gpus") or []:
                mem = gpu.get("memory") or {}
                free_mb = max(0, int(mem.get("total_mb") or 0) - int(mem.get("used_mb") or 0))
                total += free_mb * 1024 * 1024
    except Exception:  # noqa: BLE001
        pass
    return total


def _runtime_bytes(runtime) -> int:
    try:
        return int(Path(runtime.model or "").stat().st_size * MODEL_OVERHEAD) + int(int(runtime.context or 0) * KV_BYTES_PER_TOKEN)
    except (OSError, TypeError, ValueError):
        return 0


# --------------------------------------------------------------------------------------------
# events + webhooks
# --------------------------------------------------------------------------------------------
def record_event(kind: str, **data: Any) -> dict[str, Any]:
    entry = {"event": kind, "ts": time.time(), **data}
    _EVENTS.append(entry)
    del _EVENTS[:-_EVENT_LIMIT]
    return entry


def recent_events() -> list[dict[str, Any]]:
    return list(reversed(_EVENTS))


async def _post_webhook(url: str, payload: dict[str, Any]) -> None:
    from backend.runner.manager import append_log

    try:
        async with httpx.AsyncClient(timeout=WEBHOOK_TIMEOUT, follow_redirects=False) as client:
            resp = await client.post(url, json=payload, headers={"User-Agent": "Anvil-LLM-Webhook", "Content-Type": "application/json"})
        if resp.status_code >= 400:
            append_log("WARN", "switching", "webhook", f"{redact_url(url)} returned HTTP {resp.status_code}")
    except Exception as exc:  # noqa: BLE001
        append_log("WARN", "switching", "webhook", f"{redact_url(url)} failed: {exc.__class__.__name__}")


def fire_webhooks(event: str, payload: dict[str, Any]) -> int:
    """Non-blocking: schedules one POST per matching webhook and returns how many."""
    from backend import __version__

    hooks = [hook for hook in get_webhooks() if event in hook["events"]]
    if not hooks:
        return 0
    body = {"event": event, "source": "Anvil-LLM", "version": __version__, "ts": time.time(), **payload}
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return 0
    for hook in hooks:
        task = loop.create_task(_post_webhook(hook["url"], body))
        _webhook_tasks.add(task)
        task.add_done_callback(_webhook_tasks.discard)
    return len(hooks)


# --------------------------------------------------------------------------------------------
# instance selection + swap
# --------------------------------------------------------------------------------------------
def touch(server_id: str) -> None:
    if server_id:
        _LAST_USED[server_id] = time.monotonic()
        try:
            from backend.runner.idle import note_request

            note_request(server_id)
        except Exception:  # noqa: BLE001
            pass


def lock_for(server_id: str) -> asyncio.Lock:
    lock = _LOCKS.get(server_id)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[server_id] = lock
    return lock


def is_swapping(server_id: str) -> bool:
    lock = _LOCKS.get(server_id)
    return bool(lock and lock.locked())


def _model_matches(runtime, model: dict[str, Any] | str) -> bool:
    if isinstance(model, dict):
        path = str(model.get("path") or "")
        try:
            return bool(path) and Path(runtime.model or "").resolve() == Path(path).resolve()
        except OSError:
            return runtime.model == path
    from backend.runner.router import _model_ids

    return str(model) in _model_ids(runtime)


def lru_order(runtimes: list) -> list:
    return sorted(runtimes, key=lambda item: _LAST_USED.get(item.id, 0.0))


def _skip_vram_evict(runtime) -> bool:
    """CPU-only and embedding servers stay up when a GPU model swap needs memory."""
    cfg = getattr(runtime, "config", None) or {}
    try:
        layers = int(getattr(runtime, "layers", None) if getattr(runtime, "layers", None) is not None else cfg.get("layers") or 0)
    except (TypeError, ValueError):
        layers = 0
    device = str(cfg.get("llama_device") or getattr(runtime, "llama_device", "") or "auto").strip().lower()
    assignment = str(getattr(runtime, "gpu_assignment", None) or cfg.get("gpu_assignment") or "auto").strip().lower()
    if layers <= 0 or device in {"cpu", "none"} or assignment in {"cpu", "none"}:
        return True
    try:
        from backend.runner.llama import embedding_mode

        if embedding_mode(runtime):
            return True
    except Exception:  # noqa: BLE001
        caps = {str(item) for item in (getattr(runtime, "detected_capabilities", None) or [])}
        enabled = getattr(runtime, "enabled_capabilities", None) or {}
        if "Embedding" in caps and "Chat" not in caps and enabled.get("Embedding", True) is not False:
            return True
    return False


def _config_model(server_id: str) -> str:
    from backend import servers_store
    from backend.runner.manager import get_runtime

    runtime = get_runtime(server_id)
    if runtime and runtime.model:
        return str(runtime.model)
    saved = servers_store.get_config(server_id) or {}
    card = saved.get("card") if isinstance(saved.get("card"), dict) else {}
    payload = saved.get("start_payload") if isinstance(saved.get("start_payload"), dict) else {}
    return str(payload.get("model") or card.get("model") or saved.get("model") or "")


def _config_matches_model(server_id: str, model: dict[str, Any]) -> bool:
    configured = _config_model(server_id)
    if not configured:
        return False
    path = str(model.get("path") or "")
    names = {str(model.get("name") or ""), str(model.get("id") or ""), Path(path).name, Path(path).stem}
    try:
        if path and Path(configured).resolve() == Path(path).resolve():
            return True
    except OSError:
        pass
    return configured in names or Path(configured).name in names or Path(configured).stem in names


def _runtime_for_config(server_id: str):
    from backend.runner.manager import ServerRuntime, get_runtime

    runtime = get_runtime(server_id)
    if runtime is not None:
        return runtime
    from backend import servers_store

    saved = servers_store.get_config(server_id) or {}
    card = saved.get("card") if isinstance(saved.get("card"), dict) else {}
    payload = saved.get("start_payload") if isinstance(saved.get("start_payload"), dict) else {}
    runtime = ServerRuntime(id=server_id)
    runtime.model = str(payload.get("model") or card.get("model") or "")
    runtime.extra_flags = str(payload.get("extra_flags") or card.get("extraFlags") or card.get("extra_flags") or "")
    runtime.kind = str(payload.get("kind") or card.get("kind") or "llama")
    try:
        runtime.layers = int(payload.get("layers") if payload.get("layers") is not None else card.get("layers") or 0)
    except (TypeError, ValueError):
        runtime.layers = 0
    runtime.config = dict(payload or card)
    runtime.detected_capabilities = list(payload.get("detected_capabilities") or card.get("detectedCapabilities") or [])
    runtime.enabled_capabilities = dict(payload.get("enabled_capabilities") or card.get("enabledCapabilities") or {})
    return runtime


def _swap_target_ok(server_id: str, model: dict[str, Any]) -> bool:
    """A chat swap may use this server only when it is a chat server, or it is configured for this model."""
    if _config_matches_model(server_id, model):
        return True
    runtime = _runtime_for_config(server_id)
    from backend.runner.router import _chat_capable

    if not _chat_capable(runtime):
        return False
    if _skip_vram_evict(runtime):
        return False
    return True


def pick_instance(server_id: str = "", model: dict[str, Any] | None = None) -> str:
    """Pick the server that should load ``model``.

    A stopped server configured with that model is preferred. A chat model is never swapped
    into an embedding, rerank, image, TTS, or CPU-only server unless that server is configured
    for the same model. A server another client is using is not taken.
    """
    from backend import inflight, servers_store
    from backend.runner.manager import get_runtime, running_servers

    busy = inflight.busy_instances()
    if server_id:
        if model is not None and not _swap_target_ok(server_id, model):
            raise HTTPException(
                status_code=409,
                detail=f"Server {server_id} cannot load {model.get('name') or 'that model'}. It is not a chat server for that model.",
            )
        if server_id in busy:
            raise HTTPException(status_code=409, detail=f"Server {server_id} is busy with another request.")
        return server_id

    if model is not None:
        for item in servers_store.list_configs():
            sid = str(item.get("id") or "")
            if not sid or not _config_matches_model(sid, model):
                continue
            runtime = get_runtime(sid)
            if runtime and runtime.status in {"running", "loading"} and _model_matches(runtime, model):
                return sid
            if sid in busy or is_swapping(sid):
                raise HTTPException(status_code=409, detail=f"The server configured for {model.get('name')} is busy.")
            return sid

    running = [item for item in running_servers() if item.status == "running"]
    idle = [item for item in running if item.id not in busy and not is_swapping(item.id)]
    if model is not None:
        idle = [item for item in idle if _swap_target_ok(item.id, model)]
    if idle:
        return lru_order(idle)[0].id
    if running and model is None:
        raise HTTPException(status_code=409, detail="Every running instance is busy; retry in a moment or pass server_id.")
    if model is not None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"No suitable server can load {model.get('name') or 'that model'}. "
                "Start the server configured for it, or free a chat server. "
                "Embedding, rerank, image, TTS, and CPU-only servers are not used for a chat model swap."
            ),
        )
    configs = servers_store.list_configs()
    if configs:
        return configs[0]["id"]
    raise HTTPException(status_code=503, detail="No server is configured. Add a server in Anvil-LLM first.")


def _base_payload(server_id: str) -> dict[str, Any]:
    from backend import servers_store
    from backend.runner.manager import get_runtime

    runtime = get_runtime(server_id)
    payload: dict[str, Any] = {}
    if runtime and runtime.config:
        payload = dict(runtime.config)
    if not payload:
        saved = servers_store.get_config(server_id) or {}
        payload = dict(saved.get("start_payload") or {})
        if not payload and saved:
            payload = {
                "name": saved.get("name") or server_id,
                "port": saved.get("port") or 1234,
                "context": saved.get("ctx_size") or 4096,
                "layers": saved.get("gpu_layers") or 0,
                "threads": saved.get("threads") or 0,
                "temperature": saved.get("temp") or 0.7,
                "extra_flags": saved.get("extra_flags") or "",
                "lan_bind": bool(saved.get("lan_bind")),
            }
    if not payload:
        raise HTTPException(status_code=404, detail=f"Server {server_id} was not found.")
    payload["id"] = server_id
    return payload


def _gpu_offloaded(server_id: str, runtime) -> bool:
    cfg = getattr(runtime, "config", None) or {}
    if not cfg:
        try:
            from backend import servers_store

            saved = servers_store.get_config(server_id) or {}
            cfg = dict(saved.get("start_payload") or {})
        except Exception:  # noqa: BLE001
            cfg = {}
    try:
        layers = int(cfg.get("layers") if cfg.get("layers") is not None else getattr(runtime, "layers", 0) or 0)
    except (TypeError, ValueError):
        layers = 0
    device = str(cfg.get("llama_device") or "auto").strip().lower()
    if layers <= 0 or device in {"cpu", "none"}:
        return False
    if runtime is not None and _skip_vram_evict(runtime) and layers <= 0:
        return False
    return bool(gpu_free_bytes())


def _split_parts(server_id: str, runtime, payload: dict[str, Any] | None = None) -> list[float]:
    cfg = dict(payload or {}) or (getattr(runtime, "config", None) or {})
    if not cfg:
        try:
            from backend import servers_store

            saved = servers_store.get_config(server_id) or {}
            cfg = dict(saved.get("start_payload") or {})
        except Exception:  # noqa: BLE001
            cfg = {}
    raw = str(cfg.get("tensor_split") or "").strip()
    if not raw:
        return []
    parts = []
    for item in raw.split(","):
        try:
            parts.append(max(0.0, float(item)))
        except ValueError:
            return []
    return parts


def _tensor_split_report(
    server_id: str,
    runtime,
    need: int,
    headroom: int,
    free: dict[int, int],
    reclaim: int,
    payload: dict[str, Any] | None = None,
    measured: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parts = _split_parts(server_id, runtime, payload)
    rows = []
    if not free:
        return {"fits": True, "rows": rows}
    indexes = list(free)
    measured_gpus = (measured or {}).get("gpus") if measured else None
    if measured_gpus:
        for index in indexes:
            want = int(measured_gpus.get(str(index), 0))
            have = int(free.get(index, 0)) + (reclaim if index == indexes[0] else 0)
            rows.append({"gpu": index, "need": want, "free": have})
        fits = all(row["need"] <= row["free"] for row in rows if row["need"] > 0)
        return {"fits": fits, "rows": rows, "measured": True}
    if not parts:
        return {"fits": True, "rows": rows}
    total = sum(parts) or 1.0
    fits = True
    budget = need + headroom
    for offset, share in enumerate(parts):
        if offset >= len(indexes):
            break
        index = indexes[offset]
        want = int(budget * (share / total))
        have = int(free.get(index, 0))
        if offset == 0:
            have += reclaim
        rows.append({"gpu": index, "need": want, "free": have})
        if want > have:
            fits = False
    return {"fits": fits, "rows": rows, "measured": False}


def _tensor_split_fits(server_id: str, runtime, need: int, headroom: int, free: dict[int, int], reclaim: int) -> bool:
    return bool(_tensor_split_report(server_id, runtime, need, headroom, free, reclaim).get("fits"))


def _gpu_lines(rows: list[dict[str, Any]]) -> str:
    bits = []
    for row in rows:
        bits.append(
            f"GPU {row['gpu']} needs ~{row['need'] / 1024**3:.1f} GB and has ~{row['free'] / 1024**3:.1f} GB free"
        )
    return "; ".join(bits)


def _check_memory(server_id: str, model: dict[str, Any], ctx: int, settings: dict[str, Any], payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Returns {need, have, evicted}; evicts idle LRU instances or raises 507."""
    from backend import inflight
    from backend.runner.manager import get_runtime, running_servers

    payload = payload or {}
    if not payload:
        try:
            payload = _base_payload(server_id)
        except HTTPException:
            payload = {}
    need = estimate_bytes(model, ctx, payload)
    measured = measured_vram(server_id, model, ctx, payload) if payload else None
    if measured and measured.get("total"):
        need = int(measured["total"])
    headroom = int(settings["memory_headroom_mb"]) * 1024 * 1024
    current = get_runtime(server_id)
    reclaim = _runtime_bytes(current) if current and current.status in {"running", "loading"} and not current.emulated else 0
    gpu_model = _gpu_offloaded(server_id, current)
    split = {"fits": True, "rows": []}
    if gpu_model:
        free = gpu_free_bytes()
        have = sum(free.values()) + (reclaim if current and not _skip_vram_evict(current) else 0)
        split = _tensor_split_report(server_id, current, need, headroom, free, reclaim, payload, measured)
    else:
        have = available_memory_bytes() + reclaim
    result = {"need": need, "have": have, "evict": [], "gpus": split.get("rows") or [], "try_anyway": False, "measured": bool(measured)}
    total_fits = need + headroom <= have
    split_fits = bool(split.get("fits"))
    if not settings["memory_check"] or (total_fits and split_fits):
        return result
    if settings["lru_evict"] and not total_fits:
        busy = inflight.busy_instances()
        candidates = [
            item for item in running_servers()
            if item.id != server_id and item.id not in busy and item.status == "running" and not is_swapping(item.id)
            and not _skip_vram_evict(item)
        ]
        for item in lru_order(candidates):
            if need + headroom <= have:
                break
            freed = _runtime_bytes(item)
            if freed <= 0:
                continue
            result["evict"].append(item.id)
            have += freed
        result["have"] = have
        total_fits = need + headroom <= have
        if gpu_model:
            split = _tensor_split_report(server_id, current, need, headroom, gpu_free_bytes(), reclaim + sum(
                _runtime_bytes(get_runtime(item_id)) for item_id in result["evict"]
            ), payload, measured)
            result["gpus"] = split.get("rows") or []
            split_fits = bool(split.get("fits"))
    if total_fits and split_fits:
        return result
    if total_fits and not split_fits:
        # The cards together have room. The per-GPU estimate can be wrong, so warn and try the load.
        result["try_anyway"] = True
        result["warning"] = (
            f"Memory estimate for {model.get('name')} does not fit the tensor split, but "
            f"~{have / 1024**3:.1f} GB is free in total. Trying the load. "
            + _gpu_lines(result["gpus"])
        )
        return result
    detail = (
        f"Not enough memory to load {model.get('name')}: needs ~{need / 1024**3:.1f} GB "
        f"(+{headroom / 1024**3:.1f} GB headroom) but only ~{have / 1024**3:.1f} GB is free"
    )
    if result["gpus"]:
        detail += ". " + _gpu_lines(result["gpus"])
    detail += " after evicting idle instances." if settings["lru_evict"] else ". Enable LRU eviction or free memory."
    raise HTTPException(status_code=507, detail=detail)


async def _evict_for_limit(server_id: str, settings: dict[str, Any]) -> list[str]:
    """Respect switch_max_loaded: unload idle LRU instances beyond the limit."""
    from backend import inflight
    from backend.runner.manager import running_servers, stop_runtime

    limit = int(settings.get("max_loaded") or 0)
    if limit <= 0:
        return []
    running = [item for item in running_servers() if item.id != server_id]
    over = len(running) + 1 - limit
    if over <= 0:
        return []
    busy = inflight.busy_instances()
    evicted = []
    victims = [r for r in running if r.id not in busy and not is_swapping(r.id) and not _skip_vram_evict(r)]
    for item in lru_order(victims)[:over]:
        await stop_runtime(item.id, user=False, persist=True)
        evicted.append(item.id)
    return evicted


async def switch_model(
    model_name: str,
    *,
    server_id: str = "",
    ctx_size: int | None = None,
    gpu_layers: int | None = None,
    reason: str = "api",
    client: str = "",
    force_reload: bool = False,
) -> dict[str, Any]:
    """Load ``model_name`` (a Library model) on an instance, serialised by that instance's lock."""
    from backend.runner.manager import (
        ServerStartBody,
        _TASKS,
        _capabilities_for_model,
        append_log,
        get_runtime,
        running_servers,
        start_server,
        stop_runtime,
    )

    settings = get_settings()
    if not settings["pro"]:
        raise HTTPException(status_code=403, detail="Dynamic Model Switching is a Pro feature.")
    model = find_library_model(model_name)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model {model_name!r} is not in the Anvil-LLM Library.")
    if ctx_size is not None and not 256 <= int(ctx_size) <= 1_048_576:
        raise HTTPException(status_code=400, detail="ctx_size must be between 256 and 1048576.")
    if gpu_layers is not None and not 0 <= int(gpu_layers) <= 999:
        raise HTTPException(status_code=400, detail="gpu_layers must be between 0 and 999.")
    if not force_reload and not server_id:
        for runtime in running_servers():
            if runtime.status == "running" and _model_matches(runtime, model) and (ctx_size is None or int(runtime.context) == int(ctx_size)):
                touch(runtime.id)
                return {"ok": True, "swapped": False, "server": runtime.public(), "model": model["name"]}
    sid = pick_instance(server_id, model)
    started = time.monotonic()
    async with lock_for(sid):
        runtime = get_runtime(sid)
        if (
            runtime and runtime.status == "running" and _model_matches(runtime, model) and not force_reload
            and (ctx_size is None or int(runtime.context) == int(ctx_size))
            and (gpu_layers is None or int(runtime.layers) == int(gpu_layers))
        ):
            touch(sid)
            return {"ok": True, "swapped": False, "server": runtime.public(), "model": model["name"]}
        payload = _base_payload(sid)
        ctx = int(ctx_size or settings["default_ctx"] or payload.get("context") or 4096)
        previous = (runtime.model_name if runtime else "") or ""
        label = payload.get("name") or sid
        event_base = {"server_id": sid, "server": label, "model": model["name"], "previous_model": previous, "ctx_size": ctx, "reason": reason, "client": client}
        try:
            memory = _check_memory(sid, model, ctx, settings, payload)
        except HTTPException as exc:
            record_event("swap_failed", **event_base, error=str(exc.detail))
            fire_webhooks("swap_failed", {**event_base, "error": str(exc.detail)})
            append_log("WARN", "switching", label, f"swap to {model['name']} refused: {exc.detail}")
            raise
        if memory.get("warning"):
            append_log("WARN", "switching", label, str(memory["warning"]))
        record_event("swap_start", **event_base)
        fire_webhooks("swap_start", event_base)
        append_log("INFO", "switching", label, f"dynamic swap: {previous or 'idle'} → {model['name']} (ctx {ctx}, {reason}{', client ' + client if client else ''})")
        evicted: list[str] = []
        try:
            from backend.plugins.hooks import request_release_vram

            await request_release_vram(gpu_index=None, reason="vram_eviction")
        except Exception:  # noqa: BLE001
            pass
        for victim in memory["evict"]:
            await stop_runtime(victim, user=False, persist=True)
            evicted.append(victim)
            append_log("INFO", "switching", victim, "evicted (least recently used) to free memory for a model swap")
        evicted += await _evict_for_limit(sid, settings)
        detected, enabled = _capabilities_for_model(model["path"])
        saved_enabled = payload.get("enabled_capabilities") if isinstance(payload.get("enabled_capabilities"), dict) else {}
        if saved_enabled:
            enabled = dict(enabled)
            for key, value in saved_enabled.items():
                if key in enabled:
                    enabled[key] = bool(value)
        payload.update(
            model=model["path"],
            model_name=model["name"],
            context=ctx,
            detected_capabilities=detected,
            enabled_capabilities=enabled,
            mmproj=payload.get("mmproj") or "auto",
        )
        if gpu_layers is not None:
            payload["layers"] = int(gpu_layers)
        body = ServerStartBody(**{k: v for k, v in payload.items() if k in ServerStartBody.model_fields})
        before_vram = gpu_used_bytes()
        try:
            if runtime and runtime.status in {"running", "loading"}:
                await stop_runtime(sid, user=False)
            await start_server(sid, body)
            task = _TASKS.get(sid)
            if task is not None:
                await asyncio.wait_for(asyncio.shield(task), timeout=settings["timeout_seconds"])
            runtime = get_runtime(sid)
            if not runtime or runtime.status != "running":
                raise HTTPException(status_code=502, detail=(runtime.error if runtime else "") or "The model did not start.")
        except HTTPException as exc:
            if memory.get("try_anyway") and settings["lru_evict"]:
                append_log("WARN", "switching", label, f"load failed after the memory warning ({exc.detail}); evicting idle instances and trying again")
                busy_ids = set()
                try:
                    from backend import inflight

                    busy_ids = inflight.busy_instances()
                except Exception:  # noqa: BLE001
                    busy_ids = set()
                victims = [
                    item for item in running_servers()
                    if item.id != sid and item.id not in busy_ids and item.status == "running" and not is_swapping(item.id)
                    and not _skip_vram_evict(item)
                ]
                for item in lru_order(victims):
                    await stop_runtime(item.id, user=False, persist=True)
                    evicted.append(item.id)
                try:
                    await start_server(sid, body)
                    task = _TASKS.get(sid)
                    if task is not None:
                        await asyncio.wait_for(asyncio.shield(task), timeout=settings["timeout_seconds"])
                    runtime = get_runtime(sid)
                    if not runtime or runtime.status != "running":
                        raise HTTPException(status_code=502, detail=(runtime.error if runtime else "") or "The model did not start.")
                except HTTPException as retry_exc:
                    record_event("swap_failed", **event_base, error=str(retry_exc.detail))
                    fire_webhooks("swap_failed", {**event_base, "error": str(retry_exc.detail)})
                    append_log("ERROR", "switching", label, f"swap to {model['name']} failed: {retry_exc.detail}")
                    raise
            else:
                record_event("swap_failed", **event_base, error=str(exc.detail))
                fire_webhooks("swap_failed", {**event_base, "error": str(exc.detail)})
                append_log("ERROR", "switching", label, f"swap to {model['name']} failed: {exc.detail}")
                raise
        except asyncio.TimeoutError:
            error = f"Model load timed out after {settings['timeout_seconds']} s."
            record_event("swap_failed", **event_base, error=error)
            fire_webhooks("swap_failed", {**event_base, "error": error})
            append_log("ERROR", "switching", label, error)
            raise HTTPException(status_code=504, detail=error) from None
        record_measured_vram(sid, model, ctx, payload, before_vram, gpu_used_bytes())
        _sync_card(sid, model, ctx)
        touch(sid)
        took = round(time.monotonic() - started, 2)
        record_event("swap_complete", **event_base, seconds=took, evicted=evicted)
        fire_webhooks("swap_complete", {**event_base, "seconds": took, "evicted": evicted})
        append_log("INFO", "switching", label, f"swap complete: {model['name']} ready in {took:g}s")
        return {"ok": True, "swapped": True, "seconds": took, "evicted": evicted, "server": runtime.public(), "model": model["name"]}


def _sync_card(server_id: str, model: dict[str, Any], ctx: int) -> None:
    """Keep the dashboard card in step with the model the instance now serves."""
    try:
        from backend import servers_store

        saved = servers_store.get_config(server_id)
        if not saved:
            return
        card = dict(saved.get("card") or {})
        card.update(id=server_id, model=model.get("id") or model.get("path"), context=ctx)
        servers_store.upsert_card(card)
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------------------------
# /v1 integration helpers
# --------------------------------------------------------------------------------------------
def request_overrides(body: dict[str, Any], headers: Any, remote: str = "") -> dict[str, Any]:
    """Apply per-client defaults and pull Anvil-only fields out of an OpenAI request body."""
    from backend import inflight

    extra = body.pop("anvil", None)
    extra = extra if isinstance(extra, dict) else {}
    url_name = ""
    try:
        from backend.agent_paths import current_agent

        url_name = current_agent()
    except Exception:  # noqa: BLE001
        url_name = ""
    client, source = inflight.client_from_headers(headers, remote, url_name=url_name)
    try:
        agent = headers.get("user-agent") or ""
        explicit = headers.get("x-anvil-client") or ""
        header_ctx = headers.get("x-anvil-ctx-size") or ""
        header_server = headers.get("x-anvil-server") or ""
    except Exception:  # noqa: BLE001
        agent = explicit = header_ctx = header_server = ""
    default = match_client_default(explicit, agent, source)
    out: dict[str, Any] = {"client": client, "source": source, "server_id": "", "ctx_size": None, "default": None}
    if default:
        out["default"] = default["id"]
        if not body.get("model") and default.get("model"):
            body["model"] = default["model"]
        if default.get("ctx_size"):
            out["ctx_size"] = int(default["ctx_size"])
        if default.get("server_id"):
            out["server_id"] = default["server_id"]
    ctx = extra.get("ctx_size") or header_ctx
    if ctx:
        try:
            out["ctx_size"] = int(ctx)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="ctx_size must be an integer.") from None
    server = str(extra.get("server_id") or header_server or "").strip()
    if server:
        if not _SERVER_ID_RE.match(server):
            raise HTTPException(status_code=400, detail="Invalid server id.")
        out["server_id"] = server
    return out


def serving_runtime(model: str | None, server_id: str = "", ctx_size: int | None = None):
    """The running instance already serving ``model`` (optionally on ``server_id`` / with ``ctx_size``)."""
    from backend.runner.manager import running_servers
    from backend.runner.router import _model_ids

    needle = str(model or "").strip()
    if not needle:
        return None
    pool = [item for item in running_servers() if item.status == "running" and (not server_id or item.id == server_id)]
    direct = [item for item in pool if needle in _model_ids(item)]
    if not direct:
        lib = find_library_model(needle, rescan=False)
        direct = [item for item in pool if lib and _model_matches(item, lib)]
    for item in direct:
        if ctx_size and int(item.context) != int(ctx_size):
            continue
        return item
    return None


def needs_swap(model: str | None, overrides: dict[str, Any]) -> bool:
    """True when the request should trigger a dynamic swap before it can be served."""
    if not active():
        return False
    needle = str(model or "").strip()
    if not needle:
        return False
    # v1.6.2f: wildcard names never trigger a swap, even if a library model name contains them.
    if needle.lower() in {"default", "auto"}:
        return False
    if serving_runtime(needle, overrides.get("server_id") or "", overrides.get("ctx_size")):
        return False
    return find_library_model(needle) is not None


# --------------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------------
class SwitchSettingsBody(BaseModel):
    enabled: bool | None = None
    default_ctx: int | None = Field(default=None, ge=0, le=1_048_576)
    lru_evict: bool | None = None
    memory_check: bool | None = None
    memory_headroom_mb: int | None = Field(default=None, ge=0, le=1_048_576)
    keepalive_seconds: int | None = Field(default=None, ge=1, le=60)
    timeout_seconds: int | None = Field(default=None, ge=10, le=3600)
    max_loaded: int | None = Field(default=None, ge=0, le=256)
    webhooks: list[dict[str, Any]] | None = None


@router.get("")
def read_switching() -> dict[str, Any]:
    return {**get_settings(), "client_defaults": list_client_defaults(), "events": recent_events()[:20], "match_types": list(MATCH_TYPES), "webhook_events": list(WEBHOOK_EVENTS)}


@router.post("")
def write_switching(body: SwitchSettingsBody) -> dict[str, Any]:
    if body.default_ctx and body.default_ctx < 256:
        raise HTTPException(status_code=400, detail="default_ctx must be 0 (keep the instance's) or at least 256.")
    for key in ("enabled", "lru_evict", "memory_check"):
        value = getattr(body, key)
        if value is not None:
            config.set_setting(f"switch_{key}", "true" if value else "false")
    for key in ("default_ctx", "memory_headroom_mb", "keepalive_seconds", "timeout_seconds", "max_loaded"):
        value = getattr(body, key)
        if value is not None:
            config.set_setting(f"switch_{key}", str(int(value)))
    if body.webhooks is not None:
        try:
            set_webhooks(body.webhooks)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return read_switching()


class ClientDefaultBody(BaseModel):
    match_type: str = Field(default="client", max_length=16)
    pattern: str = Field(..., min_length=1, max_length=120)
    model: str = Field(default="", max_length=4096)
    ctx_size: int = Field(default=0, ge=0, le=1_048_576)
    server_id: str = Field(default="", max_length=80)


@router.post("/clients")
def create_client_default(body: ClientDefaultBody) -> dict[str, Any]:
    try:
        item = add_client_default(body.match_type, body.pattern, body.model, body.ctx_size, body.server_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "item": item, "client_defaults": list_client_defaults()}


@router.delete("/clients/{item_id}")
def remove_client_default(item_id: int) -> dict[str, Any]:
    return {"ok": True, "removed": delete_client_default(item_id), "client_defaults": list_client_defaults()}


class WebhookTestBody(BaseModel):
    url: str = Field(..., max_length=500)


@router.post("/webhooks/test")
async def test_webhook(body: WebhookTestBody) -> dict[str, Any]:
    from backend import __version__

    try:
        url = validate_webhook_url(body.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = {"event": "test", "source": "Anvil-LLM", "version": __version__, "ts": time.time()}
    try:
        async with httpx.AsyncClient(timeout=WEBHOOK_TIMEOUT, follow_redirects=False) as client:
            resp = await client.post(url, json=payload, headers={"User-Agent": "Anvil-LLM-Webhook"})
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Webhook unreachable: {exc.__class__.__name__}") from exc
    return {"ok": resp.status_code < 400, "status_code": resp.status_code}


def estimate_for(model_name: str, ctx_size: int = 0) -> dict[str, Any]:
    model = find_library_model(model_name)
    if not model:
        raise HTTPException(status_code=404, detail="Model is not in the Library.")
    ctx = int(ctx_size or get_settings()["default_ctx"] or 4096)
    need = estimate_bytes(model, ctx)
    have = available_memory_bytes()
    return {"model": model["name"], "ctx_size": ctx, "estimate_bytes": need, "available_bytes": have, "fits": need <= have}


@router.get("/estimate")
def read_estimate(model: str, ctx_size: int = 0) -> dict[str, Any]:
    return estimate_for(model, ctx_size)

