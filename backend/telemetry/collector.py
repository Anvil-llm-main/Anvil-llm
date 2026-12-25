"""Background telemetry poller with a 60-sample ring buffer."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from backend import throughput
from backend.telemetry import history as long_history
from backend.telemetry.gpu import read_gpus
from backend.telemetry.host import prime_cpu, read_cpu_temps, read_host, read_network

HISTORY_SECONDS = 60
# Keep in step with frontend TELEMETRY_POLL_MS (1000). A Settings control will plug in later.
INTERVAL_SECONDS = 1.0

_lock = asyncio.Lock()
_history: deque[dict] = deque(maxlen=HISTORY_SECONDS)
_latest: dict | None = None
_task: asyncio.Task | None = None
_subscribers: set[asyncio.Queue] = set()
_running = False


def _aggregate_gpus(gpus: list[dict]) -> dict:
    if not gpus:
        return {
            "available": False,
            "index": "all",
            "name": "No GPU detected",
            "util_percent": 0.0,
            "memory": {"used_mb": 0, "total_mb": 0, "percent": 0.0},
            "temperature_c": None,
            "power_w": None,
            "power_limit_w": None,
        }
    if len(gpus) == 1:
        return {**gpus[0], "index": gpus[0].get("index", 0)}
    used = sum(int(item.get("memory", {}).get("used_mb") or 0) for item in gpus)
    total = sum(int(item.get("memory", {}).get("total_mb") or 0) for item in gpus)
    temps = [item["temperature_c"] for item in gpus if item.get("temperature_c") is not None]
    powers = [item["power_w"] for item in gpus if item.get("power_w") is not None]
    limits = [item["power_limit_w"] for item in gpus if item.get("power_limit_w") is not None]
    util = sum(float(item.get("util_percent") or 0) for item in gpus) / len(gpus)
    names = ", ".join(str(item.get("name") or f"GPU {item.get('index')}") for item in gpus)
    return {
        "available": True,
        "index": "all",
        "name": names or "All GPUs",
        "util_percent": round(util, 1),
        "memory": {
            "used_mb": used,
            "total_mb": total,
            "percent": round((used / total) * 100, 1) if total else 0.0,
        },
        "temperature_c": max(temps) if temps else None,
        "power_w": round(sum(powers), 1) if powers else None,
        "power_limit_w": round(sum(limits), 1) if limits else None,
    }


def apply_gpu_filter(snapshot: dict, gpu: str | int | None = "all") -> dict:
    data = dict(snapshot)
    gpus = list(data.get("gpus") or [])
    raw = "all" if gpu is None else str(gpu).strip().lower()
    if raw in {"", "all", "*"}:
        data["gpu_filter"] = "all"
        data["gpu"] = _aggregate_gpus(gpus) if gpus else data.get("gpu")
        return data
    try:
        index = int(raw)
    except ValueError:
        data["gpu_filter"] = "all"
        data["gpu"] = _aggregate_gpus(gpus) if gpus else data.get("gpu")
        return data
    match = next((item for item in gpus if int(item.get("index", -1)) == index), None)
    data["gpu_filter"] = str(index)
    data["gpu"] = match or {
        "available": False,
        "index": index,
        "name": f"GPU {index} unavailable",
        "util_percent": 0.0,
        "memory": {"used_mb": 0, "total_mb": 0, "percent": 0.0},
        "temperature_c": None,
        "power_w": None,
        "power_limit_w": None,
    }
    return data


def history_point(snapshot: dict, gpu: str | int | None = "all") -> dict:
    filtered = apply_gpu_filter(snapshot, gpu)
    host = filtered.get("host") or {}
    selected = filtered.get("gpu") or {}
    memory = selected.get("memory") or {}
    ram = host.get("memory") or {}
    return {
        "ts": filtered.get("ts"),
        "cpu_percent": host.get("cpu_percent", 0),
        "memory_percent": ram.get("percent", 0),
        "gpu_util_percent": selected.get("util_percent", 0),
        "vram_percent": memory.get("percent", 0),
        "gpu_temp_c": selected.get("temperature_c"),
        "gpu_power_w": selected.get("power_w"),
        "tokens_per_sec": (filtered.get("throughput") or {}).get("tokens_per_sec", 0.0),
        "prompt_tokens_per_sec": (filtered.get("throughput") or {}).get("prompt_tokens_per_sec", 0.0),
        "rx_mb_per_sec": (filtered.get("network") or {}).get("rx_mb_per_sec", 0.0),
        "tx_mb_per_sec": (filtered.get("network") or {}).get("tx_mb_per_sec", 0.0),
        "memory_cached_gb": ram.get("cached_gb", 0.0),
        "memory_model_mmap_gb": ram.get("model_mmap_gb", 0.0),
    }


def _worker_gpus() -> list[dict]:
    """v1.6.2: connected cluster workers' GPUs (from heartbeats) for the dashboard."""
    try:
        from backend.cluster import store

        return store.online_worker_gpus()
    except Exception:  # noqa: BLE001
        return []


def take_snapshot() -> dict:
    gpu = read_gpus()
    temps = collect_temps(gpu.get("gpus") or [])
    try:
        from backend.temp_history import maybe_sample

        fans = [float(item["fan_percent"]) for item in temps if item.get("fan_percent") is not None]
        maybe_sample(temps, fan_percent=(sum(fans) / len(fans) if fans else None))
    except Exception:  # noqa: BLE001
        pass
    snapshot = {
        "ts": time.time(),
        "host": read_host(),
        "gpu_available": bool(gpu.get("gpu_available")),
        "gpu_source": gpu.get("source") or "none",
        "gpus": gpu.get("gpus") or [],
        "gpu": gpu.get("gpu"),
        "emulated": False,
        "throughput": throughput.snapshot(),
        "network": read_network(),
        "worker_gpus": _worker_gpus(),
        "temps": temps,
        "plugin_stats": get_plugin_stats(),
    }
    # --- DEV EMULATOR WIRING (remove with backend/runner/dev_emulator.py) ---
    try:
        from backend.runner.dev_emulator import apply_telemetry_overlay

        snapshot = apply_telemetry_overlay(snapshot)
    except ImportError:
        pass
    # --- end DEV EMULATOR WIRING ---
    return snapshot


def get_snapshot(gpu: str | int | None = "all") -> dict:
    current = _latest or take_snapshot()
    return apply_gpu_filter(current, gpu)


def get_history(gpu: str | int | None = "all") -> list[dict]:
    return [apply_gpu_filter(item, gpu) for item in list(_history)]


def get_payload(gpu: str | int | None = "all") -> dict:
    current = get_snapshot(gpu)
    return {
        "current": current,
        "history": get_history(gpu),
        "gpu_filter": current.get("gpu_filter", "all"),
        "history_seconds": HISTORY_SECONDS,
    }


def subscribe() -> asyncio.Queue:
    queue: asyncio.Queue = asyncio.Queue(maxsize=4)
    _subscribers.add(queue)
    return queue


def unsubscribe(queue: asyncio.Queue) -> None:
    _subscribers.discard(queue)


def _publish(snapshot: dict) -> None:
    stale = []
    for queue in list(_subscribers):
        try:
            queue.put_nowait(snapshot)
        except asyncio.QueueFull:
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                queue.put_nowait(snapshot)
            except asyncio.QueueFull:
                stale.append(queue)
    for queue in stale:
        _subscribers.discard(queue)


def publish_event(event: dict) -> int:
    """v1.5.6: push a one-off event (e.g. {"type": "restarting"}) to every telemetry socket."""
    message = {"__event__": dict(event)}
    sent = 0
    for queue in list(_subscribers):
        try:
            queue.put_nowait(message)
            sent += 1
        except asyncio.QueueFull:
            try:
                queue.get_nowait()
                queue.put_nowait(message)
                sent += 1
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass
    return sent


async def _run() -> None:
    prime_cpu()
    await asyncio.sleep(INTERVAL_SECONDS)
    while _running:
        started = time.monotonic()
        await throughput.poll_metrics()
        snapshot = take_snapshot()
        async with _lock:
            global _latest
            _latest = snapshot
            _history.append(snapshot)
        long_history.record(snapshot)
        _publish(snapshot)
        remaining = INTERVAL_SECONDS - (time.monotonic() - started)
        await asyncio.sleep(remaining if remaining > 0 else 0)


async def start_collector() -> None:
    global _task, _running
    if _task and not _task.done():
        return
    prime_cpu()
    snapshot = take_snapshot()
    async with _lock:
        global _latest
        _latest = snapshot
        _history.append(snapshot)
    long_history.record(snapshot)
    _running = True
    _task = asyncio.create_task(_run(), name="llm-dash-telemetry")


async def stop_collector() -> None:
    global _task, _running
    _running = False
    task = _task
    _task = None
    if task:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    _subscribers.clear()


# v1.6.2j: temperatures published by plugins (e.g. IPMI: CPU1, CPU2, Inlet, Exhaust).
TEMPS_TTL_SECONDS = 60.0
_plugin_temps: dict[str, dict] = {}


def publish_plugin_temps(plugin_id: str, entries: list[dict]) -> int:
    """Replace this plugin's temperature entries. They expire after TEMPS_TTL_SECONDS unless refreshed."""
    clean = []
    for item in entries or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()[:32]
        try:
            temp = float(item.get("temp_c"))
        except (TypeError, ValueError):
            continue
        if not label:
            continue

        def _num(key: str, default: float) -> float:
            try:
                return float(item.get(key))
            except (TypeError, ValueError):
                return default

        entry = {"label": label, "temp_c": round(temp, 1), "warn_c": _num("warn_c", 70.0), "crit_c": _num("crit_c", 85.0)}
        if item.get("fan_percent") is not None:
            try:
                entry["fan_percent"] = max(0.0, min(100.0, float(item.get("fan_percent"))))
            except (TypeError, ValueError):
                pass
        clean.append(entry)
    _plugin_temps[str(plugin_id)] = {"at": time.time(), "entries": clean[:32]}
    return len(clean)


def clear_plugin_temps(plugin_id: str) -> None:
    _plugin_temps.pop(str(plugin_id), None)


# v1.8.0g: subtle dashboard stats published by plugins. Unlike temperatures, these do not expire;
# they stay while the plugin is running and are cleared when it stops, is disabled, or unloads.
_STATS_STATES = {"active", "idle", "warn"}
_plugin_stats: dict[str, dict] = {}


def publish_plugin_stats(plugin_id: str, label: str, items: list[dict], *, state: str = "active") -> int:
    """Replace this plugin's dashboard stats pill. An empty item list removes it."""
    plugin_key = str(plugin_id)
    clean_label = (str(label or "").strip() or plugin_key)[:32]
    clean_state = str(state or "").strip().lower()
    if clean_state not in _STATS_STATES:
        clean_state = "active"
    clean_items: list[dict] = []
    seq = items if isinstance(items, (list, tuple)) else []
    for item in seq:
        if not isinstance(item, dict):
            continue
        raw_value = item.get("value")
        raw_label = item.get("label")
        value = "" if raw_value is None else str(raw_value).strip()[:24]
        item_label = "" if raw_label is None else str(raw_label).strip()[:32]
        if not value and not item_label:
            continue
        accent = item.get("accent", True)
        clean_items.append({"value": value, "label": item_label, "accent": True if accent is None else bool(accent)})
        if len(clean_items) >= 6:
            break
    if not clean_items:
        _plugin_stats.pop(plugin_key, None)
        return 0
    _plugin_stats[plugin_key] = {
        "plugin_id": plugin_key,
        "label": clean_label,
        "state": clean_state,
        "items": clean_items,
        "at": time.time(),
    }
    return len(clean_items)


def clear_plugin_stats(plugin_id: str) -> None:
    _plugin_stats.pop(str(plugin_id), None)


def get_plugin_stats() -> list[dict]:
    rows = [
        {"plugin_id": item["plugin_id"], "label": item["label"], "state": item["state"], "items": list(item["items"])}
        for item in list(_plugin_stats.values())
    ]
    rows.sort(key=lambda row: (str(row["label"]).lower(), str(row["plugin_id"])))
    return rows


def collect_temps(gpus: list[dict] | None = None) -> list[dict]:
    """Host GPUs, then host CPU sensors, then fresh plugin entries (de-duplicated by label)."""
    out: list[dict] = []
    seen: set[str] = set()

    def add(entry: dict) -> None:
        key = str(entry.get("label") or "").strip().lower()
        if not key or key in seen or entry.get("temp_c") is None:
            return
        seen.add(key)
        out.append(entry)

    for gpu in gpus or []:
        temp = gpu.get("temperature_c")
        if temp is None:
            continue
        add({"label": f"GPU{gpu.get('index', len(out))}", "temp_c": temp, "warn_c": 70.0, "crit_c": 80.0, "source": "host"})
    try:
        for entry in read_cpu_temps():
            add(entry)
    except Exception:  # noqa: BLE001
        pass
    now = time.time()
    for plugin_id, item in list(_plugin_temps.items()):
        if now - float(item.get("at") or 0) > TEMPS_TTL_SECONDS:
            _plugin_temps.pop(plugin_id, None)
            continue
        for entry in item.get("entries") or []:
            add({**entry, "source": f"plugin:{plugin_id}"})
    return out
