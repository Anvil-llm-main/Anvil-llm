"""Cluster Control, master side: worker API, health monitor, RPC launch + /v1 routing.

Pro feature (v1.5.9): gated by ``backend.licensing.gate`` feature ``cluster_control``. On Free:
the dashboard cluster API answers 403, workers cannot join or heartbeat, a server never gets
``--rpc`` (policy "skip" starts locally, "fail" refuses), routing ignores worker endpoints and the
monitor does nothing. Workers can still leave, and the agent files stay downloadable. Workers
themselves are free and need no key (1 Pro key = 1 master, unlimited workers).
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import os
import re
import shlex
import time
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from backend import __version__
from backend.cluster import store

FEATURE = "cluster_control"
PRO_MESSAGE = "Cluster Control is a Pro feature. Add a Pro licence in Settings → Licence to use workers."


def cluster_allowed() -> bool:
    from backend.licensing.gate import feature_allowed

    try:
        return feature_allowed(FEATURE)
    except Exception:  # noqa: BLE001
        return False


def require_cluster() -> None:
    if not cluster_allowed():
        raise HTTPException(status_code=403, detail=PRO_MESSAGE)


# Dashboard endpoints use this dependency; agent endpoints check the gate themselves.
router = APIRouter(tags=["cluster"])
AGENT_FILE = Path(__file__).resolve().parent / "agent.py"
INSTALLER_FILE = Path(__file__).resolve().parents[2] / "deploy" / "anvil-worker.sh"
WINDOWS_INSTALLER_FILE = Path(__file__).resolve().parents[2] / "deploy" / "anvil-worker.ps1"
WINDOWS_LAUNCHER_FILE = Path(__file__).resolve().parents[2] / "deploy" / "anvil-worker.bat"
RPC_POLICIES = ("skip", "fail")

_MONITOR_TASK: asyncio.Task | None = None
_LAST_STATUS: dict[str, str] = {}
_RECOVERING: set[str] = set()
_EVENTS: list[dict[str, Any]] = []
_FAILOVER_TRIES: dict[str, list[float]] = {}
_HEALTH_FAILS: dict[str, int] = {}
_SEEN_LOG_TS: dict[str, float] = {}
_REJOIN_NOTIFIED: set[str] = set()

# v1.6.2e: short in-memory telemetry history per worker, so the Telemetry card can draw the same
# sparklines for a worker as for this host. The host sparkline keeps its last 60 samples
# (frontend telemetryHistory.slice(-60)); a worker keeps its last 60 heartbeats. Not persisted.
WORKER_HISTORY_POINTS = 60
_WORKER_HISTORY: dict[str, deque] = {}


def _pct(used: Any, total: Any) -> float:
    try:
        used_f, total_f = float(used), float(total)
    except (TypeError, ValueError):
        return 0.0
    if total_f <= 0:
        return 0.0
    return round(max(0.0, min(100.0, used_f / total_f * 100.0)), 1)


def _num(value: Any) -> float:
    try:
        return round(max(0.0, min(100.0, float(value))), 1)
    except (TypeError, ValueError):
        return 0.0


def record_worker_history(worker_id: str, telemetry: Any, now: float | None = None) -> None:
    """Append one compact sample (cpu %, ram %, per-GPU util % / vram %) from a worker heartbeat."""
    if not worker_id or not isinstance(telemetry, dict):
        return
    gpus = []
    for position, gpu in enumerate([g for g in (telemetry.get("gpus") or [])[:16] if isinstance(g, dict)]):
        try:
            index = int(gpu.get("index", position))
        except (TypeError, ValueError):
            index = position
        gpus.append({"index": index, "util": _num(gpu.get("util")), "vram": _pct(gpu.get("vram_used"), gpu.get("vram_total"))})
    point = {
        "ts": round(time.time() if now is None else now, 1),
        "cpu": _num(telemetry.get("cpu_percent")),
        "ram": _pct(telemetry.get("ram_used"), telemetry.get("ram_total")),
        "gpus": gpus,
    }
    _WORKER_HISTORY.setdefault(worker_id, deque(maxlen=WORKER_HISTORY_POINTS)).append(point)


def clear_worker_history(worker_id: str) -> None:
    _WORKER_HISTORY.pop(worker_id, None)


def worker_history_view(worker_id: str) -> dict[str, Any]:
    """Aligned arrays (oldest first): ts, cpu, ram and, per GPU index, util and vram."""
    points = list(_WORKER_HISTORY.get(worker_id) or [])
    indexes = sorted({g["index"] for p in points for g in p["gpus"]})
    gpus = {}
    for index in indexes:
        util, vram = [], []
        for p in points:
            match = next((g for g in p["gpus"] if g["index"] == index), None)
            util.append(match["util"] if match else 0.0)
            vram.append(match["vram"] if match else 0.0)
        gpus[str(index)] = {"util": util, "vram": vram}
    return {
        "worker_id": worker_id,
        "max_points": WORKER_HISTORY_POINTS,
        "interval": store.heartbeat_interval(),
        "ts": [p["ts"] for p in points],
        "cpu": [p["cpu"] for p in points],
        "ram": [p["ram"] for p in points],
        "gpus": gpus,
    }
_FAILOVER_WINDOW = 300.0
_FAILOVER_MAX_TRIES = 3
_HEALTH_FAIL_LIMIT = 2
_RPC_FAIL_RE = re.compile(
    r"RPC handshake failed|Remote RPC server crashed|failed to connect(?: to RPC)?|"
    r"ggml_rpc|RPC server version mismatch|rpc error",
    re.I,
)


def _log(level: str, instance: str, message: str) -> None:
    try:
        from backend.runner.manager import append_log

        append_log(level, "cluster", instance, message)
    except Exception:  # noqa: BLE001
        pass


def _event(kind: str, worker: dict[str, Any] | None, message: str) -> None:
    _EVENTS.insert(0, {
        "ts": time.time(),
        "kind": kind,
        "worker_id": (worker or {}).get("id"),
        "worker": (worker or {}).get("name"),
        "message": message,
    })
    del _EVENTS[100:]


def notify_cluster(title: str, detail: str = "", kind: str = "warning") -> None:
    """Log plus an Anvil notification (telemetry socket → notification bell)."""
    _log("WARN" if kind in {"warning", "error"} else "INFO", "cluster", title + (f" — {detail}" if detail else ""))
    try:
        from backend.telemetry.collector import publish_event

        publish_event({"type": "notification", "title": title, "detail": detail, "kind": kind})
    except Exception:  # noqa: BLE001
        pass


def worker_build_mismatch(item: dict[str, Any], master_build: str | None = None) -> bool:
    build = master_build if master_build is not None else master_llama_build()
    worker_build = str((item.get("rpc") or {}).get("build") or "")
    return bool(build and worker_build and worker_build != build)


def rpc_reports_ready(rpc: dict[str, Any] | None) -> bool:
    rpc = rpc or {}
    return bool(rpc.get("running") or rpc.get("in_use"))


def annotate_rpc_in_use(worker_id: str, rpc: dict[str, Any] | None) -> dict[str, Any]:
    """Mark rpc as in use when the process is up but a running server holds the only slot."""
    data = dict(rpc or {})
    if data.get("in_use") or data.get("running"):
        return data
    if not data.get("process"):
        return data
    if any(getattr(rt, "status", "") in {"running", "loading"} for rt in _servers_using(worker_id)):
        data["in_use"] = True
        data["running"] = True
        if not data.get("label"):
            data["label"] = "in use"
        if data.get("error") in {"starting", "not running"}:
            data["error"] = ""
    return data


def worker_is_usable(item: dict[str, Any] | None, *, now: float | None = None) -> bool:
    """True when a ticked worker can be used (or already is being used) for RPC."""
    if not item:
        return False
    state = store.status_of(item, now)
    if state in {"offline", "stale", "disabled"}:
        return False
    if worker_build_mismatch(item):
        return False
    return rpc_reports_ready(item.get("rpc")) or state == "online"


def worker_is_unreachable(item: dict[str, Any] | None, *, now: float | None = None) -> bool:
    if not item:
        return True
    return not worker_is_usable(item, now=now)


def _worker_label(item: dict[str, Any] | None, worker_id: str = "") -> str:
    return str((item or {}).get("name") or (item or {}).get("id") or worker_id or "worker")


def missing_ticked_workers(runtime: Any, *, now: float | None = None) -> list[dict[str, Any]]:
    missing: list[dict[str, Any]] = []
    for wid in selected_workers(runtime):
        item = store.get_worker(wid)
        if worker_is_unreachable(item, now=now):
            missing.append(item or {"id": wid, "name": wid})
    return missing


def pending_rejoin_workers(runtime: Any, *, now: float | None = None) -> list[dict[str, Any]]:
    active = set(getattr(runtime, "rpc_workers", None) or [])
    found: list[dict[str, Any]] = []
    for wid in selected_workers(runtime):
        if wid in active:
            continue
        item = store.get_worker(wid)
        if item and worker_is_usable(item, now=now):
            found.append(item)
    return found


def _prune_failover_tries(sid: str, now: float | None = None) -> list[float]:
    stamp = time.time() if now is None else now
    recent = [ts for ts in _FAILOVER_TRIES.get(sid, []) if stamp - ts < _FAILOVER_WINDOW]
    if recent:
        _FAILOVER_TRIES[sid] = recent
    else:
        _FAILOVER_TRIES.pop(sid, None)
    return recent


def failover_allowed(sid: str) -> bool:
    return len(_prune_failover_tries(sid)) < _FAILOVER_MAX_TRIES


def record_failover_try(sid: str) -> None:
    _FAILOVER_TRIES.setdefault(sid, []).append(time.time())
    _prune_failover_tries(sid)


def server_has_active_requests(server_id: str) -> bool:
    try:
        from backend import inflight

        return any(str(item.get("instance_id") or "") == str(server_id) for item in inflight.active(limit=256))
    except Exception:  # noqa: BLE001
        return False


def probe_timeout() -> float:
    try:
        return max(0.2, min(30.0, float(os.environ.get("ANVIL_CLUSTER_PROBE_TIMEOUT", "3"))))
    except ValueError:
        return 3.0


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def _client_host(request: Request) -> str:
    from backend.client_ip import client_ip_from_request

    return store.clean_host(client_ip_from_request(request))


def parse_llama_build(text: str) -> str:
    """Return a real llama.cpp nightly tag such as ``b6123``, or ``""``.

    ``version: 1.1.1`` must not become ``b1``: only a 3–6 digit build number is accepted
    (from ``b6123``, ``version: 6123 (abcdef)``, or ``version: 1.1.0-dev (build 12774, …)``).
    """
    raw = str(text or "")
    match = (
        re.search(r"\bb(\d{3,6})\b", raw, re.I)
        or re.search(r"\bbuild\s+(\d{3,6})\b", raw, re.I)
        or re.search(r"version:\s*(\d{3,6})\b", raw, re.I)
    )
    return f"b{int(match.group(1))}" if match else ""


def _first_build(texts: list[str]) -> str:
    for text in texts:
        tag = parse_llama_build(text)
        if tag:
            return tag
    return ""


def master_llama_build() -> str:
    """``b6123`` for the llama.cpp core *actually in use* on the master.

    Prefers the running/installed binary under ``llama-core/current`` (and
    ``llama-server --version``, including ``(build 12774)``). The updater cache
    (``latest.json``) may name a newer nightly that is only available, not
    installed — that must not be reported, or workers will fetch the wrong RPC
    build and the cluster card will show a false mismatch.
    """
    installed: list[str] = []
    cached: list[str] = []
    try:
        from backend.updater.core import _paths, _read_cache, find_llama_server, llama_server_version

        binary = find_llama_server()
        installed.append(llama_server_version(binary) or "")
        if binary:
            installed.append(str(binary))
        current = _paths()["current"]
        if current.exists():
            installed.append(str(current))
            try:
                installed.extend(path.name for path in current.iterdir())
                installed.extend(str(path) for path in current.rglob("*") if path.name)
            except OSError:
                pass
        cache = _read_cache() or {}
        release = cache.get("release") if isinstance(cache, dict) else None
        if isinstance(release, dict):
            cached.extend([str(release.get("tag") or ""), str(release.get("name") or ""), str(release.get("asset") or "")])
            asset = release.get("asset")
            if isinstance(asset, dict):
                cached.extend([str(asset.get("name") or ""), str(asset.get("url") or "")])
    except Exception:  # noqa: BLE001
        pass
    return _first_build(installed) or _first_build(cached)


_RPC_HANDSHAKE_RE = re.compile(r"RPC (?:server version mismatch|handshake failed)[^\n]*", re.I)
# Tail read from each runtime log when checking recent RPC handshake lines.
RUNTIME_LOG_TAIL_BYTES = 256 * 1024
_RUNTIME_LOG_TAIL_CACHE: dict[str, tuple[int, float, str]] = {}


def _runtime_log_tail(path: Path) -> str:
    stat = path.stat()
    key = str(path)
    cached = _RUNTIME_LOG_TAIL_CACHE.get(key)
    if cached and cached[0] == stat.st_size and cached[1] == stat.st_mtime:
        return cached[2]
    with path.open("rb") as handle:
        if stat.st_size > RUNTIME_LOG_TAIL_BYTES:
            handle.seek(-RUNTIME_LOG_TAIL_BYTES, os.SEEK_END)
        body = handle.read().decode("utf-8", errors="replace")
    _RUNTIME_LOG_TAIL_CACHE[key] = (stat.st_size, stat.st_mtime, body)
    return body


def rpc_handshake_issues(limit: int = 6) -> list[dict[str, Any]]:
    """Recent RPC handshake / version-mismatch lines from the current llama-server log session."""
    try:
        from backend import config
    except Exception:  # noqa: BLE001
        return []
    log_dir = Path(config.DATA_DIR) / "runtime-logs"
    if not log_dir.is_dir():
        return []
    found: list[dict[str, Any]] = []
    try:
        paths = sorted(log_dir.glob("llama-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    for path in paths[:12]:
        try:
            body = _runtime_log_tail(path)
        except OSError:
            continue
        session = body
        lower = body.lower()
        idx = lower.rfind("llama_server: initializing")
        if idx != -1:
            session = body[idx:]
        messages: list[str] = []
        for match in _RPC_HANDSHAKE_RE.findall(session):
            line = " ".join(match.split())
            if line and line not in messages:
                messages.append(line)
        if not messages:
            continue
        server_id = path.stem[6:] if path.stem.startswith("llama-") else path.stem
        found.append({"server_id": server_id, "log": path.name, "messages": messages[-3:]})
        if len(found) >= limit:
            break
    return found


def _runtime_model_label(rt: Any) -> str:
    """Friendly loaded-model name, else the model file's base name."""
    name = str(getattr(rt, "model_name", None) or "").strip()
    if name:
        return name
    raw = str(getattr(rt, "model", None) or "").replace("\\", "/").rstrip("/")
    file = raw.split("/")[-1]
    if file.lower().endswith(".gguf"):
        file = file[:-5]
    return file


# ---------------------------------------------------------------------------------------
# v1.5.10i: "Clear cache" per worker, delivered in the heartbeat reply
# ---------------------------------------------------------------------------------------
CACHE_CLEAR_MIN_AGENT = (1, 2, 0)
CACHE_CLEAR_UNSUPPORTED = "Update the worker to use this (re-run worker setup, option 1)."
CACHE_CLEAR_PICKUP_TIMEOUT = 120.0
CACHE_CLEAR_RUN_TIMEOUT = 1800.0


def _agent_version_tuple(text: Any) -> tuple[int, ...]:
    parts = re.findall(r"\d+", str(text or ""))
    return tuple(int(p) for p in parts[:3]) if parts else ()


def worker_agent_version(item: dict[str, Any]) -> str:
    return str(item.get("agent_version") or (item.get("info") or {}).get("agent_version") or "")


def worker_supports_cache_clear(item: dict[str, Any]) -> bool:
    version = _agent_version_tuple(worker_agent_version(item))
    return bool(version) and version >= CACHE_CLEAR_MIN_AGENT


def _local_cache_clear_report(item: dict[str, Any], command: dict[str, Any]) -> dict[str, Any] | None:
    report = item.get("cache_clear_report") if isinstance(item.get("cache_clear_report"), dict) else {}
    if not report or report.get("source") != "local":
        return None
    if command and report.get("id") == command.get("id"):
        return None
    if command and float(report.get("ts") or 0) <= float(command.get("requested_at") or 0):
        return None
    return report


def cache_clear_view(item: dict[str, Any], now: float) -> dict[str, Any]:
    """State of the last/queued cache clear for the Cluster page."""
    supported = worker_supports_cache_clear(item)
    command = item.get("cache_clear") if isinstance(item.get("cache_clear"), dict) else {}
    view: dict[str, Any] = {
        "supported": supported,
        "agent_version": worker_agent_version(item),
        "state": "",
        "message": "",
        "freed_bytes": 0,
        "requested_at": None,
        "finished_at": None,
    }
    state = str(command.get("state") or "")
    requested = float(command.get("requested_at") or 0)
    delivered = float(command.get("delivered_at") or 0)
    report = item.get("cache_clear_report") if isinstance(item.get("cache_clear_report"), dict) else {}
    same = bool(report) and bool(command) and report.get("id") == command.get("id")
    local = _local_cache_clear_report(item, command)
    if not command and not local:
        if not supported:
            view["message"] = CACHE_CLEAR_UNSUPPORTED
        return view
    if local:
        # A newer clear started on the worker itself (`anvil-worker cache-clear`).
        report, same, command = local, True, {}
        state = str(local.get("state") or "")
    if state in {"pending", "clearing"}:
        if same and report.get("state") in {"clearing", "done", "failed"}:
            state = report["state"]
        if state in {"pending", "clearing"}:
            if state == "pending" and now - requested > CACHE_CLEAR_PICKUP_TIMEOUT:
                if store.status_of(item, now) in {"offline", "stale"}:
                    view["message"] = "Waiting for the worker to come back online."
                elif not supported:
                    state = "unsupported"
            if state == "clearing" and now - max(requested, delivered) > CACHE_CLEAR_RUN_TIMEOUT:
                state = "failed"
                view["message"] = "The worker did not report back. Check the worker log."
    view["state"] = state
    view["requested_at"] = requested or None
    if state in {"done", "failed"}:
        view["freed_bytes"] = int((report.get("freed_bytes") if same else command.get("freed_bytes")) or 0)
        view["finished_at"] = float(command.get("finished_at") or 0) or (report.get("ts") if same else None) or None
        if state == "failed" and not view["message"]:
            view["message"] = str((report.get("error") if same else command.get("error")) or "Cache clear failed.")
    if state == "unsupported":
        view["message"] = CACHE_CLEAR_UNSUPPORTED
    return view


def _servers_using(worker_id: str) -> list[Any]:
    from backend.runner.manager import running_servers

    return [rt for rt in running_servers() if worker_id in (getattr(rt, "rpc_workers", None) or [])]


def _worker_view(item: dict[str, Any], now: float, master_build: str) -> dict[str, Any]:
    view = store.public(item, now)
    view["servers"] = [
        {
            "id": rt.id,
            "name": rt.name or rt.id,
            "status": rt.status,
            "model": _runtime_model_label(rt),
            "load_stage": str((getattr(rt, "load", None) or {}).get("stage_text") or "") if rt.status == "loading" else "",
        }
        for rt in _servers_using(item["id"])
    ]
    worker_build = str((item.get("rpc") or {}).get("build") or "")
    view["agent_version"] = worker_agent_version(item)
    view["cache_clear"] = cache_clear_view(item, now)
    view["model_copy"] = model_copy_view(item)
    view["rpc_update"] = item.get("rpc_update_report") if isinstance(item.get("rpc_update_report"), dict) else {}
    view["can_copy_model"] = _agent_version_tuple(view["agent_version"]) >= (1, 3, 0)
    try:
        from backend import throughput

        live = throughput.live_stats()
    except Exception:  # noqa: BLE001
        live = {}
    for server in view["servers"]:
        stats = live.get(server["id"])
        server["live"] = stats if isinstance(stats, dict) else None
    view["build_mismatch"] = bool(master_build and worker_build and worker_build != master_build)
    # A version mismatch must not show as "online" / up — the RPC handshake will fail.
    if view["build_mismatch"] and view["status"] == "online":
        view["status"] = "mismatch"
    return view


async def probe_rpc(item: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
    """TCP connect to the worker's rpc-server (no RPC traffic, so it never disturbs a session)."""
    host = str(item.get("host") or "")
    port = int(item.get("rpc_port") or store.DEFAULT_RPC_PORT)
    started = time.perf_counter()
    result: dict[str, Any] = {"ok": False, "checked_at": time.time()}
    if not host:
        result["error"] = "worker has no address"
        return result
    try:
        _reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout or probe_timeout())
        writer.close()
        try:
            await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        result.update(ok=True, latency_ms=round((time.perf_counter() - started) * 1000, 1))
    except (asyncio.TimeoutError, OSError) as exc:
        rpc = item.get("rpc") or {}
        used = bool(_servers_using(item.get("id") or ""))
        if rpc.get("in_use") or used:
            peer = str(rpc.get("peer") or "")
            result.update(ok=True, in_use=True, peer=peer, error="")
            result["note"] = "in use (rpc-server takes one client)"
            return result
        if isinstance(exc, asyncio.TimeoutError):
            result["error"] = f"timed out after {timeout or probe_timeout():g}s"
        else:
            result["error"] = getattr(exc, "strerror", None) or str(exc)
    return result


# ---------------------------------------------------------------------------------------
# RPC launch support (called from the llama-server runner)
# ---------------------------------------------------------------------------------------
def selected_workers(runtime: Any) -> list[str]:
    raw = (getattr(runtime, "config", None) or {}).get("rpc_workers") or []
    seen: list[str] = []
    for item in raw if isinstance(raw, (list, tuple)) else []:
        text = str(item or "").strip()
        if text and text not in seen:
            seen.append(text)
    return seen


async def resolve_rpc_endpoints(runtime: Any) -> list[str]:
    """Pick the usable workers for ``runtime`` right before llama-server starts.

    * ``rpc_policy = "skip"`` (default): unreachable workers are left out and the server starts
      on the rest (or this machine alone); a log line says which were skipped.
    * ``rpc_policy = "fail"``: any unreachable worker cancels the start with a clear error.
    """
    ids = selected_workers(runtime)
    runtime.rpc_workers = []
    runtime.rpc_endpoints = []
    runtime.rpc_skipped = []
    if not ids:
        return []
    policy = str((runtime.config or {}).get("rpc_policy") or "skip")
    label = runtime.name or runtime.id
    if not cluster_allowed():
        runtime.rpc_skipped = list(ids)
        if policy == "fail":
            raise HTTPException(status_code=403, detail=PRO_MESSAGE + " Start cancelled (worker policy: fail).")
        _log("WARN", label, "Cluster Control is a Pro feature; starting on this machine only.")
        return []
    usable: list[tuple[str, str]] = []
    problems: list[str] = []
    items = [(wid, store.get_worker(wid)) for wid in ids]

    async def _check(wid: str, item: dict[str, Any] | None) -> tuple[str, str | None]:
        if not item:
            return wid, "is no longer in the cluster"
        state = store.status_of(item)
        if state in {"disabled", "offline", "stale"}:
            return wid, f"is {state}"
        if worker_build_mismatch(item):
            return wid, "has a different llama.cpp build than the master"
        rpc = annotate_rpc_in_use(wid, item.get("rpc") or {})
        if rpc and not rpc_reports_ready(rpc):
            return wid, "reports rpc-server is not running" + (f" ({rpc.get('error')})" if rpc.get("error") else "")
        if rpc.get("in_use"):
            return wid, None
        probe = await probe_rpc({**item, "rpc": rpc})
        store.update(wid, {"probe": probe})
        if probe.get("in_use") or probe.get("ok"):
            return wid, None
        return wid, f"rpc-server at {store.rpc_endpoint(item)} did not answer ({probe.get('error')})"

    results = await asyncio.gather(*(_check(wid, item) for wid, item in items))
    for (wid, item), (_, problem) in zip(items, results):
        name = (item or {}).get("name") or wid
        if problem:
            problems.append(f"{name} {problem}")
            runtime.rpc_skipped.append(wid)
        else:
            usable.append((wid, store.rpc_endpoint(item)))
    if problems and policy == "fail":
        raise HTTPException(status_code=503, detail="Cluster worker unavailable: " + "; ".join(problems) + ". Start cancelled (worker policy: fail).")
    if problems:
        where = f"{len(usable)} worker(s)" if usable else "this machine only"
        _log("WARN", label, "Skipping " + "; ".join(problems) + f" — starting on {where}.")
    runtime.rpc_workers = [wid for wid, _ in usable]
    runtime.rpc_endpoints = [endpoint for _, endpoint in usable]
    skipped_names = []
    for wid in runtime.rpc_skipped:
        skipped_item = store.get_worker(wid) or {}
        skipped_names.append(_worker_label(skipped_item, wid))
    runtime.rpc_skipped_names = skipped_names
    if usable:
        where = ", ".join(runtime.rpc_endpoints)
        if rpc_worker_only_enabled(runtime):
            _log("INFO", label, f"Distributed inference over RPC (worker only, host GPUs unused): {where}")
        else:
            _log("INFO", label, "Distributed inference over RPC: " + where)
    elif skipped_names:
        _log("WARN", label, "Starting without cluster workers: " + ", ".join(skipped_names))
    return list(runtime.rpc_endpoints)


def rpc_worker_only_enabled(runtime: Any) -> bool:
    """True when this server should not place layers on the host GPUs."""
    if bool(getattr(runtime, "rpc_worker_only", False)):
        return True
    cfg = getattr(runtime, "config", None) or {}
    return bool(isinstance(cfg, dict) and cfg.get("rpc_worker_only"))


def _extra_flag_names(runtime: Any) -> set[str]:
    extra = str(getattr(runtime, "extra_flags", "") or "")
    if not extra:
        cfg = getattr(runtime, "config", None) or {}
        if isinstance(cfg, dict):
            extra = str(cfg.get("extra_flags") or "")
    try:
        return {part.split("=", 1)[0] for part in shlex.split(extra or "")}
    except ValueError:
        return set()


def rpc_command_args(runtime: Any, binary: Path | None = None) -> list[str]:
    endpoints = list(getattr(runtime, "rpc_endpoints", None) or [])
    if not endpoints:
        return []
    if binary is not None:
        try:
            from backend.runner.moe import help_flags

            flags = help_flags(binary)
        except Exception:  # noqa: BLE001
            flags = None
        if flags is not None and "--rpc" not in flags:
            raise HTTPException(status_code=400, detail="This llama.cpp core was built without RPC support (--rpc). Update the core from Settings → Updates.")
    # Worker-only mode hides host GPUs via CUDA/HIP/GGML_VK_VISIBLE_DEVICES="" in
    # launch_env(), so llama-server sees only the worker's RPC devices (RPC0, RPC1, ...)
    # across all llama.cpp versions without relying on --device RPC[...] naming.
    return ["--rpc", ",".join(endpoints)]


# ---------------------------------------------------------------------------------------
# failure handling
# ---------------------------------------------------------------------------------------
async def restart_without_missing_workers(runtime: Any, message: str) -> None:
    """Restart a server with the same settings, skipping unreachable workers.

    Saved ``rpc_workers`` ticks are left alone so the worker can be used again
    when it comes back.
    """
    from backend.runner.manager import runner_for

    sid = runtime.id
    label = runtime.name or sid
    if not failover_allowed(sid):
        runtime.status = "error"
        runtime.error = message + f" Restart skipped (already {_FAILOVER_MAX_TRIES} failovers in 5 minutes)."
        runtime.status_text = runtime.error
        _log("ERROR", label, runtime.error)
        notify_cluster(f"{label} stopped after cluster failover", runtime.error, "error")
        return
    record_failover_try(sid)
    runtime.status = "loading"
    runtime.error = ""
    runtime.progress = 0
    runtime.status_text = "Restarting without unreachable workers…"
    _log("WARN", label, message + " Restarting without the unreachable worker(s).")
    try:
        await runner_for(runtime).start(runtime)
        names = list(getattr(runtime, "rpc_skipped_names", None) or [])
        if names:
            runtime.status_text = "degraded: running without " + ", ".join(names)
            notify_cluster(
                f"{label} is running without " + ", ".join(names),
                "The model stayed loaded on this machine. Ticked workers are kept and can rejoin when they are back.",
                "warning",
            )
        else:
            notify_cluster(f"{label} restarted after a cluster worker dropped out", message, "warning")
    except Exception as exc:  # noqa: BLE001
        detail = str(getattr(exc, "detail", None) or exc)
        runtime.status = "error"
        runtime.error = detail
        runtime.status_text = detail
        _log("ERROR", label, f"cluster failover restart failed: {detail}")
        notify_cluster(f"{label} failed to restart without the worker", detail, "error")


async def recover_server(runtime: Any, worker: dict[str, Any], reason: str) -> None:
    """A worker a running server depends on went away: stop llama-server (it would hang or
    abort on the dead RPC socket) and either auto-restart without that worker (policy skip)
    or leave it stopped and hand over to failover (policy fail)."""
    from backend.runner.manager import runner_for, schedule_failover

    sid = runtime.id
    if sid in _RECOVERING:
        return
    _RECOVERING.add(sid)
    label = runtime.name or sid
    policy = str((runtime.config or {}).get("rpc_policy") or "skip")
    try:
        message = f"Cluster worker {worker.get('name') or worker.get('id')} {reason}."
        _log("WARN", label, message + (" Restarting without it." if policy == "skip" else " Stopping (worker policy: fail)."))
        try:
            await runner_for(runtime).stop(runtime)
        except Exception as exc:  # noqa: BLE001
            _log("ERROR", label, f"could not stop llama-server cleanly: {exc}")
        runtime.status = "error"
        runtime.error = message
        runtime.status_text = message
        runtime.endpoint = ""
        if policy == "skip":
            await restart_without_missing_workers(runtime, message)
        else:
            notify_cluster(f"{label} stopped (worker policy: fail)", message, "error")
            schedule_failover(runtime, message)
    finally:
        _RECOVERING.discard(sid)


def cluster_handle_crash(runtime: Any, reason: str) -> bool:
    """If this server was split across workers, fail over without them. Returns True if handled."""
    if not selected_workers(runtime) or not cluster_allowed():
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False

    async def _run() -> None:
        # Prefer naming an unreachable ticked worker; fall back to a generic reason.
        missing = missing_ticked_workers(runtime)
        worker = missing[0] if missing else {"id": "", "name": "cluster worker"}
        if runtime.status in {"running", "loading", "error"}:
            await recover_server(runtime, worker, reason if missing else f"dropped out ({reason})")

    loop.create_task(_run())
    return True


async def rejoin_workers(runtime: Any) -> None:
    """Restart a running server so returned workers are included again. Ticks are unchanged."""
    from backend.runner.manager import runner_for

    sid = runtime.id
    if sid in _RECOVERING:
        return
    _RECOVERING.add(sid)
    label = runtime.name or sid
    try:
        if not failover_allowed(sid):
            _log("WARN", label, "Auto-rejoin skipped (too many restarts in 5 minutes).")
            return
        record_failover_try(sid)
        try:
            await runner_for(runtime).stop(runtime)
        except Exception as exc:  # noqa: BLE001
            _log("ERROR", label, f"could not stop llama-server for rejoin: {exc}")
        runtime.status = "loading"
        runtime.error = ""
        runtime.progress = 0
        runtime.status_text = "Rejoining cluster workers…"
        await runner_for(runtime).start(runtime)
        runtime.rpc_rejoin_available = []
        for key in list(_REJOIN_NOTIFIED):
            if key.startswith(f"{sid}:"):
                _REJOIN_NOTIFIED.discard(key)
        _log("INFO", label, "Rejoined cluster workers")
    except Exception as exc:  # noqa: BLE001
        detail = str(getattr(exc, "detail", None) or exc)
        runtime.status = "error"
        runtime.error = detail
        runtime.status_text = detail
        _log("ERROR", label, f"rejoin restart failed: {detail}")
        notify_cluster(f"{label} failed to rejoin workers", detail, "error")
    finally:
        _RECOVERING.discard(sid)


async def _maybe_rejoin(runtime: Any) -> None:
    waiting = pending_rejoin_workers(runtime)
    labels = [_worker_label(item) for item in waiting]
    runtime.rpc_rejoin_available = [{"id": item.get("id"), "name": _worker_label(item)} for item in waiting]
    if not waiting:
        for key in list(_REJOIN_NOTIFIED):
            if key.startswith(f"{runtime.id}:"):
                _REJOIN_NOTIFIED.discard(key)
        return
    for item in waiting:
        key = f"{runtime.id}:{item.get('id')}"
        if key not in _REJOIN_NOTIFIED:
            _REJOIN_NOTIFIED.add(key)
            name = _worker_label(item)
            notify_cluster(
                f"Worker back: {name}",
                f"Restart {runtime.name or runtime.id} to use it again.",
                "info",
            )
            _log("INFO", runtime.name or runtime.id, f"{name} is back; restart the server to use it.")
    auto = bool((runtime.config or {}).get("rpc_auto_rejoin"))
    if not auto or server_has_active_requests(runtime.id):
        return
    if runtime.id in _RECOVERING or runtime.status != "running":
        return
    if not failover_allowed(runtime.id):
        return
    label = runtime.name or runtime.id
    _log("INFO", label, "Auto-rejoining idle server with " + ", ".join(labels))
    notify_cluster(
        f"{label} is rejoining " + ", ".join(labels),
        "No active requests, so the server is restarting to use the worker again.",
        "info",
    )
    await rejoin_workers(runtime)


async def _watch_running_servers() -> None:
    """Catch RPC failures that are not (yet) a worker heartbeat change."""
    from backend.runner.manager import list_logs, running_servers

    now = time.time()
    try:
        servers = [rt for rt in running_servers() if selected_workers(rt)]
    except Exception:  # noqa: BLE001
        return
    logs = []
    try:
        logs = list_logs()
    except Exception:  # noqa: BLE001
        logs = []
    for runtime in servers:
        sid = runtime.id
        missing = missing_ticked_workers(runtime, now=now)
        # Log lines from llama-server about a dead RPC peer.
        last_seen = _SEEN_LOG_TS.get(sid, now - 30)
        hit = None
        for entry in logs:
            ts = float(entry.get("ts") or 0)
            if ts <= last_seen:
                continue
            if str(entry.get("instance") or "") not in {sid, runtime.name, runtime.name or sid}:
                # also accept llama-server source for this instance
                inst = str(entry.get("instance") or "")
                if inst not in {sid, runtime.name or ""}:
                    continue
            msg = str(entry.get("msg") or "")
            if _RPC_FAIL_RE.search(msg):
                hit = msg
        _SEEN_LOG_TS[sid] = now
        # /health: connection failures only, while a ticked worker is already unreachable.
        failing_health = False
        if missing and runtime.status == "running" and runtime.endpoint:
            ok = await _server_health_ok(runtime)
            if ok:
                _HEALTH_FAILS[sid] = 0
            else:
                _HEALTH_FAILS[sid] = _HEALTH_FAILS.get(sid, 0) + 1
                failing_health = _HEALTH_FAILS[sid] >= _HEALTH_FAIL_LIMIT
        else:
            _HEALTH_FAILS[sid] = 0
        if runtime.status == "running" and (hit or failing_health) and missing:
            reason = "showed an RPC failure in the log" if hit else "lost /health while a ticked worker is unreachable"
            await recover_server(runtime, missing[0], reason)
            continue
        if runtime.status == "running":
            await _maybe_rejoin(runtime)


async def _server_health_ok(runtime: Any) -> bool:
    endpoint = str(runtime.endpoint or "")
    if endpoint.endswith("/v1"):
        base = endpoint[:-3]
    elif runtime.port:
        base = f"http://127.0.0.1:{int(runtime.port)}"
    else:
        return True
    try:
        import httpx

        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{base}/health")
            return response.status_code in {200, 401, 503}
    except Exception:  # noqa: BLE001
        return False


async def check_workers_once() -> list[dict[str, Any]]:
    """One monitor pass: detect status transitions and recover affected servers."""
    if not cluster_allowed():
        return []
    now = time.time()
    changes: list[dict[str, Any]] = []
    for item in store.all_workers():
        wid = item["id"]
        state = store.status_of(item, now)
        previous = _LAST_STATUS.get(wid)
        _LAST_STATUS[wid] = state
        if previous == state:
            continue
        changes.append({"id": wid, "from": previous, "to": state})
        if previous is not None:
            level = "INFO" if state == "online" else "WARN"
            _log(level, item.get("name") or wid, f"worker is now {state} (was {previous})")
            _event("status", item, f"{previous} → {state}")
        if state in {"offline", "disabled", "degraded"} and not rpc_reports_ready(item.get("rpc")):
            reason = {"offline": "went offline (no heartbeat)", "disabled": "was disabled", "degraded": "reports rpc-server is down"}[state]
            for runtime in _servers_using(wid):
                if runtime.status == "running":
                    await recover_server(runtime, item, reason)
    try:
        await _watch_running_servers()
    except Exception as exc:  # noqa: BLE001
        _log("ERROR", "all", f"cluster server watchdog error: {exc}")
    for wid in list(_LAST_STATUS):
        if not store.get_worker(wid):
            _LAST_STATUS.pop(wid, None)
    return changes


async def _monitor_loop() -> None:
    interval = max(0.5, min(30.0, store.heartbeat_interval() / 2))
    while True:
        try:
            await check_workers_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _log("ERROR", "all", f"cluster monitor error: {exc}")
        await asyncio.sleep(interval)


def start_monitor() -> None:
    global _MONITOR_TASK
    if os.environ.get("ANVIL_CLUSTER_MONITOR", "1") == "0":
        return
    if _MONITOR_TASK is None or _MONITOR_TASK.done():
        _MONITOR_TASK = asyncio.get_running_loop().create_task(_monitor_loop())


async def stop_monitor() -> None:
    global _MONITOR_TASK
    task, _MONITOR_TASK = _MONITOR_TASK, None
    if task and not task.done():
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------------------
# /v1 routing to worker-hosted endpoints
# ---------------------------------------------------------------------------------------
def remote_runtimes() -> list[Any]:
    """OpenAI-compatible endpoints advertised by online workers, as router runtimes."""
    from backend.runner.base import ServerRuntime

    if not cluster_allowed():
        return []
    now = time.time()
    found = []
    for item in store.all_workers():
        if store.status_of(item, now) not in {"online", "degraded"}:
            continue
        for idx, entry in enumerate(item.get("endpoints") or []):
            model = str(entry.get("model") or "")
            url = str(entry.get("url") or "").rstrip("/")
            if not model or not url:
                continue
            found.append(ServerRuntime(
                id=f"cluster-{item['id']}-{idx}",
                name=f"{item.get('name') or item['id']} · {model}",
                model=model,
                model_name=model,
                status="running",
                endpoint=url if url.endswith("/v1") else f"{url}/v1",
                config={"_cluster_worker": item["id"], "_remote_key": entry.get("api_key") or ""},
            ))
    return found


def note_remote_failure(runtime: Any, error: str) -> None:
    wid = (getattr(runtime, "config", None) or {}).get("_cluster_worker")
    if not wid:
        return
    item = store.get_worker(wid)
    if not item:
        return
    store.update(wid, {"failures": int(item.get("failures") or 0) + 1, "last_error": str(error)[:300], "last_error_at": time.time()})
    _log("WARN", item.get("name") or wid, f"routed request failed: {error}")


# ---------------------------------------------------------------------------------------
# API: dashboard (login-guarded by AuthGuardMiddleware)
# ---------------------------------------------------------------------------------------
class WorkerPatch(BaseModel):
    name: str | None = Field(default=None, max_length=60)
    enabled: bool | None = None
    rpc_port: int | None = Field(default=None, ge=1, le=65535)
    host: str | None = Field(default=None, max_length=255)


@router.get("/api/cluster")
def cluster_state() -> dict[str, Any]:
    require_cluster()
    now = time.time()
    build = master_llama_build()
    workers = []
    for item in store.all_workers():
        sync_cache_clear(item["id"])  # v1.5.10i: apply timeouts even when the worker is silent
        workers.append(_worker_view(store.get_worker(item["id"]) or item, now, build))
    workers.sort(key=lambda w: (str(w.get("name") or "").lower(), w["id"]))
    counts: dict[str, int] = {}
    for item in workers:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    return {
        "pro": True,
        "feature": FEATURE,
        "join_token_masked": store.mask(store.join_token()),
        "join_token_expires_at": store.join_token_expires_at(),
        "join_token_ttl_hours": store.join_token_ttl_hours(),
        "tls_fingerprint": master_cert_fingerprint(),
        "master_version": __version__,
        "llama_build": build,
        "heartbeat_interval": store.heartbeat_interval(),
        "stale_after": store.stale_after(),
        "offline_after": store.offline_after(),
        "workers": workers,
        "counts": counts,
        "events": _EVENTS[:20],
        "rpc_handshake_errors": rpc_handshake_issues(),
    }


@router.get("/api/cluster/token")
def reveal_token() -> dict[str, str]:
    require_cluster()
    return {"token": store.join_token()}


@router.post("/api/cluster/token/rotate")
def rotate_token() -> dict[str, str]:
    require_cluster()
    token = store.rotate_join_token()
    _log("INFO", "all", "join token rotated (existing workers stay joined)")
    return {"token": token, "masked": store.mask(token), "expires_at": str(store.join_token_expires_at())}


class TokenTtlBody(BaseModel):
    hours: int = Field(..., ge=1, le=8760)


@router.post("/api/cluster/token/ttl")
def set_token_ttl(body: TokenTtlBody) -> dict[str, int]:
    require_cluster()
    hours = store.set_join_token_ttl_hours(body.hours)
    return {"hours": hours, "expires_at": store.join_token_expires_at()}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tls_verifies(master: str) -> bool:
    import socket
    import ssl
    from urllib.parse import urlparse

    parsed = urlparse(master)
    host = parsed.hostname or ""
    if not host:
        return False
    port = parsed.port or 443
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((host, port), timeout=3) as sock:
            with ctx.wrap_socket(sock, server_hostname=host):
                return True
    except (OSError, ssl.SSLError):
        return False


def master_cert_fingerprint(master: str = "") -> str:
    """SHA-256 fingerprint of the certificate a worker will actually see.

    Public certificates that verify normally are not pinned, so a later renewal
    does not break joined workers. Pin only when verification fails.
    """
    if master.startswith("https://") and _tls_verifies(master):
        return ""
    probed = _probe_tls_fingerprint(master) if master.startswith("https://") else ""
    if probed:
        return probed
    candidates = [
        Path("/etc/llm-dash/certs/llm-dash.crt"),
        Path("/etc/llm-dash/certs/cert.pem"),
    ]
    try:
        from backend.tls import paths as tls_paths

        candidates.append(tls_paths()["cert"])
    except Exception:  # noqa: BLE001
        pass
    for path in candidates:
        try:
            pem = path.read_bytes()
        except OSError:
            continue
        try:
            from cryptography import x509
            from cryptography.hazmat.primitives import hashes

            cert = x509.load_pem_x509_certificate(pem)
            digest = cert.fingerprint(hashes.SHA256()).hex().upper()
            return ":".join(digest[i:i + 2] for i in range(0, len(digest), 2))
        except Exception:  # noqa: BLE001
            continue
    return ""


def _probe_tls_fingerprint(master: str) -> str:
    import socket
    import ssl
    from urllib.parse import urlparse

    parsed = urlparse(master)
    host = parsed.hostname or ""
    if not host:
        return ""
    port = parsed.port or 443
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with socket.create_connection((host, port), timeout=3) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as wrapped:
                der = wrapped.getpeercert(binary_form=True) or b""
    except OSError:
        return ""
    if not der:
        return ""
    digest = hashlib.sha256(der).hexdigest().upper()
    return ":".join(digest[i:i + 2] for i in range(0, len(digest), 2))


@router.get("/api/cluster/join-command")
def join_command(master: str = Query(default="", max_length=300)) -> dict[str, str]:
    require_cluster()
    base = master.strip().rstrip("/")
    if not re.fullmatch(r"https?://[A-Za-z0-9_.:\-\[\]]+(/[A-Za-z0-9_.\-/]*)?", base or ""):
        raise HTTPException(status_code=400, detail="master must be this dashboard's address, e.g. https://192.168.1.143")
    if store.join_token_expired():
        raise HTTPException(status_code=409, detail="The join token has expired. Make a new token on the Cluster tab.")
    token = store.join_token()
    script_hash = _sha256_file(INSTALLER_FILE)
    agent_hash = _sha256_file(AGENT_FILE)
    fingerprint = master_cert_fingerprint(base) if base.startswith("https://") else ""
    fp_flag = f" --fingerprint {fingerprint}" if fingerprint else ""
    agent_flag = f" --agent-sha256 {agent_hash}"
    # Download to a file, check the script hash copied from this dashboard, then run.
    # curl -k is only used because the dashboard certificate is often self-signed; the hash
    # stops a man-in-the-middle from substituting a different installer.
    # Self-signed / pinned joins still download with curl -k; the script hash is the check.
    # A publicly trusted certificate with no fingerprint uses normal curl verification.
    insecure = "k" if fingerprint else ""
    command = (
        f"f=$(mktemp) && curl -fsSL{insecure} {base}/cluster/anvil-worker.sh -o \"$f\" && "
        f"echo '{script_hash}  '\"$f\" | sha256sum -c - && "
        f"sudo bash \"$f\" --master {base} --token {token}{fp_flag}{agent_flag}; rm -f \"$f\""
    )
    return {
        "command": command,
        "windows_command": _windows_powershell_command(base, token, fingerprint),
        "windows_cmd_command": _windows_cmd_command(base, token, fingerprint),
        "master": base,
        "fingerprint": fingerprint,
        "script_sha256": script_hash,
    }


def _windows_powershell_command(base: str, token: str, fingerprint: str = "") -> str:
    """Native PowerShell one-liner. Safe to paste into PowerShell 5.1 or pwsh 7 (not cmd)."""
    ps1_hash = _sha256_file(WINDOWS_INSTALLER_FILE)
    bat_hash = _sha256_file(WINDOWS_LAUNCHER_FILE)
    agent_hash = _sha256_file(AGENT_FILE)
    fp_arg = f" -Fingerprint '{fingerprint}'" if fingerprint else ""
    # PowerShell 5.1 has no SkipCertificateCheck; trust-all is only for the download,
    # then the hashes copied from this dashboard are checked before anything runs.
    return (
        "Set-ExecutionPolicy -Scope Process Bypass -Force; "
        "if (-not ('AnvilTrustAll' -as [type])) { "
        "try { Add-Type 'using System.Net;using System.Security.Cryptography.X509Certificates;"
        "public class AnvilTrustAll:ICertificatePolicy{"
        "public bool CheckValidationResult(ServicePoint s,X509Certificate c,WebRequest r,int p){return true;}}' } catch {} }; "
        "try { [Net.ServicePointManager]::CertificatePolicy = New-Object AnvilTrustAll } catch {}; "
        "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; "
        f"$m='{base}'; $d=Join-Path $env:USERPROFILE 'Anvil-Worker'; "
        "New-Item -ItemType Directory -Force -Path $d | Out-Null; Set-Location -LiteralPath $d; "
        "$p=Join-Path $d 'anvil-worker.ps1'; "
        "$sk=(Get-Command Invoke-WebRequest).Parameters.ContainsKey('SkipCertificateCheck'); "
        "foreach ($f in 'anvil-worker.bat','anvil-worker.ps1') { "
        "$iwr = @{ Uri = ($m+'/cluster/'+$f); OutFile = (Join-Path $d $f); UseBasicParsing = $true }; "
        "if ($sk) { $iwr.SkipCertificateCheck = $true }; Invoke-WebRequest @iwr }; "
        f"if ((Get-FileHash -Algorithm SHA256 (Join-Path $d 'anvil-worker.ps1')).Hash -ne '{ps1_hash.upper()}') {{ throw 'anvil-worker.ps1 hash mismatch' }}; "
        f"if ((Get-FileHash -Algorithm SHA256 (Join-Path $d 'anvil-worker.bat')).Hash -ne '{bat_hash.upper()}') {{ throw 'anvil-worker.bat hash mismatch' }}; "
        f"& $p -Master $m -Token '{token}' -AgentSha256 '{agent_hash.upper()}'{fp_arg}"
    )


def _windows_cmd_command(base: str, token: str, fingerprint: str = "") -> str:
    """Command Prompt (cmd.exe) one-liner. Do not paste this into PowerShell."""
    inner = _windows_powershell_command(base, token, fingerprint).replace('"', '\"')
    return 'powershell -NoProfile -ExecutionPolicy Bypass -Command "' + inner + '"'


@router.get("/api/cluster/workers/{worker_id}/history")
def worker_history(worker_id: str) -> dict[str, Any]:
    """v1.6.2e: last ~60 heartbeats of cpu/ram/gpu/vram % for the Telemetry card's worker view."""
    require_cluster()
    if not store.get_worker(worker_id):
        raise HTTPException(status_code=404, detail="Worker not found.")
    return worker_history_view(worker_id)


@router.patch("/api/cluster/workers/{worker_id}")
def patch_worker(worker_id: str, body: WorkerPatch) -> dict[str, Any]:
    require_cluster()
    patch: dict[str, Any] = {}
    if body.name is not None:
        patch["name"] = store.clean_name(body.name)
    if body.enabled is not None:
        patch["enabled"] = bool(body.enabled)
    if body.rpc_port is not None:
        patch["rpc_port"] = int(body.rpc_port)
    if body.host is not None:
        host = store.clean_host(body.host)
        if not host:
            raise HTTPException(status_code=400, detail="Invalid host.")
        patch["host"] = host
    item = store.update(worker_id, patch)
    if not item:
        raise HTTPException(status_code=404, detail="Worker not found.")
    return {"ok": True, "worker": _worker_view(item, time.time(), master_llama_build())}


@router.delete("/api/cluster/workers/{worker_id}")
async def delete_worker(worker_id: str, force: int = 0) -> dict[str, Any]:
    require_cluster()
    item = store.get_worker(worker_id)
    if not item:
        raise HTTPException(status_code=404, detail="Worker not found.")
    using = [rt for rt in _servers_using(worker_id) if rt.status in {"running", "loading"}]
    if using and not force:
        names = ", ".join(rt.name or rt.id for rt in using)
        raise HTTPException(status_code=409, detail=f"{item.get('name')} is in use by {names}. Stop it first, or remove anyway.")
    store.remove(worker_id)
    clear_worker_history(worker_id)
    _event("removed", item, "removed from the dashboard")
    _log("INFO", item.get("name") or worker_id, "worker removed from the cluster")
    for runtime in using:
        await recover_server(runtime, item, "was removed from the cluster")
    return {"ok": True}


@router.post("/api/cluster/workers/{worker_id}/probe")
async def probe_worker(worker_id: str) -> dict[str, Any]:
    require_cluster()
    item = store.get_worker(worker_id)
    if not item:
        raise HTTPException(status_code=404, detail="Worker not found.")
    result = await probe_rpc(item)
    store.update(worker_id, {"probe": result})
    return {"ok": bool(result.get("ok")), "probe": result}


# ---------------------------------------------------------------------------------------
# API: worker agent (public paths, authenticated by join token / worker secret)
# ---------------------------------------------------------------------------------------
class JoinBody(BaseModel):
    token: str = Field(..., min_length=8, max_length=200)
    name: str = Field(default="", max_length=60)
    host: str = Field(default="", max_length=255)
    rpc_port: int = Field(default=store.DEFAULT_RPC_PORT, ge=1, le=65535)
    agent_port: int = Field(default=store.DEFAULT_AGENT_PORT, ge=1, le=65535)
    machine_id: str = Field(default="", max_length=80)
    info: dict[str, Any] = Field(default_factory=dict)


def _worker_auth(worker_id: str | None, authorization: str | None) -> dict[str, Any]:
    secret = (authorization or "").removeprefix("Bearer ").strip()
    item = store.authenticate(worker_id or "", secret)
    if item is None:
        if worker_id and not store.get_worker(worker_id):
            raise HTTPException(status_code=404, detail={"removed": True, "message": "This worker is not part of the cluster any more."})
        raise HTTPException(status_code=401, detail="Invalid worker credentials.")
    return item


@router.post("/api/cluster/join")
def join(body: JoinBody, request: Request) -> dict[str, Any]:
    if not cluster_allowed():
        raise HTTPException(status_code=403, detail="This Anvil-LLM master is on the Free tier; Cluster Control needs a Pro licence on the master.")
    if store.join_token_expired():
        _log("WARN", "all", f"join refused from {_client_host(request) or 'unknown'}: join token expired")
        raise HTTPException(status_code=403, detail="Join token expired. Make a new token on the master's Cluster tab.")
    if not store.check_join_token(body.token):
        _log("WARN", "all", f"join refused from {_client_host(request) or 'unknown'}: wrong token")
        raise HTTPException(status_code=403, detail="Wrong join token. Copy it again from the master's Cluster tab.")
    host = store.clean_host(body.host) or _client_host(request)
    if not host:
        raise HTTPException(status_code=400, detail="Could not work out this worker's address; pass --host.")
    info = {k: v for k, v in (body.info or {}).items() if isinstance(k, str)}
    record, secret = store.register(
        name=body.name or host, host=host, rpc_port=body.rpc_port, agent_port=body.agent_port,
        info=info, machine_id=re.sub(r"[^A-Za-z0-9_\-]", "", body.machine_id)[:80],
    )
    _LAST_STATUS.pop(record["id"], None)
    _event("joined", record, f"joined from {host}")
    _log("INFO", record["name"], f"worker joined from {host} (rpc {store.rpc_endpoint(record)})")
    return {
        "ok": True,
        "worker_id": record["id"],
        "secret": secret,
        "name": record["name"],
        "host": host,
        "heartbeat_interval": store.heartbeat_interval(),
        "master_version": __version__,
        "llama_build": master_llama_build(),
    }


@router.post("/api/cluster/heartbeat")
async def worker_heartbeat(
    request: Request,
    x_anvil_worker: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    item = _worker_auth(x_anvil_worker, authorization)
    if not cluster_allowed():
        raise HTTPException(status_code=403, detail="The master's Pro licence is not active; this worker is paused until it is.")
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    rpc = payload.get("rpc")
    if isinstance(rpc, dict):
        payload = {**payload, "rpc": annotate_rpc_in_use(item["id"], rpc)}
    if not payload.get("agent_version"):
        match = re.search(r"anvil-worker/([0-9][0-9A-Za-z.\-]*)", request.headers.get("user-agent") or "")
        if match:
            payload = {**payload, "agent_version": match.group(1)}
    stored = store.heartbeat(item["id"], payload, host=_client_host(request)) or item
    record_worker_history(item["id"], payload.get("telemetry"))
    reply: dict[str, Any] = {
        "ok": True,
        "enabled": bool(item.get("enabled", True)),
        "heartbeat_interval": store.heartbeat_interval(),
        "llama_build": master_llama_build(),
    }
    commands = sync_cache_clear(item["id"], delivering=True)
    commands.extend(model_copy_commands(item["id"]))
    if commands:
        reply["commands"] = commands
    return reply


# --- v1.6.1: copy a model from the master to a worker ---------------------------------------

def _copy_files(path: Path) -> list[Path]:
    from backend.models.shards import local_parts_to_copy

    return [p for p in local_parts_to_copy(path) if p.is_file()]


def _known_model(path_text: str) -> Path:
    from backend.models.scanner import scan_all_models

    wanted = str(path_text or "").strip()
    for model in scan_all_models():
        if str(model.get("path") or "") == wanted and str(model.get("filename") or "").lower().endswith(".gguf"):
            return Path(wanted)
    raise HTTPException(status_code=404, detail="That model is not in this master's Library.")


def model_copy_view(item: dict[str, Any]) -> dict[str, Any]:
    command = item.get("model_copy") if isinstance(item.get("model_copy"), dict) else {}
    if not command:
        return {}
    report = item.get("model_copy_report") if isinstance(item.get("model_copy_report"), dict) else {}
    view = {
        "id": command.get("id"),
        "name": command.get("name"),
        "total": int(command.get("total") or 0),
        "state": command.get("state") or "pending",
        "bytes": 0,
        "path": "",
        "error": "",
    }
    if report.get("id") == command.get("id"):
        view["state"] = report.get("state") or view["state"]
        view["bytes"] = int(report.get("bytes") or 0)
        view["path"] = report.get("path") or ""
        view["error"] = report.get("error") or ""
        if report.get("total"):
            view["total"] = int(report["total"])
    if command.get("state") == "cancelling" and view["state"] == "copying":
        view["state"] = "cancelling"
    view["percent"] = int(view["bytes"] * 100 / view["total"]) if view["total"] else 0
    return view


def model_copy_commands(worker_id: str) -> list[dict[str, Any]]:
    item = store.get_worker(worker_id) or {}
    command = item.get("model_copy") if isinstance(item.get("model_copy"), dict) else None
    if not command:
        return []
    view = model_copy_view(item)
    if view["state"] in {"done", "failed", "cancelled"}:
        if command.get("state") != view["state"]:
            store.update(worker_id, {"model_copy": {**command, "state": view["state"]}})
            if view["state"] == "done":
                _event("model_copied", item, f"copied {command.get('name')} to {view['path'] or 'the worker'}")
        return []
    if command.get("state") == "cancelling":
        return [{"type": "cancel_copy", "id": command.get("id")}]
    return [{
        "type": "copy_model",
        "id": command.get("id"),
        "files": [{"name": Path(f).name, "size": int(size)} for f, size in zip(command.get("files") or [], command.get("sizes") or [])],
    }]


class ModelCopyBody(BaseModel):
    model: str = Field(min_length=1, max_length=4096)


@router.post("/api/cluster/workers/{worker_id}/copy-model")
def start_model_copy(worker_id: str, body: ModelCopyBody) -> dict[str, Any]:
    require_cluster()
    item = store.get_worker(worker_id)
    if not item:
        raise HTTPException(status_code=404, detail="Worker not found.")
    if _agent_version_tuple(worker_agent_version(item)) < (1, 3, 0):
        raise HTTPException(status_code=409, detail="Update the worker to copy models to it (re-run worker setup, option 1).")
    current = model_copy_view(item)
    if current and current["state"] in {"pending", "copying", "cancelling"}:
        raise HTTPException(status_code=409, detail="A model copy to this worker is already running.")
    path = _known_model(body.model)
    files = _copy_files(path)
    sizes = [f.stat().st_size for f in files]
    command = {
        "id": f"mc{int(time.time() * 1000):x}",
        "name": path.name,
        "files": [str(f) for f in files],
        "sizes": sizes,
        "total": sum(sizes),
        "state": "pending",
        "created": time.time(),
    }
    item = store.update(worker_id, {"model_copy": command}) or item
    _log("INFO", item.get("name") or worker_id, f"model copy requested: {path.name} ({format_gb(command['total'])})")
    return {"ok": True, "model_copy": model_copy_view(item)}


@router.delete("/api/cluster/workers/{worker_id}/copy-model")
def cancel_model_copy(worker_id: str) -> dict[str, Any]:
    require_cluster()
    item = store.get_worker(worker_id)
    command = (item or {}).get("model_copy")
    if not item or not isinstance(command, dict):
        raise HTTPException(status_code=404, detail="No model copy for this worker.")
    view = model_copy_view(item)
    if view["state"] in {"done", "failed", "cancelled"}:
        item = store.update(worker_id, {"model_copy": None, "model_copy_report": None}) or item
        return {"ok": True, "model_copy": {}}
    new_state = "cancelled" if view["state"] == "pending" else "cancelling"
    item = store.update(worker_id, {"model_copy": {**command, "state": new_state}}) or item
    return {"ok": True, "model_copy": model_copy_view(item)}


@router.get("/api/cluster/model-copy/{copy_id}/{index}")
def serve_model_copy(
    copy_id: str,
    index: int,
    x_anvil_worker: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
):
    """Stream one file of a requested copy to the worker that asked for it (Range supported)."""
    item = _worker_auth(x_anvil_worker, authorization)
    command = item.get("model_copy") if isinstance(item.get("model_copy"), dict) else {}
    if not command or command.get("id") != copy_id or command.get("state") in {"cancelled", "cancelling"}:
        raise HTTPException(status_code=404, detail="No such model copy.")
    files = command.get("files") or []
    if not 0 <= index < len(files):
        raise HTTPException(status_code=404, detail="No such file.")
    path = Path(files[index])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The model file is gone from the master.")
    from fastapi.responses import FileResponse

    return FileResponse(str(path), media_type="application/octet-stream", filename=path.name)


def sync_cache_clear(worker_id: str, *, delivering: bool = False) -> list[dict[str, Any]]:
    """Update the stored cache-clear command from the worker's report; return commands to send."""
    now = time.time()
    with store._LOCK:  # noqa: SLF001 - one atomic read/modify/write of the worker record
        item = store.get_worker(worker_id)
        if not item:
            return []
        command = item.get("cache_clear") if isinstance(item.get("cache_clear"), dict) else None
        if not command or command.get("state") not in {"pending", "clearing"}:
            return []
        command = dict(command)
        report = item.get("cache_clear_report") if isinstance(item.get("cache_clear_report"), dict) else {}
        changed = False
        if report and report.get("id") == command.get("id") and report.get("state") in {"clearing", "done", "failed"}:
            if command.get("state") != report["state"]:
                command["state"] = report["state"]
                changed = True
            if report["state"] in {"done", "failed"}:
                command["finished_at"] = now
                command["freed_bytes"] = int(report.get("freed_bytes") or 0)
                command["error"] = str(report.get("error") or "")
        if command["state"] in {"pending", "clearing"}:
            if delivering and not command.get("delivered_at"):
                command["delivered_at"] = now
                changed = True
            started = float(command.get("delivered_at") or command.get("requested_at") or now)
            if command["state"] == "clearing" and now - started > CACHE_CLEAR_RUN_TIMEOUT:
                command.update(state="failed", finished_at=now, error="The worker did not report back.")
                changed = True
        if changed:
            store.update(worker_id, {"cache_clear": command})
        if command["state"] in {"done", "failed"} and not command.get("logged"):
            freed = format_gb(int(command.get("freed_bytes") or 0))
            message = f"RPC cache cleared (freed {freed})" if command["state"] == "done" else f"RPC cache clear failed: {command.get('error') or 'unknown error'}"
            command["logged"] = True
            store.update(worker_id, {"cache_clear": command})
            _event("cache-clear", item, message)
            _log("INFO" if command["state"] == "done" else "WARN", item.get("name") or worker_id, message)
        if command["state"] in {"pending", "clearing"} and worker_supports_cache_clear(item):
            return [{"id": command.get("id"), "type": "clear_cache"}]
    return []


def format_gb(value: int) -> str:
    number = float(value or 0)
    if number < 1024 ** 2:
        return f"{number / 1024:.0f} KB" if number else "0 B"
    if number < 1024 ** 3:
        return f"{number / 1024 ** 2:.0f} MB"
    return f"{number / 1024 ** 3:.2f} GB"


@router.post("/api/cluster/workers/{worker_id}/cache-clear")
def request_cache_clear(worker_id: str) -> dict[str, Any]:
    """v1.5.10i: queue "clear the RPC tensor cache" for a worker (sent in its next heartbeat reply)."""
    require_cluster()
    item = store.get_worker(worker_id)
    if not item:
        raise HTTPException(status_code=404, detail="Worker not found.")
    now = time.time()
    current = cache_clear_view(item, now)
    if current["state"] in {"pending", "clearing"}:
        return {"ok": True, "already": True, "cache_clear": current}
    if not worker_supports_cache_clear(item):
        raise HTTPException(status_code=409, detail=CACHE_CLEAR_UNSUPPORTED)
    import uuid

    command = {"id": "cc-" + uuid.uuid4().hex[:12], "state": "pending", "requested_at": now, "delivered_at": 0.0}
    item = store.update(worker_id, {"cache_clear": command}) or item
    _event("cache-clear", item, "cache clear requested")
    _log("INFO", item.get("name") or worker_id, "RPC cache clear requested from the Cluster page")
    return {"ok": True, "cache_clear": cache_clear_view(item, now)}


@router.post("/api/cluster/leave")
async def worker_leave(
    x_anvil_worker: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    item = _worker_auth(x_anvil_worker, authorization)
    using = [rt for rt in _servers_using(item["id"]) if rt.status in {"running", "loading"}]
    store.remove(item["id"])
    clear_worker_history(item["id"])
    _event("left", item, "left the cluster")
    _log("INFO", item.get("name") or item["id"], "worker left the cluster")
    for runtime in using:
        await recover_server(runtime, item, "left the cluster")
    return {"ok": True}


@router.get("/cluster/anvil_worker.py", include_in_schema=False)
def agent_source() -> PlainTextResponse:
    return PlainTextResponse(AGENT_FILE.read_text(), media_type="text/x-python")


@router.get("/cluster/anvil-worker.sh", include_in_schema=False)
def agent_installer() -> PlainTextResponse:
    return PlainTextResponse(INSTALLER_FILE.read_text(), media_type="text/x-shellscript")


@router.get("/cluster/anvil-worker.ps1", include_in_schema=False)
def agent_installer_windows() -> PlainTextResponse:
    return PlainTextResponse(WINDOWS_INSTALLER_FILE.read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8")


@router.get("/cluster/anvil-worker.bat", include_in_schema=False)
def agent_launcher_windows() -> PlainTextResponse:
    return PlainTextResponse(
        WINDOWS_LAUNCHER_FILE.read_text(encoding="utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=anvil-worker.bat"},
    )
