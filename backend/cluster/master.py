"""Cluster Control, master side: worker API, health monitor, RPC launch + /v1 routing.

Pro feature (v1.5.9): gated by ``backend.licensing.gate`` feature ``cluster_control``. On Free:
the dashboard cluster API answers 403, workers cannot join or heartbeat, a server never gets
``--rpc`` (policy "skip" starts locally, "fail" refuses), routing ignores worker endpoints and the
monitor does nothing. Workers can still leave, and the agent files stay downloadable. Workers
themselves are free and need no key (1 Pro key = 1 master, unlimited workers).
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import time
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


def probe_timeout() -> float:
    try:
        return max(0.2, min(30.0, float(os.environ.get("ANVIL_CLUSTER_PROBE_TIMEOUT", "3"))))
    except ValueError:
        return 3.0


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def _client_host(request: Request) -> str:
    host = request.client.host if request.client else ""
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host in {"", "localhost", "testclient"}
    if loopback:
        forwarded = request.headers.get("x-real-ip") or (request.headers.get("x-forwarded-for") or "").split(",")[0]
        forwarded = store.clean_host(forwarded.strip())
        if forwarded:
            return forwarded
    return store.clean_host(host)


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
            body = path.read_text(encoding="utf-8", errors="replace")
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


def _servers_using(worker_id: str) -> list[Any]:
    from backend.runner.manager import running_servers

    return [rt for rt in running_servers() if worker_id in (getattr(rt, "rpc_workers", None) or [])]


def _worker_view(item: dict[str, Any], now: float, master_build: str) -> dict[str, Any]:
    view = store.public(item, now)
    view["servers"] = [{"id": rt.id, "name": rt.name or rt.id, "status": rt.status} for rt in _servers_using(item["id"])]
    worker_build = str((item.get("rpc") or {}).get("build") or "")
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
    except asyncio.TimeoutError:
        result["error"] = f"timed out after {timeout or probe_timeout():g}s"
    except OSError as exc:
        result["error"] = exc.strerror or str(exc)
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
        rpc = item.get("rpc") or {}
        if rpc and not rpc.get("running"):
            return wid, "reports rpc-server is not running" + (f" ({rpc.get('error')})" if rpc.get("error") else "")
        probe = await probe_rpc(item)
        store.update(wid, {"probe": probe})
        if not probe.get("ok"):
            return wid, f"rpc-server at {store.rpc_endpoint(item)} did not answer ({probe.get('error')})"
        return wid, None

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
    if usable:
        _log("INFO", label, "Distributed inference over RPC: " + ", ".join(runtime.rpc_endpoints))
    return list(runtime.rpc_endpoints)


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
    return ["--rpc", ",".join(endpoints)]


# ---------------------------------------------------------------------------------------
# failure handling
# ---------------------------------------------------------------------------------------
async def recover_server(runtime: Any, worker: dict[str, Any], reason: str) -> None:
    """A worker a running server depends on went away: stop llama-server (it would hang or
    abort on the dead RPC socket) and either auto-restart without that worker (policy skip)
    or leave it stopped and hand over to failover (policy fail)."""
    from backend.runner.manager import handle_unexpected_exit, runner_for, schedule_failover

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
            handle_unexpected_exit(runtime, None)
        else:
            schedule_failover(runtime, message)
    finally:
        _RECOVERING.discard(sid)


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
        if state in {"offline", "disabled", "degraded"}:
            reason = {"offline": "went offline (no heartbeat)", "disabled": "was disabled", "degraded": "reports rpc-server is down"}[state]
            for runtime in _servers_using(wid):
                if runtime.status == "running":
                    await recover_server(runtime, item, reason)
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
    workers = [_worker_view(item, now, build) for item in store.all_workers()]
    workers.sort(key=lambda w: (str(w.get("name") or "").lower(), w["id"]))
    counts: dict[str, int] = {}
    for item in workers:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    return {
        "pro": True,
        "feature": FEATURE,
        "join_token_masked": store.mask(store.join_token()),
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
    return {"token": token, "masked": store.mask(token)}


@router.get("/api/cluster/join-command")
def join_command(master: str = Query(default="", max_length=300)) -> dict[str, str]:
    require_cluster()
    base = master.strip().rstrip("/")
    if not re.fullmatch(r"https?://[A-Za-z0-9_.:\-\[\]]+(/[A-Za-z0-9_.\-/]*)?", base or ""):
        raise HTTPException(status_code=400, detail="master must be this dashboard's address, e.g. https://192.168.1.143")
    token = store.join_token()
    insecure = " -k" if base.startswith("https://") else ""
    flag = " --insecure" if base.startswith("https://") else ""
    command = (
        f"curl -fsSL{insecure} {base}/cluster/anvil-worker.sh | sudo bash -s -- "
        f"--master {base} --token {token}{flag}"
    )
    return {
        "command": command,
        "windows_command": _windows_powershell_command(base, token),
        "windows_cmd_command": _windows_cmd_command(base, token),
        "master": base,
    }


def _windows_powershell_command(base: str, token: str) -> str:
    """Native PowerShell one-liner. Safe to paste into PowerShell 5.1 or pwsh 7 (not cmd)."""
    insecure = " -Insecure" if base.startswith("https://") else ""
    # ICertificatePolicy works in Windows PowerShell 5.1; pwsh 7 uses -SkipCertificateCheck.
    # This is a native script (not powershell -Command "..."), so $m / $p / $env:TEMP
    # are only expanded when the pasted command actually runs.
    return (
        "Set-ExecutionPolicy -Scope Process Bypass -Force; "
        "if (-not ('AnvilTrustAll' -as [type])) { "
        "try { Add-Type 'using System.Net;using System.Security.Cryptography.X509Certificates;"
        "public class AnvilTrustAll:ICertificatePolicy{"
        "public bool CheckValidationResult(ServicePoint s,X509Certificate c,WebRequest r,int p){return true;}}' } catch {} }; "
        "try { [Net.ServicePointManager]::CertificatePolicy = New-Object AnvilTrustAll } catch {}; "
        "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; "
        f"$m='{base}'; $p=Join-Path $env:TEMP 'anvil-worker.ps1'; "
        "$iwr = @{ Uri = ($m+'/cluster/anvil-worker.ps1'); OutFile = $p; UseBasicParsing = $true }; "
        "if ((Get-Command Invoke-WebRequest).Parameters.ContainsKey('SkipCertificateCheck')) { $iwr.SkipCertificateCheck = $true }; "
        "Invoke-WebRequest @iwr; "
        f"& $p -Master $m -Token '{token}'{insecure}"
    )


def _windows_cmd_command(base: str, token: str) -> str:
    """Command Prompt (cmd.exe) one-liner. Do not paste this into PowerShell."""
    inner = _windows_powershell_command(base, token).replace('"', '\"')
    return 'powershell -NoProfile -ExecutionPolicy Bypass -Command "' + inner + '"'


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
    store.heartbeat(item["id"], payload, host=_client_host(request))
    return {
        "ok": True,
        "enabled": bool(item.get("enabled", True)),
        "heartbeat_interval": store.heartbeat_interval(),
        "llama_build": master_llama_build(),
    }


@router.post("/api/cluster/leave")
async def worker_leave(
    x_anvil_worker: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    item = _worker_auth(x_anvil_worker, authorization)
    using = [rt for rt in _servers_using(item["id"]) if rt.status in {"running", "loading"}]
    store.remove(item["id"])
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
