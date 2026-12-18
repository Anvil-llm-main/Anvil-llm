"""v1.6.2m: auto-tune GPU layers and MoE CPU offload for one model on one machine.

The estimate uses GGUF metadata plus free VRAM and RAM. When llama-server lists
``--fit`` / ``--fit-target``, that is preferred. A short sweep around the estimate
launches llama-server for each candidate (v1.8.0), treats an out-of-memory start as
a miss, and stores the best verified config keyed by model path and hardware.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import socket
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.config import connect

router = APIRouter(prefix="/api/autotune", tags=["autotune"])

_JOBS: dict[str, dict[str, Any]] = {}


def hardware_key(extra: str = "") -> str:
    """Stable id for this host (or a named worker) so presets do not cross machines."""
    from backend.system import detect_backend, list_gpus

    info = list_gpus()
    gpus = info.get("gpus") or []
    blob = {
        "backend": (detect_backend() or {}).get("detected_backend"),
        "gpus": [(g.get("name"), g.get("memory_mb")) for g in gpus],
        "extra": extra,
    }
    try:
        import psutil

        blob["ram"] = int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001
        blob["ram"] = 0
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]


def _ensure(conn) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS autotune_presets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_key TEXT NOT NULL,
            hardware_key TEXT NOT NULL,
            values_json TEXT NOT NULL,
            verified INTEGER NOT NULL DEFAULT 0,
            tok_s REAL NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL,
            UNIQUE(model_key, hardware_key)
        )"""
    )


def model_key(path: str) -> str:
    return hashlib.sha256(str(path).encode()).hexdigest()[:24]


def estimate_layers(*, size_bytes: int, block_count: int, vram_free: int, ram_free: int, expert_count: int = 0) -> dict[str, Any]:
    """Rough fit: weights plus a small KV allowance, experts in RAM when they will not fit."""
    blocks = max(1, int(block_count or 1))
    size = max(1, int(size_bytes or 1))
    per_layer = size / blocks
    # Leave ~1.5 GB for the runtime and a modest context.
    budget = max(0, int(vram_free) - 1536 * 1024 * 1024)
    if budget <= 0 or vram_free < 512 * 1024 * 1024:
        layers = 0
    else:
        layers = min(blocks, int(budget / per_layer))
    n_cpu_moe = 0
    if expert_count > 1 and layers < blocks:
        # Keep the expert-heavy tail in RAM; the exact count is refined by the sweep.
        n_cpu_moe = max(0, blocks - layers)
        if ram_free < size * 0.5:
            n_cpu_moe = min(n_cpu_moe, max(1, blocks // 4))
    return {
        "layers": int(layers),
        "n_cpu_moe": int(n_cpu_moe),
        "parallel": 1,
        "cache_type_k_q8": layers > 0 and vram_free < size,
        "cache_type_v_q8": False,
        "threads": 0,
        "ubatch_size": 512,
        "source": "estimate",
    }


def llama_fit_available(help_flags: set[str] | None) -> bool:
    return bool(help_flags and ("--fit" in help_flags or "--fit-target" in help_flags))


def fit_args(help_flags: set[str] | None) -> list[str]:
    if not llama_fit_available(help_flags):
        return []
    if "--fit" in (help_flags or set()):
        return ["--fit", "on"]
    return ["--fit-target", "1024"]


def save_preset(path: str, values: dict[str, Any], *, verified: bool, tok_s: float = 0, hardware: str | None = None) -> dict[str, Any]:
    hw = hardware or hardware_key()
    key = model_key(path)
    now = time.time()
    with connect() as conn:
        _ensure(conn)
        conn.execute(
            """INSERT INTO autotune_presets (model_key, hardware_key, values_json, verified, tok_s, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(model_key, hardware_key) DO UPDATE SET
                 values_json = excluded.values_json, verified = excluded.verified,
                 tok_s = excluded.tok_s, updated_at = excluded.updated_at""",
            (key, hw, json.dumps(values), 1 if verified else 0, float(tok_s), now),
        )
    return {"model_key": key, "hardware_key": hw, "values": values, "verified": verified, "tok_s": tok_s}


def lookup(path: str, hardware: str | None = None) -> dict[str, Any] | None:
    hw = hardware or hardware_key()
    with connect() as conn:
        _ensure(conn)
        row = conn.execute(
            "SELECT values_json, verified, tok_s, hardware_key FROM autotune_presets WHERE model_key = ? AND hardware_key = ?",
            (model_key(path), hw),
        ).fetchone()
    if row is None:
        return None
    return {"values": json.loads(row["values_json"]), "verified": bool(row["verified"]), "tok_s": row["tok_s"], "hardware_key": row["hardware_key"]}


def apply_to_runtime(runtime: Any) -> None:
    """Copy a verified preset onto the runtime when follow_autotune is not explicitly off."""
    cfg = getattr(runtime, "config", None) or {}
    if cfg.get("follow_autotune") is False:
        return
    path = str(getattr(runtime, "model", "") or "")
    if not path:
        return
    saved = lookup(path)
    if not saved or not saved.get("verified"):
        return
    values = saved["values"]
    if "layers" in values:
        runtime.layers = int(values["layers"])
        cfg["layers"] = runtime.layers
    for key in ("n_cpu_moe", "parallel", "ubatch_size", "threads", "cache_type_k_q8", "cache_type_v_q8"):
        if key in values:
            cfg[key] = values[key]
    runtime.config = cfg


def _oom(text: str) -> bool:
    low = (text or "").lower()
    return "out of memory" in low or "cuda error" in low or "failed to allocate" in low or "oom" in low


def candidates(estimate: dict[str, Any], block_count: int) -> list[dict[str, Any]]:
    """A small ring around the estimate: fewer GPU layers first so an OOM stops the climb."""
    layers = int(estimate.get("layers") or 0)
    blocks = max(layers, int(block_count or layers))
    moe = int(estimate.get("n_cpu_moe") or 0)
    offsets = (0, -4, -8, 4, 8)
    out = []
    seen = set()
    for delta in offsets:
        item = {
            **estimate,
            "layers": max(0, min(blocks, layers + delta)),
            "n_cpu_moe": max(0, moe + max(0, -delta)),
        }
        key = (item["layers"], item["n_cpu_moe"])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


class TuneBody(BaseModel):
    model: str = Field(..., min_length=1, max_length=4096)
    server_id: str = Field(default="", max_length=80)


def _free_bytes() -> tuple[int, int]:
    ram = 0
    vram = 0
    try:
        import psutil

        ram = int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        ram = 0
    try:
        from backend.system import list_gpus

        for gpu in list_gpus().get("gpus") or []:
            vram += int(gpu.get("memory_mb") or 0) * 1024 * 1024
    except Exception:  # noqa: BLE001
        vram = 0
    return vram, ram


@router.post("/estimate")
def post_estimate(body: TuneBody) -> dict[str, Any]:
    path = Path(body.model)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Model file was not found.")
    from backend.models.gguf_info import describe_info

    info = describe_info(path)
    meta = info.get("context_meta") or {}
    vram, ram = _free_bytes()
    est = estimate_layers(
        size_bytes=path.stat().st_size,
        block_count=int(meta.get("block_count") or 0),
        vram_free=vram,
        ram_free=ram,
        expert_count=int(info.get("expert_count") or 0),
    )
    from backend.runner.llama import find_binary
    from backend.runner.moe import help_flags

    flags = help_flags(find_binary())
    est["llama_fit"] = llama_fit_available(flags)
    if est["llama_fit"]:
        est["fit_args"] = fit_args(flags)
    saved = lookup(str(path))
    return {"estimate": est, "saved": saved, "hardware_key": hardware_key()}


@router.get("/preset")
def get_preset(model: str) -> dict[str, Any]:
    saved = lookup(model)
    return {"preset": saved}


@router.post("/start")
async def start_tune(body: TuneBody) -> dict[str, Any]:
    """Plan a short sweep and launch llama-server for each candidate in the background."""
    path = Path(body.model)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Model file was not found.")
    for job in _JOBS.values():
        if job.get("status") == "running" and job.get("model") == str(path):
            return {"job": public_job(job), "already_running": True}
    from backend.models.gguf_info import describe_info

    info = describe_info(path)
    blocks = int((info.get("context_meta") or {}).get("block_count") or 0)
    vram, ram = _free_bytes()
    est = estimate_layers(size_bytes=path.stat().st_size, block_count=blocks, vram_free=vram, ram_free=ram, expert_count=int(info.get("expert_count") or 0))
    job_id = uuid.uuid4().hex[:12]
    plan = candidates(est, blocks)
    _JOBS[job_id] = {
        "id": job_id, "model": str(path), "status": "running", "index": 0, "plan": plan,
        "best": None, "tok_s": 0, "log": [f"Estimate: {est['layers']} GPU layers, n-cpu-moe {est['n_cpu_moe']}"],
        "server_id": body.server_id,
    }
    asyncio.create_task(_live_sweep(job_id))
    return {"job": public_job(_JOBS[job_id])}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tok_s(data: dict[str, Any], latency: float) -> float:
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    for key in ("predicted_per_second", "predicted_per_token_second"):
        try:
            value = float(timings.get(key) or 0)
        except (TypeError, ValueError):
            value = 0
        if value > 0:
            return value
    try:
        completion = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    except (TypeError, ValueError):
        completion = 0
    if completion > 0 and latency > 0:
        return completion / latency
    return 0.0


async def _stop_proc(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except (asyncio.TimeoutError, ProcessLookupError):
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()


async def _launch_candidate(binary: str, model: str, candidate: dict[str, Any]) -> tuple[bool, float, str]:
    """Start llama-server, run one short reply, and return (ok, tok/s, error)."""
    import tempfile

    import httpx

    port = _free_port()
    cmd = [
        binary, "--model", model, "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", "512", "--n-gpu-layers", str(int(candidate.get("layers") or 0)),
        "--threads", "4", "--alias", "autotune",
    ]
    moe = int(candidate.get("n_cpu_moe") or 0)
    if moe > 0:
        cmd += ["--n-cpu-moe", str(moe)]
    log_path = Path(tempfile.gettempdir()) / f"anvil-autotune-{port}.log"
    log_handle = log_path.open("wb")
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=log_handle, stderr=asyncio.subprocess.STDOUT, start_new_session=True,
    )
    error = ""
    tok_s = 0.0
    ok = False
    try:
        healthy = False
        async with httpx.AsyncClient(timeout=4.0) as client:
            for _ in range(40):
                if proc.returncode is not None:
                    break
                try:
                    health = await client.get(f"http://127.0.0.1:{port}/health")
                    if health.status_code == 200:
                        healthy = True
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1.5)
            if not healthy:
                error = "did not become healthy"
            else:
                started = time.perf_counter()
                try:
                    response = await client.post(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": "Reply with exactly the word OK."}],
                            "max_tokens": 8, "temperature": 0, "stream": False,
                        },
                        timeout=90.0,
                    )
                    latency = time.perf_counter() - started
                    if response.status_code >= 400:
                        error = response.text[:300]
                    else:
                        tok_s = _tok_s(response.json(), latency)
                        ok = True
                except httpx.HTTPError as exc:
                    error = str(exc)
    finally:
        await _stop_proc(proc)
        log_handle.close()
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        with contextlib.suppress(OSError):
            log_path.unlink()
    if not ok and not error:
        error = text[-400:]
    elif _oom(text) or _oom(error):
        ok = False
        error = error or text[-400:] or "out of memory"
    return ok, tok_s, error


async def _live_sweep(job_id: str) -> None:
    job = _JOBS.get(job_id)
    if not job:
        return
    try:
        from backend.runner.llama import find_binary

        binary = find_binary()
        if binary is None:
            job["log"].append("llama-server is not installed; the estimate was kept without a live test.")
            _finish(job)
            return
        job["log"].append("Live test: launching llama-server for each candidate.")
        for candidate in list(job.get("plan") or []):
            if job.get("status") == "done":
                return
            try:
                ok, tok_s, error = await _launch_candidate(str(binary), job["model"], candidate)
            except Exception as exc:  # noqa: BLE001
                ok, tok_s, error = False, 0.0, str(exc)
            note_result(job_id, ok=ok, tok_s=tok_s, error=error)
        if job.get("status") != "done":
            _finish(job)
    except Exception as exc:  # noqa: BLE001
        job["log"].append(f"Live test stopped: {exc}")
        job["status"] = "done"


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in job.items() if k != "plan"} | {"steps": len(job.get("plan") or []), "step": job.get("index") or 0}


def note_result(job_id: str, *, ok: bool, tok_s: float = 0, error: str = "") -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Auto-tune job was not found.")
    index = int(job["index"])
    plan = job["plan"]
    if index >= len(plan):
        job["status"] = "done"
        return {"job": public_job(job)}
    current = plan[index]
    if ok and not _oom(error):
        if tok_s >= float(job.get("tok_s") or 0):
            job["best"] = current
            job["tok_s"] = float(tok_s)
        job["log"].append(f"layers {current['layers']} · {tok_s:.1f} tok/s")
    else:
        job["log"].append(f"layers {current['layers']} skipped ({'out of memory' if _oom(error) else (error or 'failed')})")
        if _oom(error):
            # Heavier configs will not fit either.
            job["index"] = len(plan)
            _finish(job)
            return {"job": public_job(job), "next": None}
    job["index"] = index + 1
    if job["index"] >= len(plan):
        _finish(job)
        return {"job": public_job(job), "next": None}
    return {"job": public_job(job), "next": plan[job["index"]]}


def _finish(job: dict[str, Any]) -> None:
    job["status"] = "done"
    best = job.get("best") or (job["plan"][0] if job.get("plan") else None)
    if best:
        saved = save_preset(job["model"], best, verified=bool(job.get("best")), tok_s=float(job.get("tok_s") or 0))
        job["saved"] = saved
        job["log"].append("Saved the best verified config for this model on this machine." if job.get("best") else "No candidate was verified; the estimate was kept.")
        if not job.get("best"):
            save_preset(job["model"], best, verified=False, tok_s=0)


@router.post("/jobs/{job_id}/result")
def post_result(job_id: str, ok: bool = True, tok_s: float = 0, error: str = "") -> dict[str, Any]:
    return note_result(job_id, ok=ok, tok_s=tok_s, error=error)


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Auto-tune job was not found.")
    return {"job": public_job(job)}
