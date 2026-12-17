"""v1.6.2m: auto-tune GPU layers and MoE CPU offload for one model on one machine.

The estimate uses GGUF metadata plus free VRAM and RAM. When llama-server lists
``--fit`` / ``--fit-target``, that is preferred. A short sweep around the estimate
tries neighbouring layer / n-cpu-moe values, treats an out-of-memory start as a miss,
and stores the best verified config keyed by model path and hardware.
"""

from __future__ import annotations

import hashlib
import json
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
def start_tune(body: TuneBody) -> dict[str, Any]:
    """Record a sweep plan. The live runner tries each candidate and keeps the best that did not OOM."""
    path = Path(body.model)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Model file was not found.")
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
    return {"job": public_job(_JOBS[job_id])}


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
