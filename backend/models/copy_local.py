"""v1.5.3b: copy a remote / NAS model (and optional matching mmproj) to local disk."""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.config import DATA_DIR, default_models_dir, get_folders, set_folders
from backend.models.scanner import (
    is_folder_writable,
    is_forbidden_upload_location,
    scan_all_models,
    size_human,
)
from backend.storage import mounts

router = APIRouter(prefix="/api/models", tags=["models"])

CHUNK_SIZE = 4 * 1024 * 1024
SPACE_MARGIN = 64 * 1024 * 1024
BLOCKED_DEST_PREFIXES = ("/mnt/models",)
ACTIVE_STATUSES = {"copying", "finalising"}

_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}


class CopyStartBody(BaseModel):
    include_mmproj: bool = True


def is_remote_path(path: str | Path, entries: list[dict[str, Any]] | None = None) -> bool:
    """True when *path* lives on a network / remote filesystem or a /mnt|/media share."""
    return mounts.is_network_path(path, entries)


def _is_blocked_dest(path: Path) -> bool:
    text = str(path)
    for prefix in BLOCKED_DEST_PREFIXES:
        if text == prefix or text.startswith(prefix.rstrip("/") + "/"):
            return True
    return False


def is_writable_local_dir(path: str | Path, entries: list[dict[str, Any]] | None = None) -> bool:
    candidate = Path(path)
    try:
        resolved = candidate.resolve()
    except OSError:
        return False
    if not resolved.is_dir():
        return False
    if _is_blocked_dest(resolved) or is_remote_path(resolved, entries):
        return False
    if is_forbidden_upload_location(resolved):
        try:
            if resolved != default_models_dir().resolve():
                return False
        except OSError:
            return False
    return is_folder_writable(resolved)


def local_destination_dir(entries: list[dict[str, Any]] | None = None) -> Path:
    """A writable local model folder — never a NAS share and never ``/mnt/models``.

    Prefers a configured local library folder, then the default models directory
    (``/opt/llm-dash/models`` on a packaged install), then ``<data>/models``.
    """
    rows = entries if entries is not None else mounts.read_proc_mounts()
    preferred: list[Path] = []
    for folder in get_folders():
        path = Path(folder["path"]).expanduser()
        if path.is_dir() and is_writable_local_dir(path, rows):
            preferred.append(path.resolve())
    default = default_models_dir()
    fallback = Path(DATA_DIR) / "models"
    for candidate in (default, fallback):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if is_writable_local_dir(candidate, rows) and candidate.resolve() not in preferred:
            preferred.append(candidate.resolve())
    if not preferred:
        raise HTTPException(
            status_code=409,
            detail="No writable local model folder is available. Add a local folder in Settings (not /mnt/models or a NAS share).",
        )
    for path in preferred:
        try:
            if path == default.resolve():
                return path
        except OSError:
            continue
    return preferred[0]


def matching_mmproj(model_path: Path) -> Path | None:
    """The paired vision projector in the model's folder, if one exists."""
    from backend.models.gguf_info import find_mmproj, is_projector_file

    if is_projector_file(model_path):
        return None
    try:
        return find_mmproj(model_path, check_dims=False)
    except Exception:  # noqa: BLE001
        return None


def _file_info(path: Path) -> dict[str, Any]:
    size = path.stat().st_size if path.is_file() else 0
    return {
        "path": str(path),
        "name": path.name,
        "size_bytes": size,
        "size_human": size_human(size),
    }


def _resolve_model(model_id: str) -> dict[str, Any]:
    catalog = scan_all_models()
    match = next((item for item in catalog if item["id"] == model_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Model not found in the library.")
    return match


def _disk_free(path: Path) -> int:
    try:
        return int(shutil.disk_usage(path).free)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Could not read free space at {path}: {exc}") from exc


def plan_copy(model_id: str, *, include_mmproj: bool = True, entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Preview a Copy to Local job: paths, sizes, matching mmproj, and free space."""
    model = _resolve_model(model_id)
    source = Path(model["path"])
    from backend.models.shards import inspect_set, local_parts_to_copy, missing_parts_message

    parts = local_parts_to_copy(source)
    if not parts or not any(item.is_file() for item in parts):
        raise HTTPException(status_code=404, detail="The model file is no longer on disk.")
    source = parts[0]
    if not is_remote_path(source, entries):
        raise HTTPException(status_code=400, detail="This model is already on local disk.")
    dest_dir = local_destination_dir(entries)
    files = [_file_info(item) for item in parts if item.is_file()]
    if files:
        files[0]["role"] = "model"
        for extra in files[1:]:
            extra["role"] = "split-part"
    projector = matching_mmproj(source) if include_mmproj else None
    if include_mmproj and projector and projector.is_file():
        files.append({**_file_info(projector), "role": "mmproj"})
    else:
        projector = None
    if files and not files[0].get("role"):
        files[0]["role"] = "model"
    # v1.6.2m: a file that is already local at the same size is skipped, not a blocker.
    # Only the main model file existing locally disables Copy. An mmproj that is already
    # here (and the box unticked, or the same size) must not keep the button disabled.
    skipped: list[str] = []
    blocked = False
    copy_files: list[dict[str, Any]] = []
    for item in files:
        dest = dest_dir / item["name"]
        role = item.get("role") or "model"
        if dest.is_file():
            try:
                same_size = dest.stat().st_size == int(item["size_bytes"])
            except OSError:
                same_size = False
            if role == "model":
                blocked = True
            elif same_size:
                skipped.append(item["name"])
                continue
            else:
                skipped.append(item["name"])
                continue
        copy_files.append(item)
    files = copy_files
    total = sum(int(item["size_bytes"]) for item in files)
    free = _disk_free(dest_dir)
    enough = free >= total + SPACE_MARGIN if files else not blocked
    warning = ""
    split_msg = missing_parts_message(source) if inspect_set(source) else ""
    if split_msg:
        warning = split_msg
    if blocked:
        warning = "The main model file already exists locally. Copy to Local only brings files that are not here yet."
    elif not enough:
        warning = (
            f"Not enough free space on the local disk: {size_human(free)} available, "
            f"{size_human(total + SPACE_MARGIN)} needed."
        )
    elif not files:
        warning = "Every selected file is already on local disk" + (f" ({', '.join(skipped)} skipped)." if skipped else ".")
    elif skipped:
        warning = "Already local, left as they are: " + ", ".join(skipped)
    elif free < total + 1024 * 1024 * 1024:
        warning = f"Local disk space is tight ({size_human(free)} free after this copy: {size_human(max(0, free - total))})."
    if split_msg and warning and warning != split_msg and not blocked:
        warning = f"{warning} {split_msg}"
    return {
        "model_id": model["id"],
        "name": model["name"],
        "filename": model["filename"],
        "source_path": str(source),
        "destination_dir": str(dest_dir),
        "files": files,
        "include_mmproj": bool(projector),
        "mmproj": _file_info(projector) if projector else None,
        "total_bytes": total,
        "total_human": size_human(total),
        "free_bytes": free,
        "free_human": size_human(free),
        "enough_space": enough,
        "can_copy": bool(files) and enough and not blocked,
        "skipped": skipped,
        "warning": warning,
        "note": "This is a copy. The original file on the NAS / remote storage is left untouched and is never deleted.",
    }


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    copied = int(job.get("bytes_copied") or 0)
    total = int(job.get("total_bytes") or 0)
    started = float(job.get("started_at") or 0)
    elapsed = max(0.001, time.monotonic() - started) if job.get("status") in ACTIVE_STATUSES else max(0.001, float(job.get("elapsed_s") or 0.001))
    speed_bps = copied / elapsed if job.get("status") in ACTIVE_STATUSES else float(job.get("speed_bps") or 0)
    percent = round((copied * 100 / total), 1) if total else 0.0
    return {
        "id": job["id"],
        "model_id": job["model_id"],
        "name": job["name"],
        "status": job["status"],
        "bytes_copied": copied,
        "total_bytes": total,
        "percent": min(100.0, percent),
        "speed_bps": int(speed_bps),
        "speed_mb_s": round(speed_bps / (1024 * 1024), 2),
        "current_file": job.get("current_file") or "",
        "source_path": job.get("source_path") or "",
        "destination_dir": job.get("destination_dir") or "",
        "include_mmproj": bool(job.get("include_mmproj")),
        "copied_files": list(job.get("copied_files") or []),
        "error": job.get("error") or "",
        "message": job.get("message") or "",
        "acknowledged": bool(job.get("acknowledged")),
    }


def list_jobs() -> list[dict[str, Any]]:
    with _lock:
        return [_public_job(job) for job in _jobs.values()]


def get_job(job_id: str) -> dict[str, Any]:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Copy job not found.")
        return _public_job(job)


def acknowledge_job(job_id: str) -> dict[str, Any]:
    """v1.5.9: mark a finished copy's notification as shown (shared by every device), so a page
    reload does not announce it again after the user cleared Notifications."""
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Copy job not found.")
        if job.get("status") in ACTIVE_STATUSES:
            raise HTTPException(status_code=409, detail="Copy is still running.")
        job["acknowledged"] = True
        return {"ok": True, "job": _public_job(job)}


def _update(job_id: str, **fields: Any) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return
        job.update(fields)


def _cancelled(job_id: str) -> bool:
    with _lock:
        job = _jobs.get(job_id)
        return bool(job and job.get("cancel_requested"))


def _copy_one(job_id: str, source: Path, dest_dir: Path) -> Path:
    dest = dest_dir / source.name
    part = dest_dir / (source.name + ".part")
    if dest.exists():
        raise RuntimeError(f"A local file already exists: {dest}")
    if part.exists():
        part.unlink()
    _update(job_id, current_file=source.name)
    try:
        with open(source, "rb") as reader, open(part, "wb") as writer:
            while True:
                if _cancelled(job_id):
                    raise InterruptedError("cancelled")
                chunk = reader.read(CHUNK_SIZE)
                if not chunk:
                    break
                writer.write(chunk)
                with _lock:
                    job = _jobs[job_id]
                    job["bytes_copied"] = int(job.get("bytes_copied") or 0) + len(chunk)
        os.replace(part, dest)
    except Exception:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dest


def _ensure_folder_configured(path: Path) -> None:
    folders = get_folders()
    try:
        key = str(path.resolve())
    except OSError:
        key = str(path)
    if any(str(Path(entry["path"]).expanduser()) == key or entry["path"] == str(path) for entry in folders):
        return
    # Also compare resolved keys when the configured folder exists.
    for entry in folders:
        try:
            if Path(entry["path"]).expanduser().resolve() == path.resolve():
                return
        except OSError:
            continue
    folders.append({"path": key, "recursive": True})
    set_folders(folders)


def _run_job(job_id: str) -> None:
    with _lock:
        job = _jobs[job_id]
        sources = [Path(item) for item in job["sources"]]
        dest_dir = Path(job["destination_dir"])
        source_path = Path(job["source_path"])
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        copied: list[str] = []
        for src in sources:
            if not src.is_file():
                raise RuntimeError(f"Source file is missing: {src}")
            if not is_remote_path(src) and src.resolve() != source_path.resolve() and src.parent.resolve() != source_path.parent.resolve():
                # mmproj must stay a sibling on the same remote share; the primary
                # source was already validated as remote when the job started.
                pass
            target = _copy_one(job_id, src, dest_dir)
            copied.append(str(target))
            # The original on the NAS is never deleted.
            if not src.is_file():
                raise RuntimeError("The source file disappeared during the copy; the original was not deleted by Anvil-LLM.")
            _update(job_id, copied_files=list(copied))
        if _cancelled(job_id):
            raise InterruptedError("cancelled")
        _update(job_id, status="finalising", current_file="", message="Scanning local library…")
        _ensure_folder_configured(dest_dir)
        from backend.models.scanner import invalidate_library_cache

        invalidate_library_cache()
        scan_all_models()
        with _lock:
            job = _jobs[job_id]
            elapsed = max(0.001, time.monotonic() - float(job["started_at"]))
            job.update(status="done", percent=100.0, elapsed_s=elapsed, speed_bps=int(job["bytes_copied"] / elapsed), current_file="", message="Copy complete. The original on remote storage was left untouched.")
    except InterruptedError:
        with _lock:
            job = _jobs[job_id]
            job.update(status="cancelled", error="", message="Copy cancelled. The original file on remote storage was left untouched.", elapsed_s=max(0.001, time.monotonic() - float(job["started_at"])))
    except Exception as exc:  # noqa: BLE001
        with _lock:
            job = _jobs[job_id]
            job.update(status="error", error=str(exc)[:400], message=str(exc)[:400], elapsed_s=max(0.001, time.monotonic() - float(job["started_at"])))


def start_copy(model_id: str, *, include_mmproj: bool = True, entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    plan = plan_copy(model_id, include_mmproj=include_mmproj, entries=entries)
    if not plan["enough_space"]:
        raise HTTPException(status_code=409, detail=plan["warning"] or "Not enough free space on the local disk.")
    if not plan["can_copy"]:
        raise HTTPException(status_code=409, detail=plan["warning"] or "Cannot copy this model to local disk.")
    with _lock:
        for existing in _jobs.values():
            if existing.get("model_id") == model_id and existing.get("status") in ACTIVE_STATUSES:
                raise HTTPException(status_code=409, detail="A copy of this model is already in progress.")
        job_id = uuid.uuid4().hex[:16]
        sources = [item["path"] for item in plan["files"]]
        job = {
            "id": job_id,
            "model_id": model_id,
            "name": plan["name"],
            "status": "copying",
            "bytes_copied": 0,
            "total_bytes": plan["total_bytes"],
            "current_file": Path(sources[0]).name if sources else "",
            "source_path": plan["source_path"],
            "destination_dir": plan["destination_dir"],
            "include_mmproj": bool(plan["mmproj"]),
            "sources": sources,
            "copied_files": [],
            "error": "",
            "message": "Copying…",
            "started_at": time.monotonic(),
            "cancel_requested": False,
        }
        _jobs[job_id] = job
        public = _public_job(job)
    thread = threading.Thread(target=_run_job, args=(job_id,), name=f"anvil-copy-{job_id}", daemon=True)
    thread.start()
    return public


def cancel_copy(job_id: str) -> dict[str, Any]:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Copy job not found.")
        if job["status"] in ACTIVE_STATUSES:
            job["cancel_requested"] = True
            job["message"] = "Cancelling…"
        return _public_job(job)


def reset_jobs() -> None:
    """Test helper: drop in-memory copy jobs."""
    with _lock:
        _jobs.clear()


@router.get("/copy-local/jobs")
def copy_jobs_endpoint() -> dict[str, Any]:
    jobs = list_jobs()
    active = [job for job in jobs if job["status"] in ACTIVE_STATUSES]
    return {"jobs": jobs, "active": active, "count": len(jobs)}


@router.post("/copy-local/jobs/{job_id}/ack")
def ack_copy_endpoint(job_id: str) -> dict[str, Any]:
    return acknowledge_job(job_id)


@router.get("/copy-local/jobs/{job_id}")
def copy_job_endpoint(job_id: str) -> dict[str, Any]:
    return get_job(job_id)


@router.post("/copy-local/jobs/{job_id}/cancel")
def cancel_copy_endpoint(job_id: str) -> dict[str, Any]:
    return cancel_copy(job_id)


@router.get("/{model_id}/copy-local")
def plan_copy_endpoint(model_id: str, include_mmproj: bool = True) -> dict[str, Any]:
    return plan_copy(model_id, include_mmproj=include_mmproj)


@router.post("/{model_id}/copy-local")
def start_copy_endpoint(model_id: str, body: CopyStartBody | None = None) -> dict[str, Any]:
    include = True if body is None else body.include_mmproj
    return start_copy(model_id, include_mmproj=include)
