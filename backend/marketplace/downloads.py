"""Background Hugging Face GGUF download manager."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import unquote

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field

from backend.config import default_models_dir
from backend.marketplace.huggingface import (
    USER_AGENT,
    hf_resolve_url,
    validate_repo_id,
)
from backend.models.scanner import (
    SAFE_DIR_NAME_RE,
    ensure_folder_registered,
    folder_disk,
    is_folder_writable,
    scan_all_models,
)
from backend.models.uploader import (
    DISK_HEADROOM,
    INVALID_GGUF_MESSAGE,
    inspect_gguf_header,
    sanitize_filename,
)

DOWNLOAD_DIR_NAME = ".llm-dash-downloads"
CHUNK = 1024 * 1024

_JOBS: dict[str, dict[str, Any]] = {}
_LOCK = Lock()
_TASKS: dict[str, asyncio.Task] = {}

def default_download_url(repo_id: str, filename: str, revision: str = "main") -> str:
    import os
    from urllib.parse import quote

    override = os.environ.get("LLM_DASH_DOWNLOAD_BASE")
    if override:
        return f"{override.rstrip('/')}/{quote(Path(filename).name)}"
    return hf_resolve_url(repo_id, filename, revision)


# Tests may replace this hook.
download_url_for = default_download_url


class DownloadStart(BaseModel):
    repo_id: str
    filename: str
    target_folder: str = ""
    source: str = "huggingface"
    # GGUF-Radar: a MALICIOUS pre-download verdict blocks the download unless the user overrides.
    override_malicious: bool = False


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


def sanitize_repo_path(raw: str) -> str:
    text = unquote(str(raw or "")).strip().replace("\\", "/")
    if not text or text.startswith("/") or ".." in Path(text).parts or "\x00" in text:
        raise _http_error(400, "Filename must not contain a path.")
    if Path(text).name.startswith("."):
        raise _http_error(400, "Filename must not start with a dot.")
    if not text.lower().endswith(".gguf"):
        raise _http_error(400, "Only .gguf model files can be downloaded.")
    return text


def resolve_download_folder(raw: str | None) -> Path:
    text = str(raw or "").strip()
    path = Path(text).expanduser() if text else default_models_dir()
    if not path.is_absolute():
        raise _http_error(400, "Destination folder must be an absolute path.")
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise _http_error(400, f"Could not resolve destination folder: {exc}") from exc
    if not resolved.is_dir():
        if resolved == default_models_dir().resolve() or resolved == default_models_dir():
            resolved.mkdir(parents=True, exist_ok=True)
        else:
            raise _http_error(400, f"Destination folder does not exist: {resolved}")
    if not is_folder_writable(resolved):
        raise _http_error(403, f"Destination folder is read-only: {resolved}")
    return resolved


ETA_SMOOTHING = 0.2  # weight of the newest 0.25 s sample in the rolling transfer rate


def rolling_rate(previous: Any, sample: float) -> float:
    """Exponentially-weighted transfer rate so the ETA does not jump on every chunk."""
    try:
        prev = float(previous or 0)
    except (TypeError, ValueError):
        prev = 0.0
    sample = max(0.0, float(sample or 0))
    if prev <= 0:
        return sample
    return prev + ETA_SMOOTHING * (sample - prev)


def estimate_eta(total: int, done: int, rate_bps: float) -> int | None:
    """Seconds remaining, or None while the size or rate is unknown."""
    if total <= 0 or rate_bps <= 1 or done >= total:
        return None if done < total or total <= 0 else 0
    return int(round((total - done) / rate_bps))


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    total = int(job.get("total_bytes") or 0)
    done = int(job.get("downloaded_bytes") or 0)
    percent = 0.0
    if total > 0:
        percent = min(100.0, round(done * 100.0 / total, 2))
    return {
        "id": job["id"],
        "repo_id": job["repo_id"],
        "filename": job["filename"],
        "basename": job["basename"],
        "target_folder": job["target_folder"],
        "dest_path": job.get("dest_path") or "",
        "downloaded_bytes": done,
        "total_bytes": total,
        "percent": percent,
        "speed_bps": int(job.get("speed_bps") or 0),
        "avg_bps": int(job.get("avg_bps") or 0),
        "eta_seconds": estimate_eta(total, done, float(job.get("avg_bps") or 0)) if job["status"] == "downloading" else None,
        "status": job["status"],
        "error": job.get("error") or "",
        "started_at": job.get("started_at") or 0,
        "updated_at": job.get("updated_at") or 0,
        "radar": job.get("radar"),
    }


def list_downloads() -> dict[str, Any]:
    with _LOCK:
        jobs = [_public_job(job) for job in _JOBS.values()]
    jobs.sort(key=lambda item: item["started_at"], reverse=True)
    return {"downloads": jobs, "count": len(jobs)}


def get_download(download_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job = _JOBS.get(download_id)
        return _public_job(job) if job else None


def _set_job(download_id: str, **fields: Any) -> dict[str, Any] | None:
    with _LOCK:
        job = _JOBS.get(download_id)
        if not job:
            return None
        job.update(fields)
        job["updated_at"] = time.time()
        return dict(job)


def _dest_path(folder: Path, repo_id: str, basename: str) -> Path:
    author = repo_id.split("/", 1)[0]
    if author and SAFE_DIR_NAME_RE.fullmatch(author):
        dest_dir = folder / author
        dest_dir.mkdir(parents=True, exist_ok=True)
        return dest_dir / basename
    return folder / basename


def _unique_dest(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for index in range(2, 100):
        candidate = path.with_name(f"{stem}-{index}{suffix}")
        if not candidate.exists():
            return candidate
    return path.with_name(f"{stem}-{uuid.uuid4().hex[:8]}{suffix}")


async def _head_size(url: str) -> int:
    headers = {"User-Agent": USER_AGENT}
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=headers) as client:
            response = await client.head(url)
            if response.status_code < 400:
                length = response.headers.get("content-length")
                if length:
                    return int(length)
    except Exception:
        return 0
    return 0


async def _run_download(download_id: str) -> None:
    with _LOCK:
        job = dict(_JOBS.get(download_id) or {})
    if not job:
        return
    part = Path(job["part_path"])
    cancel: asyncio.Event = job["cancel"]
    url = job["url"]
    header = b""
    last_tick = time.time()
    last_bytes = 0
    try:
        part.parent.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": USER_AGENT}
        async with httpx.AsyncClient(timeout=None, follow_redirects=True, headers=headers) as client:
            async with client.stream("GET", url) as response:
                if response.status_code >= 400:
                    raise _http_error(response.status_code, f"Download failed ({response.status_code}).")
                total = int(response.headers.get("content-length") or job.get("total_bytes") or 0)
                if total:
                    _set_job(download_id, total_bytes=total)
                with open(part, "wb") as handle:
                    async for chunk in response.aiter_bytes(CHUNK):
                        if cancel.is_set():
                            raise asyncio.CancelledError()
                        if not chunk:
                            continue
                        if len(header) < 24:
                            need = 24 - len(header)
                            header += chunk[:need]
                            if len(header) >= 8:
                                try:
                                    inspect_gguf_header(header, require_full_header=len(header) >= 24)
                                except HTTPException as exc:
                                    raise exc
                        handle.write(chunk)
                        now = time.time()
                        with _LOCK:
                            current = _JOBS.get(download_id)
                            if not current:
                                return
                            current["downloaded_bytes"] = int(current.get("downloaded_bytes") or 0) + len(chunk)
                            elapsed = max(0.001, now - last_tick)
                            if now - last_tick >= 0.25:
                                delta = current["downloaded_bytes"] - last_bytes
                                current["speed_bps"] = int(delta / elapsed)
                                current["avg_bps"] = rolling_rate(current.get("avg_bps"), current["speed_bps"])
                                last_tick = now
                                last_bytes = current["downloaded_bytes"]
                            current["updated_at"] = now
                        await asyncio.sleep(0)
        if len(header) < 8:
            raise _http_error(400, INVALID_GGUF_MESSAGE)
        inspect_gguf_header(header, require_full_header=len(header) >= 24)
        _set_job(download_id, status="finalising")
        dest = Path(job["dest_path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(part), str(dest))
        ensure_folder_registered(Path(job["target_folder"]))
        try:
            scan_all_models()
        except Exception:
            pass
        _set_job(download_id, status="completed", dest_path=str(dest), speed_bps=0)
    except asyncio.CancelledError:
        _cleanup_part(part)
        _set_job(download_id, status="canceled", error="Download canceled.", speed_bps=0)
    except HTTPException as exc:
        _cleanup_part(part)
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        _set_job(download_id, status="error", error=detail or INVALID_GGUF_MESSAGE, speed_bps=0)
    except Exception as exc:  # noqa: BLE001
        _cleanup_part(part)
        _set_job(download_id, status="error", error=str(exc) or "Download failed.", speed_bps=0)
    finally:
        _TASKS.pop(download_id, None)


def _cleanup_part(part: Path) -> None:
    try:
        part.unlink(missing_ok=True)
        temp_dir = part.parent
        if temp_dir.is_dir() and not any(temp_dir.iterdir()):
            temp_dir.rmdir()
    except OSError:
        pass


async def resolve_source_url(repo_id_raw: str, filename: str, source_raw: str = "huggingface") -> tuple[str, str]:
    """Validate a marketplace file reference and return (download URL, repo_id)."""
    source = str(source_raw or "huggingface").strip() or "huggingface"
    rel_path = sanitize_repo_path(filename)
    if source in {"huggingface", "hf", ""}:
        repo_id = validate_repo_id(repo_id_raw)
        url = download_url_for(repo_id, rel_path)
    elif source == "ollama":
        from backend.marketplace.ollama import resolve_ollama_download_url, validate_ollama_model

        repo_id = validate_ollama_model(repo_id_raw)
        url = await resolve_ollama_download_url(repo_id, rel_path)
    elif source == "modelscope":
        from backend.marketplace.modelscope import resolve_modelscope_download_url, validate_modelscope_repo

        repo_id = validate_modelscope_repo(repo_id_raw)
        url = await resolve_modelscope_download_url(repo_id, rel_path)
    else:
        from backend.marketplace.sources import resolve_custom_download_url, validate_custom_repo_id

        repo_id = validate_custom_repo_id(repo_id_raw)
        url = await resolve_custom_download_url(source, repo_id, rel_path)
    return url, repo_id


def radar_predownload_enabled() -> bool:
    import os

    if os.environ.get("LLM_DASH_RADAR_PREDOWNLOAD", "").strip().lower() in {"0", "false", "off", "no"}:
        return False
    from backend.config import get_setting

    return (get_setting("radar_predownload_enabled", "true") or "true").strip().lower() in {"1", "true", "yes", "on"}


async def _radar_precheck(url: str, label: str) -> dict[str, Any] | None:
    if not radar_predownload_enabled():
        return None
    from backend.radar.remote import scan_remote_url

    try:
        report = await asyncio.to_thread(scan_remote_url, url, label)
    except Exception as exc:  # noqa: BLE001
        report = {"verdict": "ERROR", "error": f"Remote check failed: {exc}", "findings": []}
    return {
        "verdict": report.get("verdict") or "ERROR",
        "findings": list(report.get("findings") or [])[:25],
        "finding_counts": report.get("finding_counts") or {},
        "error": report.get("error") or "",
        "bytes_inspected": report.get("bytes_inspected") or 0,
        "file_size": report.get("file_size"),
    }


async def start_download(body: DownloadStart) -> dict[str, Any]:
    rel_path = sanitize_repo_path(body.filename)
    basename = sanitize_filename(Path(rel_path).name)
    url, repo_id = await resolve_source_url(body.repo_id, body.filename, body.source)
    radar = await _radar_precheck(url, f"{repo_id}/{rel_path}")
    if radar is not None:
        from backend.runner.manager import append_log

        verdict = radar["verdict"]
        level = {"MALICIOUS": "ERROR", "WARNING": "WARN"}.get(verdict, "INFO")
        if verdict == "MALICIOUS" and body.override_malicious:
            append_log("WARN", "gguf-radar", "all", f"pre-download check MALICIOUS for {repo_id}/{rel_path} — user override, downloading anyway")
        else:
            append_log(level, "gguf-radar", "all", f"pre-download check {verdict} for {repo_id}/{rel_path} ({radar['bytes_inspected']:,} header bytes inspected)")
        if verdict == "MALICIOUS" and not body.override_malicious:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "radar_malicious",
                    "message": f"GGUF-Radar flagged {basename} as MALICIOUS. Download blocked.",
                    "radar": radar,
                },
            )
    folder = resolve_download_folder(body.target_folder)
    dest = _unique_dest(_dest_path(folder, repo_id, basename))
    expected = await _head_size(url)
    disk = folder_disk(folder)
    needed = (expected or 0) + DISK_HEADROOM
    if expected and disk["free_bytes"] < needed:
        raise _http_error(507, "Not enough free disk space to download that model.")

    download_id = uuid.uuid4().hex[:12]
    part = folder / DOWNLOAD_DIR_NAME / f"{download_id}.part"
    job = {
        "id": download_id,
        "repo_id": repo_id,
        "filename": rel_path,
        "basename": basename,
        "target_folder": str(folder),
        "dest_path": str(dest),
        "part_path": str(part),
        "url": url,
        "downloaded_bytes": 0,
        "total_bytes": expected,
        "speed_bps": 0,
        "status": "downloading",
        "error": "",
        "started_at": time.time(),
        "updated_at": time.time(),
        "cancel": asyncio.Event(),
        "radar": radar,
    }
    with _LOCK:
        _JOBS[download_id] = job
    _TASKS[download_id] = asyncio.create_task(_run_download(download_id))
    return {"ok": True, "download": _public_job(job)}


async def cancel_download(download_id: str) -> dict[str, Any]:
    with _LOCK:
        job = _JOBS.get(download_id)
        if not job:
            raise _http_error(404, "Download was not found.")
        job["cancel"].set()
        current = dict(job)
    task = _TASKS.get(download_id)
    if task:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    if current.get("status") in {"downloading", "finalising"}:
        _cleanup_part(Path(current["part_path"]))
        updated = _set_job(download_id, status="canceled", error="Download canceled.", speed_bps=0)
        current = updated or current
    public = get_download(download_id)
    return {"ok": True, "download": public}


async def shutdown_downloads() -> None:
    ids = list(_TASKS.keys())
    for download_id in ids:
        try:
            await cancel_download(download_id)
        except Exception:
            pass
