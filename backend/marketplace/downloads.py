"""Background Hugging Face GGUF download manager.

v1.5.5: parallel multi-connection downloads (HTTP range requests written straight into the
``.part`` file with ``os.pwrite``), per-piece retry/resume, resume of an interrupted download
after a dashboard restart, server-side de-duplication of in-flight downloads, and a one-shot
"download complete" acknowledgement so the notification is shown once.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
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
    only_suffixes_message,
    sanitize_filename,
)

DOWNLOAD_DIR_NAME = ".llm-dash-downloads"
CHUNK = 1024 * 1024
HEADER_PROBE_BYTES = 24
DEFAULT_CONNECTIONS = 8
MIN_CONNECTIONS = 1
MAX_CONNECTIONS = 16
DEFAULT_PIECE_BYTES = 32 * 1024 * 1024
PIECE_RETRIES = 6
RESUME_MAX_AGE = 7 * 24 * 60 * 60
ACTIVE_STATUSES = {"starting", "downloading", "finalising"}
PAUSED_STATUSES = {"paused"}
# v1.5.9a: shown once every byte is in, while the file is flushed, checked and moved into place
# (a 4 GB file used to sit at "Downloading · 4.36 GB / 4.36 GB · 72 KB/s" for this step).
FINISHING_MESSAGE = "Finishing… (verifying and moving into place)"
_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", re.I)

_JOBS: dict[str, dict[str, Any]] = {}
_LOCK = Lock()
_TASKS: dict[str, asyncio.Task] = {}
# v1.5.5: start requests still in their pre-flight (GGUF-Radar check, HEAD) keyed by file, so
# a double-tap on Download joins the first request instead of starting a second download.
_PENDING: dict[tuple[str, ...], asyncio.Future] = {}




def _proxy_kwargs(proxy: str | None = None, *, use_proxy: bool = True) -> dict:
    """v1.6.1: optional download proxy (Settings -> Image Generation -> LoRAs).

    v1.6.2b: ``proxy`` overrides the saved proxy for one attempt (automatic fallback).
    v1.6.2m: only LoRA downloads take the proxy. Regular model downloads go direct.
    """
    if not use_proxy:
        return {}
    from backend.net_proxy import client_kwargs

    return client_kwargs(proxy)


def _job_uses_proxy(job: dict | None) -> bool:
    return str((job or {}).get("kind") or "") == "lora"


def _note_proxy_failure(exc: BaseException) -> None:
    """v1.6.2: flag the download proxy in the UI when it is the likely cause of a failed download."""
    try:
        from backend.net_proxy import looks_like_proxy_failure, mark_failed

        if looks_like_proxy_failure(exc):
            mark_failed(f"{exc.__class__.__name__}: {exc}")
    except Exception:  # noqa: BLE001
        pass


def _clamp_connections(value: Any, default: int = DEFAULT_CONNECTIONS) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(MIN_CONNECTIONS, min(MAX_CONNECTIONS, number))


def download_connections() -> int:
    """Parallel connections per download (Settings → Marketplace; default 8, 1–16)."""
    env = os.environ.get("LLM_DASH_DOWNLOAD_CONNECTIONS")
    if env:
        return _clamp_connections(env)
    try:
        from backend.config import get_setting

        return _clamp_connections(get_setting("download_connections", str(DEFAULT_CONNECTIONS)))
    except Exception:  # noqa: BLE001
        return DEFAULT_CONNECTIONS


def piece_bytes() -> int:
    try:
        value = int(os.environ.get("LLM_DASH_DOWNLOAD_PIECE_BYTES") or DEFAULT_PIECE_BYTES)
    except ValueError:
        value = DEFAULT_PIECE_BYTES
    return max(64 * 1024, value)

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
    # Pre-download scan error: fail closed unless the user explicitly confirms.
    override_scan_error: bool = False
    # v1.5.5: parallel range connections for this download (None = Settings value, default 8).
    connections: int | None = Field(default=None, ge=MIN_CONNECTIONS, le=MAX_CONNECTIONS)


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


GGUF_ONLY = (".gguf",)
# v1.5.6: diffusion companion files (VAE / text encoders) from the verified catalogue only.
COMPONENT_SUFFIXES = (".gguf", ".safetensors", ".sft")


def inspect_safetensors_header(header: bytes) -> None:
    """A .safetensors file starts with a little-endian u64 JSON-header length, then '{'."""
    if len(header) < 9:
        raise _http_error(400, "Downloaded file is not a valid .safetensors file.")
    length = int.from_bytes(header[:8], "little")
    if not (2 <= length <= 100 * 1024 * 1024) or header[8:9] != b"{":
        raise _http_error(400, "Downloaded file is not a valid .safetensors file.")


def sanitize_repo_path(raw: str, suffixes: tuple[str, ...] = GGUF_ONLY) -> str:
    text = unquote(str(raw or "")).strip().replace("\\", "/")
    if not text or text.startswith("/") or ".." in Path(text).parts or "\x00" in text:
        raise _http_error(400, "Filename must not contain a path.")
    if Path(text).name.startswith("."):
        raise _http_error(400, "Filename must not start with a dot.")
    if not text.lower().endswith(tuple(suffixes)):
        raise _http_error(400, only_suffixes_message(tuple(suffixes), "downloaded"))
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
        "message": job.get("message") or "",
        "error": job.get("error") or "",
        "started_at": job.get("started_at") or 0,
        "updated_at": job.get("updated_at") or 0,
        "completed_at": job.get("completed_at") or 0,
        "radar": job.get("radar"),
        "source": job.get("source") or "huggingface",
        "connections": int(job.get("connections") or 1),
        "parallel": bool(job.get("parallel")),
        "resumed_bytes": int(job.get("resumed_bytes") or 0),
        "resumable": bool(job.get("resumable")),
        "acknowledged": bool(job.get("acknowledged")),
        "is_split": bool(job.get("is_split")),
        "part_count": int(job.get("part_count") or 0),
        "current_part": int(job.get("current_part") or 0),
        "parts_label": job.get("parts_label") or "",
        # v1.6.2b: LoRA / Civitai downloads share this list. kind is "" (GGUF / image model from the
        # marketplace), "lora" or "checkpoint"; note says when the proxy was switched.
        "kind": job.get("kind") or "",
        "note": job.get("note") or "",
        "title": job.get("title") or "",
    }


def list_downloads() -> dict[str, Any]:
    with _LOCK:
        jobs = [
            _public_job(job)
            for job in _JOBS.values()
            if not (job.get("acknowledged") and job.get("status") in {"completed", "error", "canceled"})
        ]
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
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=headers, **_proxy_kwargs(use_proxy=False)) as client:
            response = await client.head(url)
            if response.status_code < 400:
                length = response.headers.get("content-length")
                if length:
                    return int(length)
    except Exception:
        return 0
    return 0


class _RangeLost(Exception):
    """The server stopped honouring Range requests mid-download."""


def _mark_finishing(job: dict[str, Any]) -> None:
    """Caller holds _LOCK. All bytes are in: switch to the finishing state and drop the speed."""
    if job.get("status") in {"starting", "downloading"}:
        job["status"] = "finalising"
        job["message"] = FINISHING_MESSAGE
        job["finishing_started_at"] = time.time()
    job["speed_bps"] = 0
    job["avg_bps"] = 0


def _begin_finishing(download_id: str) -> None:
    with _LOCK:
        job = _JOBS.get(download_id)
        if job:
            _mark_finishing(job)
            job["updated_at"] = time.time()


class _Progress:
    """Shared byte counter + rolling speed for every connection of one job."""

    def __init__(self, download_id: str, start_bytes: int = 0):
        self.download_id = download_id
        self.last_tick = time.time()
        self.last_bytes = start_bytes

    def add(self, count: int) -> bool:
        now = time.time()
        with _LOCK:
            current = _JOBS.get(self.download_id)
            if not current:
                return False
            current["downloaded_bytes"] = int(current.get("downloaded_bytes") or 0) + int(count)
            total = int(current.get("total_bytes") or 0)
            if total and current["downloaded_bytes"] >= total:
                _mark_finishing(current)
                current["updated_at"] = now
                return True
            elapsed = max(0.001, now - self.last_tick)
            if now - self.last_tick >= 0.25:
                delta = current["downloaded_bytes"] - self.last_bytes
                current["speed_bps"] = int(delta / elapsed)
                current["avg_bps"] = rolling_rate(current.get("avg_bps"), current["speed_bps"])
                self.last_tick = now
                self.last_bytes = current["downloaded_bytes"]
            current["updated_at"] = now
        return True


def parse_content_range(value: str | None) -> tuple[int, int, int] | None:
    """``bytes 0-23/12345`` → (0, 23, 12345); None when absent or the total is unknown."""
    match = _CONTENT_RANGE_RE.search(str(value or ""))
    if not match or match.group(3) == "*":
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


async def probe_download(client: httpx.AsyncClient, url: str) -> dict[str, Any]:
    """Read the first GGUF header bytes with a Range request (redirects followed).

    Returns ``{"header", "total", "ranges", "final_url"}``. A server that ignores Range
    answers 200 with the whole body; only the first bytes are read before the stream closes.
    """
    headers = {"Range": f"bytes=0-{HEADER_PROBE_BYTES - 1}", "Accept-Encoding": "identity"}
    async with client.stream("GET", url, headers=headers) as response:
        if response.status_code == 416:
            return {"header": b"", "total": 0, "ranges": False, "final_url": str(response.url)}
        if response.status_code >= 400:
            raise _http_error(response.status_code, f"Download failed ({response.status_code}).")
        header = b""
        async for chunk in response.aiter_bytes(HEADER_PROBE_BYTES):
            header += chunk
            if len(header) >= HEADER_PROBE_BYTES:
                break
        header = header[:HEADER_PROBE_BYTES]
        ranged = parse_content_range(response.headers.get("content-range")) if response.status_code == 206 else None
        if ranged:
            total = ranged[2]
        else:
            total = int(response.headers.get("content-length") or 0) if response.status_code == 200 else 0
        return {"header": header, "total": total, "ranges": bool(ranged), "final_url": str(response.url)}


def _sidecar(part: Path) -> Path:
    return part.with_name(part.name + ".json")


def _read_sidecar(part: Path) -> dict[str, Any]:
    try:
        data = json.loads(_sidecar(part).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_sidecar(part: Path, data: dict[str, Any]) -> None:
    target = _sidecar(part)
    tmp = target.with_name(target.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, target)
    except OSError:
        pass


def plan_pieces(total: int, size: int) -> list[tuple[int, int, int]]:
    """Split ``total`` bytes into (index, start, end-inclusive) pieces of ``size`` bytes."""
    pieces = []
    start = 0
    index = 0
    while start < total:
        end = min(total, start + size) - 1
        pieces.append((index, start, end))
        start = end + 1
        index += 1
    return pieces


async def _download_parallel(
    download_id: str,
    client: httpx.AsyncClient,
    url: str,
    probe: dict[str, Any],
    part: Path,
    connections: int,
    cancel: asyncio.Event,
    *,
    base_bytes: int = 0,
    keep_total: bool = False,
) -> None:
    total = int(probe["total"])
    size = piece_bytes()
    pieces = plan_pieces(total, size)
    key = _job_key_text(download_id)
    meta = _read_sidecar(part)
    done: set[int] = set()
    if (
        part.is_file()
        and meta.get("total") == total
        and meta.get("piece_size") == size
        and meta.get("key") == key
        and part.stat().st_size == total
    ):
        done = {int(i) for i in meta.get("done") or [] if 0 <= int(i) < len(pieces)}
    resumed = sum(end - start + 1 for index, start, end in pieces if index in done)
    workers = max(1, min(connections, len(pieces) - len(done)))
    fields = {
        "downloaded_bytes": int(base_bytes) + resumed,
        "resumed_bytes": resumed,
        "connections": workers,
        "parallel": True,
        "resumable": True,
    }
    if not keep_total:
        fields["total_bytes"] = total
    _set_job(download_id, **fields)
    progress = _Progress(download_id, int(base_bytes) + resumed)
    direct = {"url": probe.get("final_url") or url}
    refresh_lock = asyncio.Lock()
    queue: asyncio.Queue = asyncio.Queue()
    for piece in pieces:
        if piece[0] not in done:
            queue.put_nowait(piece)
    sidecar = {"key": key, "url": url, "total": total, "piece_size": size, "done": sorted(done)}
    _write_sidecar(part, {**sidecar, "updated_at": time.time()})
    last_save = [time.time()]

    fd = os.open(str(part), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if os.fstat(fd).st_size != total:
            os.ftruncate(fd, total)

        async def refresh_direct(stale: str) -> None:
            # Signed CDN links (HF xet / cas-bridge) expire; re-resolve through the origin URL.
            async with refresh_lock:
                if direct["url"] != stale:
                    return
                fresh = await probe_download(client, url)
                direct["url"] = fresh.get("final_url") or url

        async def fetch(piece: tuple[int, int, int]) -> None:
            index, start, end = piece
            pos = start
            attempts = 0
            while pos <= end:
                if cancel.is_set():
                    raise asyncio.CancelledError()
                target = direct["url"]
                try:
                    headers = {"Range": f"bytes={pos}-{end}", "Accept-Encoding": "identity"}
                    async with client.stream("GET", target, headers=headers) as response:
                        if response.status_code in {401, 403, 404, 410} and target != url:
                            await refresh_direct(target)
                            raise httpx.RemoteProtocolError(f"CDN link expired ({response.status_code})")
                        if response.status_code >= 400:
                            raise _http_error(response.status_code, f"Download failed ({response.status_code}).")
                        if response.status_code != 206:
                            raise _RangeLost(f"Server ignored a Range request ({response.status_code}).")
                        async for chunk in response.aiter_bytes(CHUNK):
                            if cancel.is_set():
                                raise asyncio.CancelledError()
                            if not chunk:
                                continue
                            chunk = chunk[: end - pos + 1]
                            os.pwrite(fd, chunk, pos)
                            pos += len(chunk)
                            if not progress.add(len(chunk)):
                                raise asyncio.CancelledError()
                            if pos > end:
                                break
                    if pos <= end:
                        raise httpx.RemoteProtocolError("Connection closed before the piece finished.")
                except (httpx.TransportError, httpx.RemoteProtocolError) as exc:
                    attempts += 1
                    if attempts > PIECE_RETRIES:
                        raise
                    await asyncio.sleep(min(8.0, 0.25 * (2 ** attempts)))
                    continue
            done.add(index)
            now = time.time()
            if now - last_save[0] >= 1.0 or not queue.qsize():
                last_save[0] = now
                _write_sidecar(part, {**sidecar, "done": sorted(done), "updated_at": now})

        async def worker() -> None:
            while True:
                try:
                    piece = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                await fetch(piece)

        tasks = [asyncio.create_task(worker()) for _ in range(workers)]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            _write_sidecar(part, {**sidecar, "done": sorted(done), "updated_at": time.time()})
            raise
        _begin_finishing(download_id)
        await asyncio.to_thread(os.fsync, fd)  # flushing GBs must not block the event loop
    finally:
        os.close(fd)
    with _LOCK:
        current = _JOBS.get(download_id)
        if current:
            current["downloaded_bytes"] = total
    _sidecar(part).unlink(missing_ok=True)


async def _download_single(
    download_id: str,
    client: httpx.AsyncClient,
    url: str,
    probe: dict[str, Any],
    part: Path,
    cancel: asyncio.Event,
    *,
    base_bytes: int = 0,
    keep_total: bool = False,
    finish: bool = True,
) -> None:
    """One connection. Resumes with a Range request after a dropped connection when it can."""
    total = int(probe.get("total") or 0)
    ranges = bool(probe.get("ranges"))
    fields: dict[str, Any] = {"connections": 1, "parallel": False, "resumable": False}
    if total and not keep_total:
        fields["total_bytes"] = total
    if base_bytes:
        fields["downloaded_bytes"] = int(base_bytes)
    _set_job(download_id, **fields)
    progress = _Progress(download_id, int(base_bytes))
    pos = int(base_bytes or 0)
    attempts = 0
    mode = "r+b" if pos and part.is_file() else "wb"
    with open(part, mode) as handle:
        if pos:
            handle.seek(pos)
        while True:
            headers = {"Accept-Encoding": "identity"}
            if pos and ranges:
                headers["Range"] = f"bytes={pos}-"
            try:
                async with client.stream("GET", url, headers=headers) as response:
                    if response.status_code >= 400:
                        raise _http_error(response.status_code, f"Download failed ({response.status_code}).")
                    if pos and response.status_code != 206:
                        raise _RangeLost("Server ignored the resume Range request.")
                    if not pos and not total:
                        total = int(response.headers.get("content-length") or 0)
                        if total:
                            _set_job(download_id, total_bytes=total)
                    async for chunk in response.aiter_bytes(CHUNK):
                        if cancel.is_set():
                            raise asyncio.CancelledError()
                        if not chunk:
                            continue
                        handle.write(chunk)
                        pos += len(chunk)
                        if not progress.add(len(chunk)):
                            raise asyncio.CancelledError()
                        await asyncio.sleep(0)
                if total and pos < total:
                    raise httpx.RemoteProtocolError("Connection closed before the download finished.")
                if finish:
                    _begin_finishing(download_id)
                handle.flush()
                await asyncio.to_thread(os.fsync, handle.fileno())
                return
            except (httpx.TransportError, httpx.RemoteProtocolError):
                attempts += 1
                if not ranges or attempts > PIECE_RETRIES:
                    raise
                handle.flush()
                await asyncio.sleep(min(8.0, 0.25 * (2 ** attempts)))


def _job_key_text(download_id: str) -> str:
    with _LOCK:
        job = _JOBS.get(download_id) or {}
        base = "|".join(job.get("key") or ())
        part = int(job.get("current_part") or 0)
        if job.get("is_split") and part:
            return f"{base}|part:{part}"
        return base



def _inspect_probe_header(header: bytes, *, safetensors: bool, first: bool) -> None:
    if safetensors:
        inspect_safetensors_header(header)
        return
    if first:
        if len(header) < 8:
            raise _http_error(400, INVALID_GGUF_MESSAGE)
        inspect_gguf_header(header, require_full_header=len(header) >= HEADER_PROBE_BYTES)
        return
    if not header or len(header) < 8 or header[:4] != b"GGUF":
        raise _http_error(400, "A later part of this split model does not start with a GGUF header.")
    version = int.from_bytes(header[4:8], "little", signed=False)
    if version not in {1, 2, 3}:
        raise _http_error(400, "A later part of this split model does not start with a GGUF header.")


def _inspect_placed_header(data: bytes, *, safetensors: bool, first: bool) -> None:
    if safetensors:
        inspect_safetensors_header(data)
        return
    if first:
        inspect_gguf_header(data, require_full_header=True)
        return
    _inspect_probe_header(data, safetensors=False, first=False)


async def _transfer_file(
    download_id: str,
    client: httpx.AsyncClient,
    url: str,
    probe: dict[str, Any],
    part: Path,
    connections: int,
    cancel: asyncio.Event,
    *,
    base_bytes: int = 0,
    keep_total: bool = False,
    finish: bool = True,
) -> bool:
    """Download one file into ``part``. Returns True if a .part should be kept for resume."""
    keep_part = False
    if probe.get("ranges") and connections > 1 and int(probe.get("total") or 0) > piece_bytes():
        try:
            await _download_parallel(
                download_id, client, url, probe, part, connections, cancel,
                base_bytes=base_bytes, keep_total=keep_total,
            )
            keep_part = False
        except _RangeLost:
            _set_job(download_id, downloaded_bytes=base_bytes, resumed_bytes=0)
            _sidecar(part).unlink(missing_ok=True)
            await _download_single(
                download_id, client, url, {**probe, "ranges": False}, part, cancel,
                base_bytes=base_bytes, keep_total=keep_total, finish=finish,
            )
        except (httpx.TransportError, httpx.RemoteProtocolError):
            keep_part = True
            raise
    else:
        await _download_single(
            download_id, client, url, probe, part, cancel,
            base_bytes=base_bytes, keep_total=keep_total, finish=finish,
        )
    return keep_part


async def _run_split_download(download_id: str) -> None:
    with _LOCK:
        job = dict(_JOBS.get(download_id) or {})
    if not job:
        return
    cancel: asyncio.Event = job["cancel"]
    specs = list(job.get("split_parts") or [])
    part = Path(job.get("part_path") or "")
    keep_part = False
    try:
        folder = Path(job["target_folder"])
        headers = {"User-Agent": USER_AGENT}
        timeout = httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=None)
        connections = _clamp_connections(job.get("requested_connections") or download_connections())
        limits = httpx.Limits(max_connections=connections + 2, max_keepalive_connections=connections + 2)
        completed = 0
        last_dest = Path(job.get("dest_path") or "")
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers, limits=limits, **_proxy_kwargs(use_proxy=_job_uses_proxy(job))) as client:
            for offset, spec in enumerate(specs):
                index = int(spec.get("index") or offset + 1)
                last = offset == len(specs) - 1
                dest = Path(spec["dest_path"])
                last_dest = dest
                expected = int(spec.get("size_bytes") or 0)
                if dest.is_file() and (not expected or dest.stat().st_size == expected):
                    completed += dest.stat().st_size
                    _set_job(
                        download_id,
                        current_part=index,
                        dest_path=str(dest),
                        downloaded_bytes=completed,
                        message=f"Already have part {index} of {len(specs)}",
                    )
                    continue
                part = Path(spec["part_path"])
                part.parent.mkdir(parents=True, exist_ok=True)
                _set_job(
                    download_id,
                    current_part=index,
                    url=spec["url"],
                    part_path=str(part),
                    dest_path=str(dest),
                    message=f"Downloading part {index} of {len(specs)}",
                    downloaded_bytes=completed,
                )
                adopted = _adopt_resumable_part(
                    folder, tuple(job.get("key") or ()), part, key_text=_job_key_text(download_id)
                )
                if adopted:
                    _set_job(download_id, resumed_pieces=adopted)
                if cancel.is_set():
                    raise asyncio.CancelledError()
                probe = await probe_download(client, spec["url"])
                header = probe.get("header") or b""
                _inspect_probe_header(header, safetensors=False, first=index == 1)
                actual = int(probe.get("total") or 0)
                if actual and expected and actual != expected:
                    # Keep the set total accurate when a HEAD/listing size was off.
                    delta = actual - expected
                    with _LOCK:
                        current = _JOBS.get(download_id)
                        if current:
                            current["total_bytes"] = int(current.get("total_bytes") or 0) + delta
                            spec["size_bytes"] = actual
                keep_part = await _transfer_file(
                    download_id, client, spec["url"], probe, part, connections, cancel,
                    base_bytes=completed, keep_total=True, finish=last,
                )
                if last:
                    _begin_finishing(download_id)
                else:
                    _set_job(download_id, message=f"Finishing part {index} of {len(specs)}…")
                with open(part, "rb") as handle:
                    _inspect_placed_header(handle.read(HEADER_PROBE_BYTES), safetensors=False, first=index == 1)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and expected and dest.is_file() and dest.stat().st_size != (actual or expected):
                    dest.unlink()
                await asyncio.to_thread(_move_into_place, part, dest)
                _cleanup_part(part)
                completed += dest.stat().st_size
                keep_part = False
                _set_job(download_id, downloaded_bytes=completed, part_path="", message="")
        ensure_folder_registered(folder)
        _set_job(
            download_id,
            status="completed",
            dest_path=str(last_dest),
            speed_bps=0,
            avg_bps=0,
            message="",
            downloaded_bytes=completed,
            completed_at=time.time(),
        )
        try:
            await asyncio.to_thread(scan_all_models)
        except Exception:
            pass
    except asyncio.CancelledError:
        if part:
            _cleanup_part(part)
        _set_job(download_id, status="canceled", error="Download canceled.", speed_bps=0)
    except HTTPException as exc:
        if part and not keep_part:
            _cleanup_part(part)
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        _set_job(download_id, status="error", error=detail or INVALID_GGUF_MESSAGE, speed_bps=0, completed_at=time.time())
    except Exception as exc:  # noqa: BLE001
        _note_proxy_failure(exc)
        if keep_part:
            message = f"{exc.__class__.__name__}: {exc}".strip(": ") or "Connection lost."
            _set_job(
                download_id,
                status="error",
                error=f"{message} — start the download again to resume.",
                speed_bps=0,
                resumable=True,
                completed_at=time.time(),
            )
        else:
            if part:
                _cleanup_part(part)
            _set_job(download_id, status="error", error=str(exc) or "Download failed.", speed_bps=0, completed_at=time.time())
    finally:
        _TASKS.pop(download_id, None)


async def _run_download(download_id: str) -> None:
    with _LOCK:
        job = dict(_JOBS.get(download_id) or {})
    if not job:
        return
    if job.get("is_split") and job.get("split_parts"):
        await _run_split_download(download_id)
        return
    await _run_single_download(download_id)


async def _run_single_download(download_id: str) -> None:
    with _LOCK:
        job = dict(_JOBS.get(download_id) or {})
    if not job:
        return
    part = Path(job["part_path"])
    cancel: asyncio.Event = job["cancel"]
    url = job["url"]
    keep_part = False

    async def transfer(proxy: str | None = None) -> None:
        # One attempt. v1.6.2b: ``proxy`` is set only when the automatic proxy fallback retries.
        nonlocal keep_part
        keep_part = False
        resume_at = int(job.get("downloaded_bytes") or 0) if job.get("resume") else 0
        if resume_at and part.is_file():
            resume_at = min(resume_at, part.stat().st_size)
        else:
            resume_at = 0
        _set_job(download_id, downloaded_bytes=resume_at, resumed_bytes=resume_at, resume=False)
        headers = {"User-Agent": USER_AGENT}
        timeout = httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=None)
        connections = _clamp_connections(job.get("requested_connections") or download_connections())
        limits = httpx.Limits(max_connections=connections + 2, max_keepalive_connections=connections + 2)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers, limits=limits,
                                     **_proxy_kwargs(proxy, use_proxy=_job_uses_proxy(job))) as client:
            probe = await probe_download(client, url)
            header = probe.get("header") or b""
            safetensors = job.get("format") == "safetensors"
            if safetensors:
                inspect_safetensors_header(header)
            else:
                if len(header) < 8:
                    raise _http_error(400, INVALID_GGUF_MESSAGE)
                inspect_gguf_header(header, require_full_header=len(header) >= HEADER_PROBE_BYTES)
            total = int(probe.get("total") or 0)
            if job.get("max_bytes") and total > int(job["max_bytes"]):
                raise _http_error(400, f"That file is too large ({formatted_gb(total)}); the limit here is {formatted_gb(int(job['max_bytes']))}.")
            if probe.get("ranges") and connections > 1 and total > piece_bytes():
                try:
                    await _download_parallel(download_id, client, url, probe, part, connections, cancel)
                    keep_part = False
                except _RangeLost:
                    _set_job(download_id, downloaded_bytes=0, resumed_bytes=0)
                    _sidecar(part).unlink(missing_ok=True)
                    await _download_single(download_id, client, url, {**probe, "ranges": False}, part, cancel)
                except (httpx.TransportError, httpx.RemoteProtocolError):
                    keep_part = True  # finished pieces are recorded; a retry resumes them
                    raise
            else:
                if resume_at and not probe.get("ranges"):
                    _set_job(
                        download_id,
                        message="This server does not support resume (HTTP Range). The download restarted from the beginning.",
                        downloaded_bytes=0,
                        resumed_bytes=0,
                    )
                    resume_at = 0
                    part.unlink(missing_ok=True)
                await _download_single(download_id, client, url, probe, part, cancel, base_bytes=resume_at)

    try:
        part.parent.mkdir(parents=True, exist_ok=True)
        if job.get("proxy_fallback") and _job_uses_proxy(job):
            from backend.net_proxy import run_with_fallback

            _, switched = await run_with_fallback(transfer)
            if switched:
                _set_job(download_id, note=switched)
        else:
            await transfer()
        _begin_finishing(download_id)
        with open(part, "rb") as handle:
            if job.get("format") == "safetensors":
                inspect_safetensors_header(handle.read(16))
            else:
                inspect_gguf_header(handle.read(HEADER_PROBE_BYTES), require_full_header=True)
        dest = Path(job["dest_path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(_move_into_place, part, dest)
        _cleanup_part(part)
        on_done = job.get("on_done")
        if on_done:
            try:
                await asyncio.to_thread(on_done, dest)
            except Exception:  # noqa: BLE001 - the file is in place; the info card is best-effort
                pass
        if job.get("kind") != "lora":  # LoRAs live in their own folder, which must not become a model folder
            ensure_folder_registered(Path(job["target_folder"]))
        # v1.5.9a: done as soon as the file is in place; the library rescan runs afterwards in a
        # thread so it neither delays "completed" nor blocks status polling.
        _set_job(download_id, status="completed", dest_path=str(dest), speed_bps=0, avg_bps=0, message="",
                 downloaded_bytes=dest.stat().st_size, completed_at=time.time())
        if job.get("kind") != "lora":
            try:
                from backend.models.scanner import invalidate_library_cache

                invalidate_library_cache()
                await asyncio.to_thread(scan_all_models)
            except Exception:
                pass
    except asyncio.CancelledError:
        paused = bool((_JOBS.get(download_id) or {}).get("pause"))
        if paused:
            size = int((_JOBS.get(download_id) or {}).get("downloaded_bytes") or 0)
            _set_job(download_id, status="paused", message="Paused", speed_bps=0, downloaded_bytes=size, error="")
            _persist_paused()
        else:
            _cleanup_part(part)
            _set_job(download_id, status="canceled", error="Download canceled.", speed_bps=0)
    except HTTPException as exc:
        _cleanup_part(part)
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        _set_job(download_id, status="error", error=detail or INVALID_GGUF_MESSAGE, speed_bps=0, completed_at=time.time())
    except Exception as exc:  # noqa: BLE001
        _note_proxy_failure(exc)
        message = _error_text(exc)
        if keep_part:
            _set_job(download_id, status="error", error=f"{message} — start the download again to resume.", speed_bps=0,
                     resumable=True, completed_at=time.time())
        else:
            _cleanup_part(part)
            _set_job(download_id, status="error", error=message, speed_bps=0, completed_at=time.time())
    finally:
        _TASKS.pop(download_id, None)


def formatted_gb(size: int) -> str:
    return f"{size / 1024 ** 3:.1f} GB"


def _error_text(exc: BaseException) -> str:
    """v1.6.2b: a plain-English error for a failed download. Proxy credentials are never included."""
    from backend.net_proxy import looks_like_proxy_failure, redact

    if looks_like_proxy_failure(exc):
        return f"The download proxy dropped out ({exc.__class__.__name__}). Pick another proxy in Image Generation → LoRAs, or turn it off."
    text = redact(str(exc).strip())
    return text or (f"{exc.__class__.__name__}: connection lost." if isinstance(exc, httpx.TransportError) else "Download failed.")


def _move_into_place(part: Path, dest: Path) -> None:
    try:
        os.replace(str(part), str(dest))
    except OSError:
        import shutil  # different filesystem: copy then remove

        shutil.move(str(part), str(dest))


def _cleanup_part(part: Path) -> None:
    try:
        part.unlink(missing_ok=True)
        _sidecar(part).unlink(missing_ok=True)
        temp_dir = part.parent
        if temp_dir.is_dir() and not any(temp_dir.iterdir()):
            temp_dir.rmdir()
    except OSError:
        pass


async def resolve_source_url(
    repo_id_raw: str, filename: str, source_raw: str = "huggingface", *, suffixes: tuple[str, ...] = GGUF_ONLY
) -> tuple[str, str]:
    """Validate a marketplace file reference and return (download URL, repo_id)."""
    source = str(source_raw or "huggingface").strip() or "huggingface"
    rel_path = sanitize_repo_path(filename, suffixes)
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


def download_key(source: str, repo_id: str, rel_path: str, folder: Path | str) -> tuple[str, ...]:
    """Identity of a download: the same file from the same source into the same folder."""
    src = str(source or "huggingface").strip().lower() or "huggingface"
    if src in {"hf", ""}:
        src = "huggingface"
    return (src, str(repo_id or "").strip().lower(), str(rel_path or "").strip(), str(folder))


def _active_job_for(key: tuple[str, ...]) -> dict[str, Any] | None:
    with _LOCK:
        for job in _JOBS.values():
            if tuple(job.get("key") or ()) == key and job.get("status") in ACTIVE_STATUSES:
                return _public_job(job)
    return None


def _adopt_resumable_part(folder: Path, key: tuple[str, ...], part: Path, key_text: str | None = None) -> int:
    """Move an interrupted download's .part (+ piece map) for the same file onto ``part``."""
    temp_dir = folder / DOWNLOAD_DIR_NAME
    if not temp_dir.is_dir():
        return 0
    key_text = key_text if key_text is not None else "|".join(key)
    with _LOCK:
        owned = {str(job.get("part_path")) for job in _JOBS.values() if job.get("status") in ACTIVE_STATUSES}
    now = time.time()
    adopted = 0
    for sidecar in temp_dir.glob("*.part.json"):
        old_part = sidecar.with_name(sidecar.name[: -len(".json")])
        if str(old_part) in owned:
            continue
        meta = _read_sidecar(old_part)
        stale = now - float(meta.get("updated_at") or 0) > RESUME_MAX_AGE
        if stale or not old_part.is_file():
            _cleanup_part(old_part)
            continue
        if adopted or meta.get("key") != key_text:
            continue
        try:
            os.replace(old_part, part)
            os.replace(sidecar, _sidecar(part))
            adopted = len(meta.get("done") or [])
        except OSError:
            continue
    return adopted


def _swallow(future: asyncio.Future) -> None:
    if not future.cancelled():
        future.exception()



async def _listing_part_index(source: str, repo_id: str) -> dict[str, dict[str, Any]]:
    files: list[dict[str, Any]] = []
    try:
        src = str(source or "huggingface").strip().lower()
        if src in {"huggingface", "hf", ""}:
            from backend.marketplace.huggingface import list_repo_files

            payload = await list_repo_files(repo_id)
            files = list(payload.get("files") or [])
        elif src == "modelscope":
            from backend.marketplace.modelscope import list_modelscope_files

            payload = await list_modelscope_files(repo_id)
            files = list(payload.get("files") or [])
    except Exception:  # noqa: BLE001
        files = []
    by_name: dict[str, dict[str, Any]] = {}
    for item in files:
        for key in (item.get("filename"), item.get("basename")):
            if key:
                by_name[str(key)] = item
        for part in item.get("parts") or []:
            for key in (part.get("filename"), part.get("basename")):
                if key:
                    by_name[str(key)] = part
    return by_name


async def _split_download_specs(body: DownloadStart, rel_path: str, folder: Path, repo_id: str) -> list[dict[str, Any]]:
    from backend.models.shards import expected_rel_paths, parse_split

    parsed = parse_split(rel_path)
    if not parsed:
        return []
    listing = await _listing_part_index(body.source, repo_id)
    specs: list[dict[str, Any]] = []
    for index, rel in enumerate(expected_rel_paths(parsed), start=1):
        item = listing.get(rel) or listing.get(Path(rel).name) or {}
        url = str(item.get("download_url") or "")
        if not url:
            url, _ = await resolve_source_url(body.repo_id, rel, body.source, suffixes=(".gguf",))
        size = int(item.get("size_bytes") or 0)
        if not size:
            size = await _head_size(url)
        basename = Path(rel).name
        dest = _dest_path(folder, repo_id, basename)
        specs.append(
            {
                "index": index,
                "filename": rel,
                "basename": basename,
                "url": url,
                "size_bytes": size,
                "dest_path": str(dest),
            }
        )
    return specs


async def start_download(body: DownloadStart, *, suffixes: tuple[str, ...] = GGUF_ONLY) -> dict[str, Any]:
    rel_path = sanitize_repo_path(body.filename, suffixes)
    from backend.models.shards import parse_split, part_rel_path

    parsed = parse_split(rel_path) if str(rel_path).lower().endswith(".gguf") else None
    if parsed:
        # Always key the job on part 1 so a click on any member starts/resumes the same set.
        rel_path = part_rel_path(parsed["dirname"], parsed["prefix"], 1, parsed["total"])
    folder = resolve_download_folder(body.target_folder)
    key = download_key(body.source, body.repo_id, rel_path, folder)
    existing = _active_job_for(key)
    if existing:
        return {"ok": True, "download": existing, "deduplicated": True}
    pending = _PENDING.get(key)
    if pending is not None and not pending.done():
        result = await asyncio.shield(pending)
        return {**result, "deduplicated": True}
    future: asyncio.Future = asyncio.get_running_loop().create_future()
    future.add_done_callback(_swallow)
    _PENDING[key] = future
    try:
        result = await _start_download(body, rel_path, folder, key)
    except BaseException as exc:
        if not future.done():
            future.set_exception(exc if isinstance(exc, Exception) else HTTPException(status_code=499, detail="Canceled."))
        raise
    else:
        if not future.done():
            future.set_result(result)
        return result
    finally:
        if _PENDING.get(key) is future:
            _PENDING.pop(key, None)


async def _start_download(body: DownloadStart, rel_path: str, folder: Path, key: tuple[str, ...]) -> dict[str, Any]:
    # v1.5.9c: keep the file's own extension. This used the upload check (.gguf only), so every
    # .safetensors component (VAE / CLIP / T5) failed with "Only .gguf model files can be uploaded."
    basename = sanitize_filename(Path(rel_path).name, COMPONENT_SUFFIXES, verb="downloaded")
    file_format = "safetensors" if rel_path.lower().endswith((".safetensors", ".sft")) else "gguf"
    url, repo_id = await resolve_source_url(body.repo_id, rel_path, body.source, suffixes=(Path(rel_path).suffix.lower(),))
    from backend.models.shards import parse_split

    parsed = parse_split(rel_path) if file_format == "gguf" else None
    radar = await _radar_precheck(url, f"{repo_id}/{rel_path}") if file_format == "gguf" else None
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
        if verdict == "ERROR" and not body.override_scan_error:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "radar_scan_error",
                    "message": f"GGUF-Radar could not scan {basename}. Download blocked until you confirm.",
                    "radar": radar,
                },
            )
        if verdict == "ERROR" and body.override_scan_error:
            append_log("WARN", "gguf-radar", "all", f"pre-download check ERROR for {repo_id}/{rel_path} — user confirmed, downloading anyway")
    specs: list[dict[str, Any]] = []
    if parsed:
        specs = await _split_download_specs(body, rel_path, folder, repo_id)
        if len(specs) < 2:
            parsed = None
            specs = []
    if specs:
        dest = Path(specs[0]["dest_path"])
        expected = sum(int(item.get("size_bytes") or 0) for item in specs)
        complete = True
        for item in specs:
            target = Path(item["dest_path"])
            size = int(item.get("size_bytes") or 0)
            if not target.is_file() or (size and target.stat().st_size != size):
                complete = False
                break
        if complete:
            raise _http_error(409, "That split model is already in the destination folder.")
        display_name = parsed["display_basename"] if parsed else basename
        already = 0
        for item in specs:
            target = Path(item["dest_path"])
            if target.is_file():
                try:
                    already += target.stat().st_size
                except OSError:
                    pass
        needed = max(0, (expected or 0) - already) + DISK_HEADROOM
    else:
        dest = _unique_dest(_dest_path(folder, repo_id, basename))
        expected = await _head_size(url)
        display_name = basename
        needed = (expected or 0) + DISK_HEADROOM
    disk = folder_disk(folder)
    if expected and disk["free_bytes"] < needed:
        raise _http_error(507, "Not enough free disk space to download that model.")

    download_id = uuid.uuid4().hex[:12]
    if specs:
        for item in specs:
            item["part_path"] = str(folder / DOWNLOAD_DIR_NAME / f"{download_id}-p{int(item['index']):02d}.part")
        part = Path(specs[0]["part_path"])
        url = specs[0]["url"]
        dest = Path(specs[0]["dest_path"])
        resumed_pieces = 0
    else:
        part = folder / DOWNLOAD_DIR_NAME / f"{download_id}.part"
        resumed_pieces = _adopt_resumable_part(folder, key, part)
    part.parent.mkdir(parents=True, exist_ok=True)
    job = {
        "id": download_id,
        "key": key,
        "source": key[0],
        "repo_id": repo_id,
        "filename": rel_path,
        "basename": display_name,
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
        "requested_connections": body.connections,
        "connections": 1,
        "resumed_pieces": resumed_pieces,
        "acknowledged": False,
        "format": file_format,
        "is_split": bool(specs),
        "part_count": len(specs),
        "current_part": 1 if specs else 0,
        "parts_label": f"{len(specs)} parts" if specs else "",
        "split_parts": specs,
    }
    with _LOCK:
        _JOBS[download_id] = job
    _TASKS[download_id] = asyncio.create_task(_run_download(download_id))
    return {"ok": True, "download": _public_job(job)}


async def start_direct_download(
    *,
    url: str,
    folder: Path,
    dest: Path,
    repo_id: str,
    filename: str,
    source: str,
    kind: str,
    title: str = "",
    expected: int = 0,
    proxy_fallback: bool = False,
    note: str = "",
    on_done: Any = None,
    max_bytes: int = 0,
    connections: int | None = None,
) -> dict[str, Any]:
    """v1.6.2b: run a LoRA / Civitai / Hugging Face .safetensors download as a normal marketplace job,
    so it gets the same progress bar, speed, ETA, Cancel, refresh-proof status and error text as a GGUF.

    The caller has already chosen ``dest`` (a unique file name inside ``folder``) and resolved ``url``
    (for Civitai: the signed CDN link, so no API key is stored in the job).
    """
    key = download_key(source, repo_id, filename, folder)
    existing = _active_job_for(key)
    if existing:
        return {"ok": True, "download": existing, "deduplicated": True}
    folder.mkdir(parents=True, exist_ok=True)
    disk = folder_disk(folder)
    if expected and disk["free_bytes"] < expected + DISK_HEADROOM:
        raise _http_error(507, "Not enough free disk space for that download.")
    download_id = uuid.uuid4().hex[:12]
    part = folder / DOWNLOAD_DIR_NAME / f"{download_id}.part"
    part.parent.mkdir(parents=True, exist_ok=True)
    job = {
        "id": download_id, "key": key, "source": key[0], "repo_id": repo_id, "filename": filename,
        "basename": dest.name, "target_folder": str(folder), "dest_path": str(dest), "part_path": str(part),
        "url": url, "downloaded_bytes": 0, "total_bytes": int(expected or 0), "speed_bps": 0,
        "status": "downloading", "error": "", "started_at": time.time(), "updated_at": time.time(),
        "cancel": asyncio.Event(), "radar": None, "requested_connections": connections, "connections": 1,
        "resumed_pieces": 0, "acknowledged": False, "format": "safetensors", "is_split": False, "part_count": 0,
        "current_part": 0, "parts_label": "", "split_parts": [], "kind": kind, "title": title, "note": note,
        "proxy_fallback": bool(proxy_fallback), "on_done": on_done, "max_bytes": int(max_bytes or 0),
    }
    with _LOCK:
        _JOBS[download_id] = job
    _TASKS[download_id] = asyncio.create_task(_run_download(download_id))
    return {"ok": True, "download": _public_job(job)}


def acknowledge_download(download_id: str) -> dict[str, Any]:
    """v1.5.5: mark a finished download's notification as shown (shared by every device)."""
    with _LOCK:
        job = _JOBS.get(download_id)
        if not job:
            raise _http_error(404, "Download was not found.")
        if job.get("status") in ACTIVE_STATUSES:
            raise _http_error(409, "Download is still running.")
        job["acknowledged"] = True
        job["updated_at"] = time.time()
        return {"ok": True, "download": _public_job(job)}


def _paused_store() -> Path:
    from backend.config import DATA_DIR

    return Path(DATA_DIR) / "downloads-paused.json"


def _persist_paused() -> None:
    rows = []
    with _LOCK:
        for job in _JOBS.values():
            if job.get("status") != "paused":
                continue
            rows.append({
                "id": job.get("id"),
                "repo_id": job.get("repo_id"),
                "filename": job.get("filename"),
                "basename": job.get("basename"),
                "target_folder": job.get("target_folder"),
                "dest_path": job.get("dest_path"),
                "part_path": job.get("part_path"),
                "url": job.get("url"),
                "downloaded_bytes": job.get("downloaded_bytes"),
                "total_bytes": job.get("total_bytes"),
                "source": job.get("source"),
                "format": job.get("format"),
                "key": list(job.get("key") or ()),
            })
    try:
        _paused_store().write_text(json.dumps(rows), encoding="utf-8")
    except OSError:
        pass


def restore_paused_downloads() -> None:
    path = _paused_store()
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(rows, list):
        return
    with _LOCK:
        for row in rows:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            _JOBS[str(row["id"])] = {
                **row,
                "key": tuple(row.get("key") or ()),
                "status": "paused",
                "downloaded_bytes": int(row.get("downloaded_bytes") or 0),
                "speed_bps": 0,
                "error": "",
                "message": "Paused",
                "cancel": asyncio.Event(),
                "resume": True,
                "acknowledged": False,
            }


async def pause_download(download_id: str) -> dict[str, Any]:
    with _LOCK:
        job = _JOBS.get(download_id)
        if not job:
            raise _http_error(404, "Download was not found.")
        if job.get("status") not in ACTIVE_STATUSES:
            raise _http_error(409, "That download is not running.")
        job["pause"] = True
        job["cancel"].set()
    task = _TASKS.get(download_id)
    if task:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    size = int((_JOBS.get(download_id) or {}).get("downloaded_bytes") or 0)
    _set_job(download_id, status="paused", message="Paused", speed_bps=0, downloaded_bytes=size, error="")
    _persist_paused()
    return {"ok": True, "download": get_download(download_id)}


async def resume_download(download_id: str) -> dict[str, Any]:
    with _LOCK:
        job = _JOBS.get(download_id)
        if not job:
            raise _http_error(404, "Download was not found.")
        if job.get("status") != "paused":
            raise _http_error(409, "That download is not paused.")
        job["cancel"] = asyncio.Event()
        job["pause"] = False
        job["resume"] = True
        job["status"] = "downloading"
        job["message"] = ""
    _TASKS[download_id] = asyncio.create_task(_run_download(download_id))
    _persist_paused()
    return {"ok": True, "download": get_download(download_id)}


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
    if current.get("status") in {"downloading", "finalising", "paused"}:
        if current.get("part_path"):
            _cleanup_part(Path(current["part_path"]))
        updated = _set_job(download_id, status="canceled", error="Download canceled.", speed_bps=0)
        current = updated or current
    public = get_download(download_id)
    return {"ok": True, "download": public}


async def shutdown_downloads() -> None:
    ids = list(_TASKS.keys())
    for download_id in ids:
        try:
            await pause_download(download_id)
        except Exception:
            try:
                await cancel_download(download_id)
            except Exception:
                pass
    _persist_paused()
