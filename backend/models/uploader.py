"""Chunked .gguf / .safetensors model uploads with atomic finalize and disk-space checks."""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.config import default_models_dir
from backend.models.scanner import (
    describe_model,
    ensure_folder_registered,
    folder_disk,
    get_folders,
    is_folder_writable,
    is_forbidden_upload_location,
    list_folder_payload,
    scan_all_models,
)

router = APIRouter(prefix="/api/models/uploads", tags=["uploads"])

CHUNK_SIZE = 32 * 1024 * 1024
CONCURRENCY = 4
WRITE_BUFFER = 4 * 1024 * 1024
DISK_HEADROOM = 32 * 1024 * 1024
STALE_SECONDS = 6 * 60 * 60
UPLOAD_DIR_NAME = ".llm-dash-uploads"
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._+-]+")
GGUF_MAGIC = b"GGUF"
GGUF_VERSIONS = {1, 2, 3}
GGUF_MIN_SIZE = 24
INVALID_GGUF_MESSAGE = "Invalid GGUF file: header does not match GGUF format."
INVALID_SAFETENSORS_MESSAGE = "Invalid .safetensors file: header does not match the safetensors format."
GGUF_ONLY = (".gguf",)
# v1.5.9c: image models and diffusion components (VAE / text encoders) are often .safetensors.
UPLOAD_SUFFIXES = (".gguf", ".safetensors")
SAFETENSORS_MIN_SIZE = 10

_SESSIONS: dict[str, dict[str, Any]] = {}
_LOCK = Lock()


class UploadInit(BaseModel):
    filename: str
    size_bytes: int = Field(ge=1)
    target_folder: str
    overwrite: bool = False


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


def inspect_gguf_header(data: bytes, *, require_full_header: bool = False) -> None:
    needed = GGUF_MIN_SIZE if require_full_header else 8
    if not data or len(data) < needed:
        raise _http_error(400, INVALID_GGUF_MESSAGE)
    if data[:4] != GGUF_MAGIC:
        raise _http_error(400, INVALID_GGUF_MESSAGE)
    version = int.from_bytes(data[4:8], "little", signed=False)
    if version not in GGUF_VERSIONS:
        raise _http_error(400, INVALID_GGUF_MESSAGE)
    if len(data) >= GGUF_MIN_SIZE:
        tensor_count = int.from_bytes(data[8:16], "little", signed=False)
        kv_count = int.from_bytes(data[16:24], "little", signed=False)
        if tensor_count > 10_000_000 or kv_count > 10_000_000:
            raise _http_error(400, INVALID_GGUF_MESSAGE)


def inspect_safetensors_header(data: bytes) -> None:
    """A .safetensors file starts with a little-endian u64 JSON-header length, then '{'."""
    if len(data) < 9:
        raise _http_error(400, INVALID_SAFETENSORS_MESSAGE)
    length = int.from_bytes(data[:8], "little")
    if not (2 <= length <= 100 * 1024 * 1024) or data[8:9] != b"{":
        raise _http_error(400, INVALID_SAFETENSORS_MESSAGE)


def is_safetensors_name(name: str) -> bool:
    return str(name).lower().endswith(".safetensors")


def inspect_upload_prefix(filename: str, data: bytes, *, full: bool) -> None:
    """Check the first bytes of an upload against the format its file name claims."""
    if is_safetensors_name(filename):
        inspect_safetensors_header(data)
    else:
        inspect_gguf_header(data, require_full_header=full)


def _read_part_prefix(session: dict[str, Any], length: int = GGUF_MIN_SIZE) -> bytes:
    fd = session.get("fd")
    if fd is not None:
        try:
            return os.pread(fd, length, 0)
        except OSError:
            pass
    path = Path(session["part_path"])
    with open(path, "rb") as handle:
        return handle.read(length)


def abort_upload_session(upload_id: str) -> None:
    session = _drop_session(upload_id)
    if not session:
        return
    part_path = Path(session["part_path"])
    try:
        part_path.unlink(missing_ok=True)
        temp_dir = part_path.parent
        if temp_dir.is_dir() and not any(temp_dir.iterdir()):
            temp_dir.rmdir()
    except OSError:
        pass


def only_suffixes_message(suffixes: tuple[str, ...], verb: str) -> str:
    """'Only .gguf model files can be uploaded.' / 'Only .gguf and .safetensors files can be downloaded.'"""
    names = list(suffixes)
    if tuple(names) == GGUF_ONLY:
        return f"Only .gguf model files can be {verb}."
    listed = ", ".join(names[:-1]) + f" and {names[-1]}" if len(names) > 1 else names[0]
    return f"Only {listed} files can be {verb}."


def sanitize_filename(raw: str, suffixes: tuple[str, ...] = GGUF_ONLY, *, verb: str = "uploaded") -> str:
    if not raw or not str(raw).strip():
        raise _http_error(400, "Filename is required.")
    text = str(raw).strip()
    if "\x00" in text:
        raise _http_error(400, "Filename is not allowed.")
    normalized = text.replace(chr(92), "/")
    if normalized.startswith("/") or normalized.endswith("/"):
        raise _http_error(400, "Filename must not contain a path.")
    parts = Path(normalized).parts
    if len(parts) != 1 or parts[0] in {".", ".."} or ".." in parts:
        raise _http_error(400, "Filename must not contain a path.")
    name = parts[0].strip()
    if not name or name.startswith("."):
        raise _http_error(400, "Filename must not start with a dot.")
    stem, dot, suffix = name.rpartition(".")
    if not dot or f".{suffix.lower()}" not in tuple(item.lower() for item in suffixes):
        raise _http_error(400, only_suffixes_message(suffixes, verb))
    if not stem:
        raise _http_error(400, "Filename is not allowed.")
    safe_stem = SAFE_NAME_RE.sub("_", stem).strip("._")
    if not safe_stem:
        raise _http_error(400, "Filename is not allowed.")
    safe_stem = safe_stem[:180]
    return f"{safe_stem}.{suffix.lower()}"


def resolve_upload_folder(raw: str) -> Path:
    if not raw or not str(raw).strip():
        raise _http_error(400, "Destination folder is required.")
    path = Path(raw.strip()).expanduser()
    if not path.is_absolute():
        raise _http_error(400, "Destination folder must be an absolute path.")
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise _http_error(400, f"Could not resolve destination folder: {exc}") from exc
    if not resolved.is_dir():
        raise _http_error(400, f"Destination folder does not exist: {resolved}")
    if not is_folder_writable(resolved):
        raise _http_error(400, f"Destination folder is read-only: {resolved}")
    if is_forbidden_upload_location(resolved):
        raise _http_error(403, f"Destination folder is a protected system directory: {resolved}")
    return resolved


def _session_paths(folder: Path, upload_id: str) -> tuple[Path, Path]:
    temp_dir = folder / UPLOAD_DIR_NAME
    return temp_dir, temp_dir / f"{upload_id}.part"


def _close_fd(session: dict[str, Any]) -> None:
    fd = session.pop("fd", None)
    if fd is None:
        return
    try:
        os.close(fd)
    except OSError:
        pass


def _prepare_part_file(path: Path, size: int) -> int:
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if hasattr(os, "posix_fallocate") and size > 0:
            try:
                os.posix_fallocate(fd, 0, size)
            except OSError:
                os.ftruncate(fd, size)
        else:
            os.ftruncate(fd, size)
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    return fd


def _pwrite_fd(fd: int, offset: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    length = len(data)
    while written < length:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError("pwrite wrote zero bytes")
        written += n


def _merge_ranges(ranges: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    items = [*ranges, (start, end)]
    items.sort()
    merged: list[list[int]] = []
    for start_pos, end_pos in items:
        if end_pos <= start_pos:
            continue
        if not merged or start_pos > merged[-1][1]:
            merged.append([start_pos, end_pos])
        else:
            merged[-1][1] = max(merged[-1][1], end_pos)
    return [(start_pos, end_pos) for start_pos, end_pos in merged]


def _range_bytes(ranges: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in ranges)


def _ranges_complete(ranges: list[tuple[int, int]], size: int) -> bool:
    return bool(ranges) and len(ranges) == 1 and ranges[0][0] == 0 and ranges[0][1] == size


def cleanup_stale_uploads(max_age: int = STALE_SECONDS) -> int:
    removed = 0
    now = time.time()
    roots: list[Path] = []
    for entry in get_folders():
        path = Path(entry["path"])
        if path.is_dir():
            roots.append(path.resolve())
    default = default_models_dir()
    if default.is_dir():
        roots.append(default.resolve())
    seen: set[str] = set()
    unique_roots = []
    for root in roots:
        key = str(root)
        if key not in seen:
            seen.add(key)
            unique_roots.append(root)

    stale_ids: list[str] = []
    with _LOCK:
        for upload_id, session in _SESSIONS.items():
            updated = float(session.get("updated_at") or session.get("created_at") or 0)
            if now - updated >= max_age:
                stale_ids.append(upload_id)
        for upload_id in stale_ids:
            session = _SESSIONS.pop(upload_id, None)
            if not session:
                continue
            _close_fd(session)
            part = Path(session["part_path"])
            try:
                part.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass

    for root in unique_roots:
        temp_dir = root / UPLOAD_DIR_NAME
        if not temp_dir.is_dir():
            continue
        try:
            entries = list(temp_dir.iterdir())
        except OSError:
            continue
        for item in entries:
            if not item.is_file() or item.suffix != ".part":
                continue
            try:
                age = now - item.stat().st_mtime
            except OSError:
                continue
            if age < max_age:
                continue
            try:
                item.unlink()
                removed += 1
            except OSError:
                pass
        try:
            if temp_dir.is_dir() and not any(temp_dir.iterdir()):
                temp_dir.rmdir()
        except OSError:
            pass
    return removed


def _get_session(upload_id: str) -> dict[str, Any]:
    with _LOCK:
        session = _SESSIONS.get(upload_id)
        if not session:
            raise _http_error(404, "Upload session was not found.")
        return session


def _drop_session(upload_id: str) -> dict[str, Any] | None:
    with _LOCK:
        session = _SESSIONS.pop(upload_id, None)
    if session:
        _close_fd(session)
    return session


@router.post("/init")
def init_upload(body: UploadInit) -> dict:
    cleanup_stale_uploads()
    filename = sanitize_filename(body.filename, UPLOAD_SUFFIXES)
    folder = resolve_upload_folder(body.target_folder)
    size_bytes = int(body.size_bytes)
    if is_safetensors_name(filename):
        if size_bytes < SAFETENSORS_MIN_SIZE:
            raise _http_error(400, INVALID_SAFETENSORS_MESSAGE)
    elif size_bytes < GGUF_MIN_SIZE:
        raise _http_error(400, INVALID_GGUF_MESSAGE)

    disk = folder_disk(folder)
    if disk["free_bytes"] < size_bytes + DISK_HEADROOM:
        raise HTTPException(
            status_code=507,
            detail=(
                "Not enough free space in the destination folder. "
                f"Need {size_bytes} bytes plus headroom, "
                f"{disk['free_bytes']} bytes available."
            ),
        )

    final_path = folder / filename
    if final_path.exists() and not body.overwrite:
        raise HTTPException(
            status_code=409,
            detail=f"A model named {filename} already exists in {folder}.",
        )

    upload_id = uuid.uuid4().hex
    temp_dir, part_path = _session_paths(folder, upload_id)
    try:
        temp_dir.mkdir(mode=0o700, exist_ok=True)
        fd = _prepare_part_file(part_path, size_bytes)
    except OSError as exc:
        raise _http_error(500, f"Could not create upload temporary file: {exc}") from exc

    now = time.time()
    session = {
        "upload_id": upload_id,
        "filename": filename,
        "size_bytes": size_bytes,
        "target_folder": str(folder),
        "final_path": str(final_path),
        "part_path": str(part_path),
        "chunk_size": CHUNK_SIZE,
        "concurrency": CONCURRENCY,
        "received_bytes": 0,
        "received_ranges": [],
        "fd": fd,
        "created_at": now,
        "updated_at": now,
        "overwrite": bool(body.overwrite),
    }
    with _LOCK:
        _SESSIONS[upload_id] = session
    return {
        "upload_id": upload_id,
        "chunk_size": CHUNK_SIZE,
        "concurrency": CONCURRENCY,
        "filename": filename,
    }


@router.put("/{upload_id}/chunk")
async def upload_chunk(
    upload_id: str,
    request: Request,
    offset: int | None = Query(default=None, ge=0),
    index: int | None = Query(default=None, ge=0),
) -> dict:
    session = _get_session(upload_id)
    chunk_size = int(session["chunk_size"])
    total = int(session["size_bytes"])
    if offset is None:
        if index is None:
            raise _http_error(400, "Chunk offset or index is required.")
        offset = index * chunk_size
    if offset >= total:
        raise _http_error(400, "Chunk offset is past the end of the file.")

    fd = session.get("fd")
    part_path = Path(session["part_path"])
    if fd is None or not part_path.exists():
        raise _http_error(404, "Upload temporary file is missing.")

    remaining = total - offset
    written = 0
    pending = bytearray()
    try:
        async for piece in request.stream():
            if not piece:
                continue
            if written + len(pending) + len(piece) > remaining:
                raise _http_error(400, "Chunk is larger than the remaining file size.")
            pending.extend(piece)
            if len(pending) >= WRITE_BUFFER:
                data = bytes(pending)
                await asyncio.to_thread(_pwrite_fd, fd, offset + written, data)
                written += len(data)
                pending.clear()
        if pending:
            data = bytes(pending)
            await asyncio.to_thread(_pwrite_fd, fd, offset + written, data)
            written += len(data)
            pending.clear()
    except HTTPException:
        raise
    except OSError as exc:
        raise _http_error(500, f"Could not write upload chunk: {exc}") from exc

    if written == 0:
        raise _http_error(400, "Chunk body was empty.")

    if offset == 0:
        try:
            prefix = _read_part_prefix(session, GGUF_MIN_SIZE if written >= GGUF_MIN_SIZE else max(written, 8))
            inspect_upload_prefix(session["filename"], prefix, full=written >= GGUF_MIN_SIZE)
        except HTTPException:
            abort_upload_session(upload_id)
            raise

    with _LOCK:
        current = _SESSIONS.get(upload_id)
        if current is None:
            raise _http_error(404, "Upload session was not found.")
        current["received_ranges"] = _merge_ranges(current.get("received_ranges") or [], offset, offset + written)
        current["received_bytes"] = _range_bytes(current["received_ranges"])
        current["updated_at"] = time.time()
        received = int(current["received_bytes"])
    return {"received_bytes": received, "total_bytes": total, "written_bytes": written}


@router.post("/{upload_id}/complete")
def complete_upload(upload_id: str) -> dict:
    session = _get_session(upload_id)
    part_path = Path(session["part_path"])
    final_path = Path(session["final_path"])
    folder = Path(session["target_folder"])
    expected = int(session["size_bytes"])
    ranges = list(session.get("received_ranges") or [])
    received = _range_bytes(ranges)
    if not part_path.exists():
        raise _http_error(400, "Upload temporary file is missing.")
    if not _ranges_complete(ranges, expected) or received != expected:
        raise _http_error(
            400,
            f"Upload is incomplete: received {received} bytes, expected {expected}.",
        )
    try:
        inspect_upload_prefix(session["filename"], _read_part_prefix(session, GGUF_MIN_SIZE), full=True)
    except HTTPException:
        abort_upload_session(upload_id)
        raise
    if final_path.exists() and not session.get("overwrite"):
        raise HTTPException(
            status_code=409,
            detail=f"A model named {session['filename']} already exists in {folder}.",
        )
    fd = session.get("fd")
    if fd is not None:
        try:
            os.fsync(fd)
        except OSError:
            pass
    _close_fd(session)
    try:
        os.replace(part_path, final_path)
    except OSError as exc:
        raise _http_error(500, f"Could not finalize the upload: {exc}") from exc

    temp_dir = part_path.parent
    try:
        if temp_dir.is_dir() and not any(temp_dir.iterdir()):
            temp_dir.rmdir()
    except OSError:
        pass

    _drop_session(upload_id)
    ensure_folder_registered(folder)
    from backend.models.scanner import invalidate_library_cache

    invalidate_library_cache()
    models = scan_all_models()
    model = next((item for item in models if item["path"] == str(final_path.resolve())), None)
    if model is None:
        model = describe_model(final_path, str(folder))
    payload = list_folder_payload()
    return {
        "ok": True,
        "model": model,
        "models": models,
        "folders": payload["folders"],
        "upload_folders": payload["upload_folders"],
    }


@router.delete("/{upload_id}")
def cancel_upload(upload_id: str) -> dict:
    session = _drop_session(upload_id)
    if session is None:
        raise _http_error(404, "Upload session was not found.")
    part_path = Path(session["part_path"])
    try:
        part_path.unlink(missing_ok=True)
        temp_dir = part_path.parent
        if temp_dir.is_dir() and not any(temp_dir.iterdir()):
            temp_dir.rmdir()
    except OSError as exc:
        raise _http_error(500, f"Could not remove the upload temporary file: {exc}") from exc
    return {"ok": True, "cancelled": True, "upload_id": upload_id}
