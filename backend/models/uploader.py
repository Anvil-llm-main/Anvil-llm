"""Chunked .gguf model uploads with atomic finalize and disk-space checks."""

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
    _folder_key,
    describe_model,
    ensure_default_upload_dir,
    ensure_folder_registered,
    folder_disk,
    get_folders,
    is_folder_writable,
    list_folder_payload,
    scan_all_models,
)

router = APIRouter(prefix="/api/models/uploads", tags=["uploads"])

CHUNK_SIZE = 8 * 1024 * 1024
DISK_HEADROOM = 8 * 1024 * 1024
STALE_SECONDS = 6 * 60 * 60
UPLOAD_DIR_NAME = ".llm-dash-uploads"
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._+-]+")

_SESSIONS: dict[str, dict[str, Any]] = {}
_LOCK = Lock()


class UploadInit(BaseModel):
    filename: str
    size_bytes: int = Field(ge=1)
    target_folder: str
    overwrite: bool = False


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


def sanitize_filename(raw: str) -> str:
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
    if not dot or suffix.lower() != "gguf":
        raise _http_error(400, "Only .gguf model files can be uploaded.")
    if not stem:
        raise _http_error(400, "Filename is not allowed.")
    safe_stem = SAFE_NAME_RE.sub("_", stem).strip("._")
    if not safe_stem:
        raise _http_error(400, "Filename is not allowed.")
    safe_stem = safe_stem[:180]
    return f"{safe_stem}.gguf"


def _allowed_upload_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    for entry in get_folders():
        path = Path(entry["path"])
        if not path.is_dir():
            continue
        resolved = path.resolve()
        key = str(resolved)
        if key in seen:
            continue
        if is_folder_writable(resolved):
            seen.add(key)
            roots.append(resolved)
    default = ensure_default_upload_dir()
    if is_folder_writable(default) and str(default) not in seen:
        roots.append(default)
    return roots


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
    allowed = {str(item) for item in _allowed_upload_roots()}
    if str(resolved) not in allowed:
        raise _http_error(400, "Destination folder is not an allowed upload target.")
    return resolved


def _session_paths(folder: Path, upload_id: str) -> tuple[Path, Path]:
    temp_dir = folder / UPLOAD_DIR_NAME
    return temp_dir, temp_dir / f"{upload_id}.part"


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
        return _SESSIONS.pop(upload_id, None)


@router.post("/init")
def init_upload(body: UploadInit) -> dict:
    cleanup_stale_uploads()
    filename = sanitize_filename(body.filename)
    folder = resolve_upload_folder(body.target_folder)
    size_bytes = int(body.size_bytes)
    if size_bytes <= 0:
        raise _http_error(400, "File size must be greater than zero.")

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
        with open(part_path, "wb") as handle:
            handle.truncate(0)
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
        "received_bytes": 0,
        "created_at": now,
        "updated_at": now,
        "overwrite": bool(body.overwrite),
    }
    with _LOCK:
        _SESSIONS[upload_id] = session
    return {"upload_id": upload_id, "chunk_size": CHUNK_SIZE, "filename": filename}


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
    if offset > total:
        raise _http_error(400, "Chunk offset is past the end of the file.")
    expected = int(session["received_bytes"])
    if offset != expected:
        raise _http_error(400, f"Expected chunk at offset {expected}.")

    part_path = Path(session["part_path"])
    if not part_path.exists():
        raise _http_error(404, "Upload temporary file is missing.")

    remaining = total - offset
    written = 0
    try:
        # Stream to disk in modest slices so a chunk never sits fully in RAM.
        pieces: list[bytes] = []
        async for piece in request.stream():
            if not piece:
                continue
            written += len(piece)
            if written > remaining:
                raise _http_error(400, "Chunk is larger than the remaining file size.")
            pieces.append(piece)
            if sum(len(item) for item in pieces) >= 1024 * 1024:
                payload = b"".join(pieces)
                await asyncio.to_thread(_append_bytes, part_path, offset + written - len(payload), payload)
                pieces = []
        if pieces:
            payload = b"".join(pieces)
            await asyncio.to_thread(_append_bytes, part_path, offset + written - len(payload), payload)
    except HTTPException:
        raise
    except OSError as exc:
        raise _http_error(500, f"Could not write upload chunk: {exc}") from exc

    if written == 0:
        raise _http_error(400, "Chunk body was empty.")

    received = offset + written
    with _LOCK:
        current = _SESSIONS.get(upload_id)
        if current is None:
            raise _http_error(404, "Upload session was not found.")
        current["received_bytes"] = received
        current["updated_at"] = time.time()
    return {"received_bytes": received, "total_bytes": total}


def _append_bytes(path: Path, offset: int, data: bytes) -> None:
    with open(path, "r+b") as handle:
        handle.seek(offset)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


@router.post("/{upload_id}/complete")
def complete_upload(upload_id: str) -> dict:
    session = _get_session(upload_id)
    part_path = Path(session["part_path"])
    final_path = Path(session["final_path"])
    folder = Path(session["target_folder"])
    expected = int(session["size_bytes"])
    received = int(session["received_bytes"])
    if not part_path.exists():
        raise _http_error(400, "Upload temporary file is missing.")
    try:
        actual = part_path.stat().st_size
    except OSError as exc:
        raise _http_error(500, f"Could not inspect the upload: {exc}") from exc
    if received != expected or actual != expected:
        raise _http_error(
            400,
            f"Upload is incomplete: received {actual} bytes, expected {expected}.",
        )
    if final_path.exists() and not session.get("overwrite"):
        raise HTTPException(
            status_code=409,
            detail=f"A model named {session['filename']} already exists in {folder}.",
        )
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
