"""v1.5.7: upload your own Piper voices (``.onnx`` + ``.onnx.json``) from TTS settings.

Voices are uploaded in chunks (the nginx front end caps a request at 64 MB and "high" Piper
voices are ~110 MB): ``start`` validates the name and the ``.onnx.json`` config, ``chunk``
writes bytes at an offset into a staging file, ``finish`` checks the ONNX header and size and
moves both files into the TTS models folder. Uploaded voices show up in the Voice list like
any other local voice and can be deleted again.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import HTTPException

from backend.engines import registry, voices

MIN_ONNX_BYTES = 256 * 1024
MAX_ONNX_BYTES = 400 * 1024 * 1024
MAX_CONFIG_BYTES = 2 * 1024 * 1024
MAX_CHUNK_BYTES = 16 * 1024 * 1024
SESSION_TTL = 6 * 3600
STAGING = ".voice-uploads"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,99}$")
_SESSIONS: dict[str, dict[str, Any]] = {}
_LOCK = Lock()
UPLOADED_MARK = ".uploaded"


def voice_name(filename: str) -> str:
    """``en_GB-myvoice-medium.onnx`` → ``en_GB-myvoice-medium`` (validated)."""
    base = Path(str(filename or "")).name.strip()
    if base.lower().endswith(".onnx.json"):
        base = base[:-10]
    elif base.lower().endswith(".onnx"):
        base = base[:-5]
    else:
        raise HTTPException(status_code=400, detail="Choose the voice's .onnx file.")
    base = re.sub(r"\s+", "_", base)
    if not _NAME_RE.match(base):
        raise HTTPException(status_code=400, detail="Use a simple file name: letters, numbers, _ - . + only (e.g. en_GB-myvoice-medium.onnx).")
    return base


def validate_config(text: str | bytes) -> dict[str, Any]:
    """Check a Piper ``.onnx.json``: JSON object with audio.sample_rate and a phoneme_id_map."""
    raw = text.encode("utf-8") if isinstance(text, str) else bytes(text or b"")
    if not raw.strip():
        raise HTTPException(status_code=400, detail="The .onnx.json config is empty — upload the .onnx.json that came with the voice.")
    if len(raw) > MAX_CONFIG_BYTES:
        raise HTTPException(status_code=400, detail="The .onnx.json config is too large (2 MB max).")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise HTTPException(status_code=400, detail="The .onnx.json config is not valid JSON.") from None
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="The .onnx.json config must be a JSON object.")
    audio = data.get("audio")
    rate = audio.get("sample_rate") if isinstance(audio, dict) else None
    if not isinstance(rate, int) or not 8000 <= rate <= 96000:
        raise HTTPException(status_code=400, detail="The .onnx.json config has no valid audio.sample_rate — is this a Piper voice config?")
    phonemes = data.get("phoneme_id_map")
    if not isinstance(phonemes, dict) or not phonemes:
        raise HTTPException(status_code=400, detail="The .onnx.json config has no phoneme_id_map — is this a Piper voice config?")
    speakers = data.get("num_speakers", 1)
    if not isinstance(speakers, int) or speakers < 1:
        raise HTTPException(status_code=400, detail="The .onnx.json config has an invalid num_speakers.")
    return data


def looks_like_onnx(head: bytes) -> bool:
    """ONNX ModelProto starts with field 1 (ir_version, varint): byte 0x08 then a small number."""
    return len(head) >= 4 and head[0] == 0x08 and head[1] < 0x80 and 1 <= head[1] <= 20


def _staging_dir() -> Path:
    path = voices.models_dir() / STAGING
    path.mkdir(parents=True, exist_ok=True)
    return path


def _cleanup_stale() -> None:
    cutoff = time.time() - SESSION_TTL
    with _LOCK:
        for sid in [sid for sid, s in _SESSIONS.items() if s["created"] < cutoff]:
            session = _SESSIONS.pop(sid)
            Path(session["part"]).unlink(missing_ok=True)


def start(filename: str, size: int, config_text: str, *, overwrite: bool = False) -> dict[str, Any]:
    _cleanup_stale()
    name = voice_name(filename)
    if not MIN_ONNX_BYTES <= int(size) <= MAX_ONNX_BYTES:
        raise HTTPException(status_code=400, detail="The .onnx file should be between 256 KB and 400 MB — is this a Piper voice?")
    data = validate_config(config_text)
    dest = voices.models_dir() / f"{name}.onnx"
    if voices.catalog_voice(name):
        raise HTTPException(status_code=409, detail=f"{name} is one of the built-in voices — pick it from the Voice list instead, or rename your file.")
    if dest.exists() and not overwrite:
        raise HTTPException(status_code=409, detail=f"A voice called {name} already exists. Delete it first or tick Replace.")
    sid = secrets.token_hex(8)
    part = _staging_dir() / f"{sid}.part"
    with open(part, "wb") as handle:
        handle.truncate(int(size))
    with _LOCK:
        _SESSIONS[sid] = {"id": sid, "name": name, "size": int(size), "config": data, "part": str(part),
                          "received": 0, "created": time.time(), "overwrite": bool(overwrite)}
    return {"upload_id": sid, "name": name, "chunk_size": 8 * 1024 * 1024, "size": int(size)}


def _session(sid: str) -> dict[str, Any]:
    with _LOCK:
        session = _SESSIONS.get(str(sid))
    if not session:
        raise HTTPException(status_code=404, detail="That upload has expired — start again.")
    return session


def write_chunk(sid: str, offset: int, data: bytes) -> dict[str, Any]:
    session = _session(sid)
    if len(data) > MAX_CHUNK_BYTES:
        raise HTTPException(status_code=413, detail="Chunk too large.")
    if offset < 0 or offset + len(data) > session["size"]:
        raise HTTPException(status_code=400, detail="Chunk is outside the file.")
    if offset == 0 and not looks_like_onnx(data[:16]):
        abort(sid)
        raise HTTPException(status_code=400, detail="That file is not an ONNX model — choose the voice's .onnx file.")
    fd = os.open(session["part"], os.O_WRONLY)
    try:
        os.pwrite(fd, data, offset)
    finally:
        os.close(fd)
    with _LOCK:
        session["received"] += len(data)
    return {"upload_id": sid, "received": session["received"], "size": session["size"]}


def abort(sid: str) -> dict[str, Any]:
    with _LOCK:
        session = _SESSIONS.pop(str(sid), None)
    if session:
        Path(session["part"]).unlink(missing_ok=True)
    return {"aborted": bool(session)}


def finish(sid: str, *, activate: bool = False) -> dict[str, Any]:
    session = _session(sid)
    part = Path(session["part"])
    if session["received"] < session["size"]:
        raise HTTPException(status_code=400, detail="The upload is not complete yet.")
    with open(part, "rb") as handle:
        head = handle.read(16)
    if not looks_like_onnx(head):
        abort(sid)
        raise HTTPException(status_code=400, detail="That file is not an ONNX model — choose the voice's .onnx file.")
    folder = voices.models_dir()
    name = session["name"]
    dest = folder / f"{name}.onnx"
    config_dest = folder / f"{name}.onnx.json"
    if dest.exists() and not session["overwrite"]:
        abort(sid)
        raise HTTPException(status_code=409, detail=f"A voice called {name} already exists.")
    tmp_cfg = folder / f".{name}.onnx.json.tmp"
    tmp_cfg.write_text(json.dumps(session["config"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_cfg, config_dest)
    shutil.move(str(part), str(dest))
    (folder / f"{name}.onnx{UPLOADED_MARK}").write_text(str(int(time.time())), encoding="utf-8")
    voices._sanitize_piper_config(config_dest)
    with _LOCK:
        _SESSIONS.pop(sid, None)
    result: dict[str, Any] = {"ok": True, "voice_id": name, "model_path": str(dest), "message": f"{name} uploaded."}
    if activate:
        voices._activate(dest)
        result["message"] = f"{name} uploaded and is now the active voice."
    return {**result, **voices.voices_payload()}


def delete_voice(voice_id: str) -> dict[str, Any]:
    item = voices.resolve_voice(voice_id)
    if item is None or not item.get("local"):
        raise HTTPException(status_code=400, detail="Only your own uploaded or local voices can be deleted here.")
    path = Path(str(item["model_path"]))
    if path.parent.resolve() != voices.models_dir().resolve():
        raise HTTPException(status_code=400, detail="That voice lives outside the TTS models folder; delete it by hand.")
    was_active = bool(item.get("active"))
    for target in (path, Path(str(path) + ".json"), Path(str(path) + UPLOADED_MARK)):
        target.unlink(missing_ok=True)
    if was_active:
        registry.set_config("tts", {"model": ""})
    return {"ok": True, "deleted": item["id"], "was_active": was_active, **voices.voices_payload()}


def is_uploaded(path: str | Path) -> bool:
    return Path(str(path) + UPLOADED_MARK).is_file()
