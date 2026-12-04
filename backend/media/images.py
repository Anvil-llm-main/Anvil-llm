"""v1.5.7: img2img input handling (no Pillow): decode, validate and size an init image."""

from __future__ import annotations

import base64
import binascii
import re
import struct
from typing import Any

from fastapi import HTTPException

MAX_INIT_IMAGE_BYTES = 20 * 1024 * 1024
MAX_SIDE = 1024
DEFAULT_STRENGTH = 0.75
_DATA_URL_RE = re.compile(r"^data:image/[a-z0-9.+-]+;base64,", re.I)
EDIT_MODEL_RE = re.compile(r"edit|kontext", re.I)


def sniff(data: bytes) -> str:
    """Return png / jpeg / webp / bmp, or "" for anything else."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:2] == b"BM":
        return "bmp"
    return ""


def dimensions(data: bytes) -> tuple[int, int] | None:
    """Width/height from the image header (PNG, JPEG, WebP, BMP)."""
    kind = sniff(data)
    try:
        if kind == "png" and len(data) >= 24:
            return struct.unpack(">II", data[16:24])
        if kind == "bmp" and len(data) >= 26:
            w, h = struct.unpack("<ii", data[18:26])
            return abs(w), abs(h)
        if kind == "webp" and len(data) >= 30:
            chunk = data[12:16]
            if chunk == b"VP8X":
                w = int.from_bytes(data[24:27], "little") + 1
                h = int.from_bytes(data[27:30], "little") + 1
                return w, h
            if chunk == b"VP8 ":
                w, h = struct.unpack("<HH", data[26:30])
                return w & 0x3FFF, h & 0x3FFF
            if chunk == b"VP8L":
                bits = int.from_bytes(data[21:25], "little")
                return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if kind == "jpeg":
            pos = 2
            while pos + 9 < len(data):
                if data[pos] != 0xFF:
                    pos += 1
                    continue
                marker = data[pos + 1]
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    pos += 2
                    continue
                length = struct.unpack(">H", data[pos + 2:pos + 4])[0]
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    h, w = struct.unpack(">HH", data[pos + 5:pos + 9])
                    return w, h
                pos += 2 + length
    except (struct.error, ValueError):
        return None
    return None


def decode(value: Any) -> bytes:
    """Bytes from raw bytes, a ``data:image/...;base64,`` URL or plain base64."""
    if isinstance(value, (bytes, bytearray)):
        data = bytes(value)
    else:
        text = _DATA_URL_RE.sub("", str(value or "").strip())
        if not text:
            raise HTTPException(status_code=400, detail="The init image is empty.")
        if len(text) > MAX_INIT_IMAGE_BYTES * 4 // 3 + 16:
            raise HTTPException(status_code=413, detail="The init image is too large (20 MB max).")
        try:
            data = base64.b64decode(text, validate=False)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail="The init image is not valid base64.") from None
    if len(data) > MAX_INIT_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="The init image is too large (20 MB max).")
    if not sniff(data):
        raise HTTPException(status_code=400, detail="The init image must be a PNG, JPEG, WebP or BMP file.")
    return data


def fit_size(width: int, height: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """Scale to at most ``max_side`` on the long edge, keep the aspect, round to 64 px."""
    if width <= 0 or height <= 0:
        return 512, 512
    scale = min(1.0, max_side / float(max(width, height)))
    w = max(64, int(round(width * scale / 64.0)) * 64)
    h = max(64, int(round(height * scale / 64.0)) * 64)
    return w, h


def parse_strength(value: Any) -> float:
    if value in (None, ""):
        return DEFAULT_STRENGTH
    try:
        strength = float(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="strength must be a number between 0 and 1.") from None
    if not 0.0 <= strength <= 1.0:
        raise HTTPException(status_code=400, detail="strength must be between 0 and 1.")
    return strength


def image_flag(mode: Any, model_name: str) -> str:
    """``--init-img`` (img2img) or ``--ref-image`` (edit models such as Qwen-Image-Edit / Kontext)."""
    text = str(mode or "auto").strip().lower()
    if text in {"reference", "ref", "edit"}:
        return "--ref-image"
    if text in {"init", "img2img"}:
        return "--init-img"
    return "--ref-image" if EDIT_MODEL_RE.search(model_name or "") else "--init-img"
