"""v1.5.7: img2img input handling (no Pillow): decode, validate and size an init image."""

from __future__ import annotations

import base64
import binascii
import re
import struct
from typing import Any

from fastapi import HTTPException

MAX_INIT_IMAGE_BYTES = 20 * 1024 * 1024
MAX_SIDE = 3840  # largest generated side (4K presets); init pictures are still fitted to INIT_MAX_SIDE
INIT_MAX_SIDE = 1024
SIZE_MULTIPLE = 64
DEFAULT_STRENGTH = 0.45

# One source of truth for Image Generation size presets (GET /v1/images/sizes
# and the Settings test-box dropdown). Thursday's new sizes only need adding here.
SIZE_PRESETS: list[dict[str, Any]] = [
    {"id": "256x256", "width": 256, "height": 256, "label": "Square 256", "aspect": "1:1", "note": None},
    {"id": "512x512", "width": 512, "height": 512, "label": "Square 512", "aspect": "1:1", "note": None},
    {"id": "768x768", "width": 768, "height": 768, "label": "Square 768", "aspect": "1:1", "note": None},
    {"id": "1024x1024", "width": 1024, "height": 1024, "label": "Square 1024", "aspect": "1:1", "note": None},
    {"id": "1024x1536", "width": 1024, "height": 1536, "label": "Portrait 1024×1536", "aspect": "2:3", "note": None},
    {"id": "1536x1024", "width": 1536, "height": 1024, "label": "Landscape 1536×1024", "aspect": "3:2", "note": None},
    {"id": "1280x1280", "width": 1280, "height": 1280, "label": "Square 1280", "aspect": "1:1", "note": None},
    {"id": "1536x1536", "width": 1536, "height": 1536, "label": "Square 1536", "aspect": "1:1", "note": None},
    {"id": "2048x2048", "width": 2048, "height": 2048, "label": "Square 2048", "aspect": "1:1", "note": "slow on CPU"},
    # v1.6.1: 4K and social media presets. stable-diffusion.cpp works in steps of 64 px, so sizes
    # that aren't a multiple of 64 are generated at the closest size with the same shape
    # ("generated"); crop/scale to the exact "target" if a site insists on it.
    {"id": "3840x2160", "width": 3840, "height": 2176, "label": "4K landscape 3840×2160", "aspect": "16:9",
     "note": "very slow, needs lots of VRAM", "target": "3840x2160", "group": "4K"},
    {"id": "2160x3840", "width": 2176, "height": 3840, "label": "4K portrait 2160×3840", "aspect": "9:16",
     "note": "very slow, needs lots of VRAM", "target": "2160x3840", "group": "4K"},
    {"id": "1080x1080", "width": 1088, "height": 1088, "label": "Instagram / Facebook square 1080×1080", "aspect": "1:1",
     "note": None, "target": "1080x1080", "group": "Social", "platforms": ["Instagram", "Facebook", "X"]},
    {"id": "1080x1350", "width": 1088, "height": 1344, "label": "Instagram portrait 1080×1350", "aspect": "4:5",
     "note": None, "target": "1080x1350", "group": "Social", "platforms": ["Instagram", "Facebook"]},
    {"id": "1080x1920", "width": 1088, "height": 1920, "label": "TikTok / Reels / Stories 1080×1920", "aspect": "9:16",
     "note": None, "target": "1080x1920", "group": "Social", "platforms": ["TikTok", "Instagram", "Facebook"]},
    {"id": "1600x900", "width": 1600, "height": 896, "label": "X (Twitter) post 1600×900", "aspect": "16:9",
     "note": None, "target": "1600x900", "group": "Social", "platforms": ["X"]},
    {"id": "1200x630", "width": 1216, "height": 640, "label": "Facebook / link preview 1200×630", "aspect": "1.91:1",
     "note": None, "target": "1200x630", "group": "Social", "platforms": ["Facebook", "X"]},
]


def default_image_size() -> str:
    """Size used when a client does not send one: the running image server, else 512x512."""
    try:
        from backend.engines.runners import resolve_image_server
        from backend.runner import diffusion

        server = resolve_image_server()
        if server is not None:
            settings = diffusion.settings(server)
            width = int(settings.get("sd_width") or 512)
            height = int(settings.get("sd_height") or 512)
            return f"{width}x{height}"
    except Exception:  # noqa: BLE001
        pass
    return "512x512"


def sizes_payload() -> dict[str, Any]:
    """JSON body for GET /v1/images/sizes (and the dashboard media settings)."""
    return {
        "default": default_image_size(),
        "max_side": MAX_SIDE,
        "multiple_of": SIZE_MULTIPLE,
        "sizes": [dict(item) for item in SIZE_PRESETS],
    }

_DATA_URL_RE = re.compile(r"^data:image/[a-z0-9.+-]+;base64,", re.I)
EDIT_MODEL_RE = re.compile(r"edit|kontext", re.I)
REF_IMAGE_RE = re.compile(r"flux[-_.]?2[-_.]?klein|kontext", re.I)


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


def fit_size(width: int, height: int, max_side: int = INIT_MAX_SIDE) -> tuple[int, int]:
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
    """``--init-img`` (img2img), ``-r`` (FLUX.2 Klein / FLUX.1 Kontext), or ``--ref-image`` (Qwen-Image-Edit)."""
    text = str(mode or "auto").strip().lower()
    if text in {"reference", "ref", "edit"}:
        return "-r" if REF_IMAGE_RE.search(model_name or "") else "--ref-image"
    if text in {"init", "img2img"}:
        return "--init-img"
    if REF_IMAGE_RE.search(model_name or ""):
        return "-r"
    return "--ref-image" if EDIT_MODEL_RE.search(model_name or "") else "--init-img"
