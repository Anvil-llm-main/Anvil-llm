"""v1.5.7: img2img input handling (no Pillow): decode, validate and size an init image.

v1.8.1c: pick the ``sd-cli`` GPU (most free VRAM, or a saved index) and keep the VAE on
CPU when that card is tight on memory.
v1.8.1d: VAE mode and the free-VRAM cutoff are Image Engine settings (default Auto / 3 GiB).
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

from fastapi import HTTPException

log = logging.getLogger("anvil.image")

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


# --------------------------------------------------------------------------------------------
# v1.8.1c: GPU pin + low-VRAM VAE for sd-cli
# v1.8.1d: cutoff defaults to 3 GiB and is configurable in Image Engine settings
# --------------------------------------------------------------------------------------------
LOW_VRAM_MIB = 3 * 1024  # default: under 3 GiB free → keep the VAE on CPU
_SD_HELP: dict[str, str] = {}
_VAE_OOM_MARKERS = ("vae", "out of memory", "failed during weight preparation")


def list_image_gpus() -> list[dict[str, Any]]:
    """NVIDIA GPUs for the Image Engine dropdown (existing Anvil discovery)."""
    try:
        from backend.engines.stt_device import gpu_list

        return list(gpu_list())
    except Exception:  # noqa: BLE001
        return []


def query_free_vram() -> list[tuple[int, int]]:
    """``[(index, free_mib), ...]`` from nvidia-smi, or ``[]`` when it is missing or fails."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return []
    rows: list[tuple[int, int]] = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            rows.append((int(parts[0]), int(float(parts[1]))))
        except ValueError:
            continue
    return rows


def saved_image_gpu() -> str:
    try:
        from backend.media import settings as media_settings

        value = str(media_settings.get_settings().get("image_gpu") or "auto").strip().lower()
    except Exception:  # noqa: BLE001
        value = "auto"
    if value in {"", "auto"}:
        return "auto"
    if value.isdigit():
        return str(int(value))
    return "auto"


def resolve_image_gpu() -> dict[str, Any]:
    """Target GPU for the next ``sd-cli`` run.

    ``auto`` picks the index with the most free MiB. A saved index is used as-is.
    Falls back to the first detected GPU (or ``None``) when nvidia-smi is missing
    or the host has a single card.
    """
    wanted = saved_image_gpu()
    free_rows = query_free_vram()
    free_map = {index: free for index, free in free_rows}
    gpus = list_image_gpus()
    known = [int(item["index"]) for item in gpus] or [index for index, _ in free_rows]

    index: int | None = None
    if wanted != "auto":
        try:
            index = int(wanted)
        except ValueError:
            index = None
        if index is not None and known and index not in known:
            index = None
    if index is None:
        if free_rows:
            index = max(free_rows, key=lambda row: row[1])[0]
        elif known:
            index = known[0]
        elif wanted != "auto":
            try:
                index = max(0, int(wanted))
            except ValueError:
                index = 0
    free_mib = free_map.get(index) if index is not None else None
    if free_mib is None and index is not None and len(free_rows) == 1 and free_rows[0][0] == index:
        free_mib = free_rows[0][1]
    return {
        "mode": wanted,
        "index": index,
        "free_mib": free_mib,
        "gpus": gpus,
    }


def sd_cli_gpu_env() -> dict[str, str]:
    """``CUDA_VISIBLE_DEVICES`` for one ``sd-cli`` process. Empty on CPU-only hosts."""
    try:
        from backend.engines.image_device import cuda_available, saved_device
    except Exception:  # noqa: BLE001
        saved_device = lambda: ""  # noqa: E731
        cuda_available = lambda: False  # noqa: E731

    if saved_device() == "cpu":
        return {"CUDA_VISIBLE_DEVICES": ""}
    choice = resolve_image_gpu()
    index = choice.get("index")
    if index is None:
        return {}
    if saved_device() == "cuda" or cuda_available() or choice.get("free_mib") is not None or choice.get("gpus"):
        env = {"CUDA_VISIBLE_DEVICES": str(int(index))}
        free = choice.get("free_mib")
        free_text = f"{free} MiB free" if free is not None else "free VRAM unknown"
        log.info("sd-cli GPU %s (%s, mode %s) → CUDA_VISIBLE_DEVICES=%s", index, free_text, choice.get("mode"), index)
        return env
    return {}


def _sd_cli_help(binary: Path | str | None) -> str:
    if not binary:
        return ""
    key = str(binary)
    if key in _SD_HELP:
        return _SD_HELP[key]
    text = ""
    try:
        proc = subprocess.run(
            [key, "--help"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        text = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    except (OSError, subprocess.TimeoutExpired):
        text = ""
    _SD_HELP[key] = text
    return text


def saved_vae_mode() -> str:
    try:
        from backend.media import settings as media_settings

        value = str(media_settings.get_settings().get("image_vae_mode") or "auto").strip().lower()
    except Exception:  # noqa: BLE001
        value = "auto"
    return value if value in {"auto", "gpu", "cpu"} else "auto"


def saved_vae_threshold_mib() -> int:
    try:
        from backend.media import settings as media_settings

        raw = media_settings.get_settings().get("image_vae_cpu_threshold_gb")
        gb = float(LOW_VRAM_MIB / 1024 if raw is None else raw)
    except Exception:  # noqa: BLE001
        gb = LOW_VRAM_MIB / 1024
    gb = max(0.0, min(32.0, gb))
    return int(round(gb * 1024))


CPU_OFFLOAD_SIZES = ("off", "768x768", "1024x1024", "1280x1280", "1536x1536", "2048x2048")


def parse_cpu_offload_size(value: Any) -> str:
    text = str(value or "off").strip().lower()
    return text if text in CPU_OFFLOAD_SIZES else "off"


def size_meets_cpu_offload(width: int, height: int, threshold: Any) -> bool:
    """True when pixel area is at least the selected square threshold."""
    parsed = parse_cpu_offload_size(threshold)
    if parsed == "off":
        return False
    try:
        tw, th = (int(part) for part in parsed.split("x", 1))
    except (TypeError, ValueError):
        return False
    return max(0, int(width or 0)) * max(0, int(height or 0)) >= tw * th


def cpu_vae_already(args: list[str] | None) -> bool:
    """True when ``--vae-on-cpu`` or ``--backend vae=cpu`` is already on the command."""
    items = [str(item) for item in (args or [])]
    if "--vae-on-cpu" in items:
        return True
    for index, item in enumerate(items):
        compact = item.replace(" ", "")
        if item == "--backend" and index + 1 < len(items) and "vae=cpu" in items[index + 1].replace(" ", ""):
            return True
        if compact.startswith("--backend=") and "vae=cpu" in compact:
            return True
        if compact == "vae=cpu":
            return True
    return False


def vae_oom_failure(text: str) -> bool:
    """True when sd-cli output looks like a VAE or CUDA out-of-memory failure."""
    lower = (text or "").lower()
    return any(marker in lower for marker in _VAE_OOM_MARKERS)


def cpu_vae_flag_args(
    binary: Path | str | None,
    extra: list[str] | None,
    *,
    fallback_unknown: bool = False,
) -> list[str]:
    """Flags that put the VAE on CPU. Empty when they are already present."""
    flags = list(extra or [])
    if cpu_vae_already(flags):
        return []
    help_text = _sd_cli_help(binary)
    if "--vae-on-cpu" in help_text:
        return ["--vae-on-cpu"]
    flag_set = set(flags)
    if "--backend" in help_text and "--backend" not in flag_set and not any(
        str(item).startswith("--backend=") for item in flags
    ):
        return ["--backend", "vae=cpu"]
    if fallback_unknown:
        return ["--vae-on-cpu"]
    return []


def low_vram_vae_args(
    binary: Path | str | None,
    extra: list[str],
    free_mib: int | None,
) -> list[str]:
    """CPU-VAE flags from Image Engine settings.

    ``auto`` (default) keeps the VAE on CPU when free VRAM is below the cutoff
    (default 3 GiB). ``cpu`` always uses the CPU VAE. ``gpu`` leaves the VAE on
    the GPU so a later OOM retry can move it. Prefers ``--vae-on-cpu`` when
    ``sd-cli --help`` lists it; newer builds that dropped the alias get
    ``--backend vae=cpu``. Existing ``--diffusion-fa`` / ``--flash-attn`` flags
    are left alone.
    """
    if cpu_vae_already(extra):
        return []
    mode = saved_vae_mode()
    if mode == "gpu":
        return []
    if mode != "cpu":
        threshold = saved_vae_threshold_mib()
        tight = free_mib is not None and int(free_mib) < threshold
        # --offload-to-cpu (FLUX.2 Klein / large models) still needs the VAE on CPU when VRAM is tight.
        if not tight:
            return []
    return cpu_vae_flag_args(binary, extra)
