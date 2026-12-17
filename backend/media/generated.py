"""v1.5.7: generated content (images, audio, scripts, files) on disk, with clear + auto-purge.

Everything Anvil-LLM generates for you is kept under ``<data>/generated/<category>/``:

* ``images``  — PNGs from the Image Generation test box and (optionally) ``/v1/images/*``
* ``audio``   — speech from the TTS test box and (optionally) ``/v1/audio/speech``
* ``scripts`` — text such as enhanced prompts or audiobook scripts
* ``files``   — anything else

Each item may carry a ``<name>.json`` sidecar (prompt, model, size …). Auto-purge removes
items older than *max age* and then the oldest items until the folder is under *size limit*.
It runs after every save and once an hour in the background.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import time
from pathlib import Path
from threading import Lock
from typing import Any

from backend import config

CATEGORIES = ("images", "audio", "scripts", "files")
LABELS = {"images": "Images", "audio": "Audio", "scripts": "Scripts", "files": "Files"}
# v1.7.0d: "Video data" = finished videos saved by the comfyui_video plugin. Shown only when its folder exists.
VIDEO_CATEGORY = "videos"
VIDEO_LABEL = "Video data"
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".gif", ".avi", ".m4v"}
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,150}$")
_LOCK = Lock()
PURGE_INTERVAL = 3600.0
_task: asyncio.Task | None = None


def root() -> Path:
    override = os.environ.get("LLM_DASH_GENERATED_DIR")
    return Path(override) if override else config.DATA_DIR / "generated"


def video_dir() -> Path:
    """<DATA_DIR>/plugin_data/comfyui_video/videos (never created by Anvil)."""
    return Path(config.DATA_DIR) / "plugin_data" / "comfyui_video" / "videos"


def videos_available() -> bool:
    try:
        return video_dir().is_dir()
    except OSError:
        return False


def cleanup_categories() -> tuple[str, ...]:
    return CATEGORIES + ((VIDEO_CATEGORY,) if videos_available() else ())


def category_dir(category: str, *, create: bool = True) -> Path:
    if category == VIDEO_CATEGORY:
        return video_dir()
    if category not in CATEGORIES:
        raise ValueError("Unknown category.")
    path = root() / category
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def _slug(text: str, limit: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")
    return slug[:limit].strip("-") or "item"


def save(category: str, data: bytes, *, ext: str, label: str = "", meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write one generated item (+ optional metadata sidecar), then enforce the limits."""
    ext = re.sub(r"[^a-z0-9]", "", str(ext or "bin").lower())[:8] or "bin"
    folder = category_dir(category)
    name = f"{_stamp()}-{_slug(label)}.{ext}"
    path = folder / name
    tmp = folder / f".{name}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, path)
    if meta:
        record = {**meta, "created": time.time(), "file": name}
        (folder / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        purge()
    except Exception:  # noqa: BLE001
        pass
    return {"category": category, "name": name, "path": str(path), "bytes": len(data), "url": f"/api/media/generated/{category}/{name}"}


def save_safely(category: str, data: bytes, **kwargs: Any) -> dict[str, Any] | None:
    """Save without ever failing the request that produced the content (disk full etc.)."""
    try:
        return save(category, data, **kwargs)
    except Exception:  # noqa: BLE001
        return None


def _items(category: str) -> list[dict[str, Any]]:
    """Primary files in a category (sidecars folded into their item), newest first."""
    folder = category_dir(category, create=False)
    if not folder.is_dir():
        return []
    files = [item for item in folder.iterdir() if item.is_file() and not item.name.startswith(".")]
    if category == VIDEO_CATEGORY:
        files = [item for item in files if item.suffix.lower() in VIDEO_EXTS]
    sidecars = {item.name[:-5]: item for item in files if item.name.endswith(".json")}
    names = {item.name for item in files}
    out = []
    for item in files:
        if item.name.endswith(".json") and item.name[:-5] in names:
            continue
        try:
            stat = item.stat()
        except OSError:
            continue
        side = sidecars.get(item.name)
        side_bytes = 0
        if side is not None:
            try:
                side_bytes = side.stat().st_size
            except OSError:
                side = None
        out.append({"category": category, "name": item.name, "path": item, "sidecar": side,
                    "bytes": stat.st_size + side_bytes, "mtime": stat.st_mtime})
    out.sort(key=lambda entry: entry["mtime"], reverse=True)
    return out


def _delete(entry: dict[str, Any]) -> int:
    freed = 0
    for path in (entry["path"], entry.get("sidecar")):
        if path is None:
            continue
        try:
            size = path.stat().st_size
            path.unlink()
            freed += size
        except OSError:
            pass
    return freed


def usage() -> dict[str, Any]:
    from backend.media import settings as media_settings

    cats = {}
    total_bytes = 0
    total_count = 0
    oldest = None
    for category in cleanup_categories():
        items = _items(category)
        size = sum(item["bytes"] for item in items)
        label = VIDEO_LABEL if category == VIDEO_CATEGORY else LABELS[category]
        cats[category] = {"label": label, "count": len(items), "bytes": size}
        total_bytes += size
        total_count += len(items)
        if items:
            first = min(item["mtime"] for item in items)
            oldest = first if oldest is None else min(oldest, first)
    cfg = media_settings.get_settings()
    return {
        "root": str(root()),
        "videos_available": videos_available(),
        "video_root": str(video_dir()),
        "categories": cats,
        "total_bytes": total_bytes,
        "total_count": total_count,
        "oldest": oldest,
        "limit_bytes": cfg["generated_max_mb"] * 1024 * 1024,
        "max_age_days": cfg["generated_max_age_days"],
        "save_generated": cfg["save_generated"],
        "save_api_generated": cfg["save_api_generated"],
    }


def recent(category: str, limit: int = 24) -> list[dict[str, Any]]:
    out = []
    for item in _items(category)[: max(1, min(200, int(limit)))]:
        meta: dict[str, Any] = {}
        if item.get("sidecar") is not None:
            try:
                meta = json.loads(item["sidecar"].read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
        out.append({
            "category": category,
            "name": item["name"],
            "bytes": item["bytes"],
            "mtime": item["mtime"],
            "url": f"/api/media/generated/{category}/{item['name']}",
            "meta": {k: v for k, v in meta.items() if k in {"prompt", "original_prompt", "model", "size", "steps", "seed", "mode", "voice", "source", "strength"}},
        })
    return out


def is_generated_file_name(category: str, name: str) -> bool:
    """True when category/name is a legal generated-file URL (no listing, write, or traversal)."""
    name = str(name or "")
    if category == VIDEO_CATEGORY:
        return (videos_available() and bool(_NAME_RE.match(name)) and not name.endswith(".tmp")
                and Path(name).suffix.lower() in VIDEO_EXTS)
    return category in CATEGORIES and bool(_NAME_RE.match(name)) and not name.endswith(".tmp")


def file_path(category: str, name: str) -> Path | None:
    if not is_generated_file_name(category, name):
        return None
    path = category_dir(category, create=False) / name
    return path if path.is_file() else None


def clear(category: str | None = None) -> dict[str, Any]:
    allowed = cleanup_categories()
    targets = [category] if category else list(allowed)
    for cat in targets:
        if cat not in allowed:
            raise ValueError("Unknown category.")
    removed = 0
    freed = 0
    with _LOCK:
        for cat in targets:
            for item in _items(cat):
                freed += _delete(item)
                removed += 1
    return {"removed": removed, "freed_bytes": freed, "usage": usage()}


def purge(*, now: float | None = None) -> dict[str, Any]:
    """Apply max age, then the size limit (oldest first). Returns what was removed."""
    from backend.media import settings as media_settings

    cfg = media_settings.get_settings()
    now = time.time() if now is None else now
    removed = 0
    freed = 0
    with _LOCK:
        items = [item for cat in cleanup_categories() for item in _items(cat)]
        days = cfg["generated_max_age_days"]
        if days > 0:
            cutoff = now - days * 86400
            keep = []
            for item in items:
                if item["mtime"] < cutoff:
                    freed += _delete(item)
                    removed += 1
                else:
                    keep.append(item)
            items = keep
        limit = cfg["generated_max_mb"] * 1024 * 1024
        if limit > 0:
            total = sum(item["bytes"] for item in items)
            for item in sorted(items, key=lambda entry: entry["mtime"]):
                if total <= limit:
                    break
                total -= item["bytes"]
                freed += _delete(item)
                removed += 1
    return {"removed": removed, "freed_bytes": freed}


async def _loop() -> None:
    while True:
        try:
            await asyncio.get_running_loop().run_in_executor(None, purge)
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(PURGE_INTERVAL)


def start_purge_loop() -> None:
    global _task
    if os.environ.get("LLM_DASH_GENERATED_PURGE", "1") == "0":
        return
    if _task is None or _task.done():
        _task = asyncio.get_running_loop().create_task(_loop())


async def stop_purge_loop() -> None:
    global _task
    if _task is not None and not _task.done():
        _task.cancel()
        try:
            await _task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
    _task = None
