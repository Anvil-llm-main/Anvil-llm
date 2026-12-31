"""Model folder management, directory browsing, and GGUF scanning."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from backend.config import default_models_dir, get_folders, set_folders

router = APIRouter(prefix="/api/models", tags=["models"])

QUANT_RE = re.compile(
    r"(?:^|[-_\.])((?:IQ|Q)\d[_A-Z0-9]*|BF16|F16|F32|FP16|FP32)(?:[-_\.]|\.gguf$|$)",
    re.IGNORECASE,
)


class FolderCreate(BaseModel):
    path: str
    create_if_missing: bool = False
    recursive: bool = True


class FolderDelete(BaseModel):
    path: str


class FolderPatch(BaseModel):
    path: str
    recursive: bool


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


def _is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def resolve_configured_path(raw: str, *, create_if_missing: bool = False) -> Path:
    if not raw or not str(raw).strip():
        raise _http_error(400, "Folder path is required.")
    path = Path(raw.strip()).expanduser()
    if not path.is_absolute():
        raise _http_error(
            400,
            "Folder path must be an absolute path, for example /opt/llm-dash/models.",
        )
    resolved = path.resolve()
    if not resolved.exists():
        if create_if_missing:
            try:
                resolved.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise _http_error(400, f"Could not create folder: {exc}") from exc
        else:
            raise _http_error(400, f"Folder does not exist: {resolved}")
    if not resolved.is_dir():
        raise _http_error(400, f"Path is not a directory: {resolved}")
    return resolved


def _folder_key(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve()) if Path(path).expanduser().exists() else str(Path(path).expanduser())


def find_configured(path: str) -> dict | None:
    target = str(Path(path.strip()).expanduser())
    target_resolved = _folder_key(target)
    for folder in get_folders():
        current = _folder_key(folder["path"])
        if current == target_resolved or folder["path"] == target:
            return folder
    return None


def parse_quantisation(filename: str) -> str:
    match = QUANT_RE.search(filename)
    if not match:
        return "Unknown"
    return match.group(1).upper().replace("FP16", "F16").replace("FP32", "F32")


def size_human(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            text = f"{size:.2f}".rstrip("0").rstrip(".")
            return f"{text} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def model_id_for(path: Path) -> str:
    canonical = str(path.resolve())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _is_gguf_file(name: str) -> bool:
    lower = name.lower()
    if name.startswith("."):
        return False
    if lower.endswith(".part") or lower.endswith(".gguf.part"):
        return False
    return lower.endswith(".gguf")


def _is_model_file(name: str) -> bool:
    """v1.5.5: GGUF files plus diffusion .safetensors / .ckpt weights."""
    if _is_gguf_file(name):
        return True
    if name.lower().endswith(".basalt") and not name.startswith("."):
        return True  # v1.6.1: Basalt engine packs
    from backend.models.diffusion import is_side_file

    return is_side_file(name)


def iter_model_files(folder: Path, *, recursive: bool):
    """Every model file the Library lists: GGUF (LLMs and diffusion) plus diffusion side files."""
    yield from _iter_files(folder, recursive=recursive, accept=_is_model_file)


def iter_gguf_files(folder: Path, *, recursive: bool):
    yield from _iter_files(folder, recursive=recursive, accept=_is_gguf_file)


def _iter_files(folder: Path, *, recursive: bool, accept):
    if not folder.is_dir():
        return
    if recursive:
        for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
            # v1.6.1: LoRA folders hold add-on weights, not models (Image Generation → LoRAs lists them).
            dirnames[:] = [name for name in dirnames if not name.startswith(".") and name.lower() not in {"lora", "loras"}]
            for name in filenames:
                if accept(name):
                    yield Path(dirpath) / name
    else:
        try:
            entries = list(folder.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_file() and accept(entry.name):
                yield entry


def describe_model(path: Path, configured_folder: str, writable: bool | None = None, *, legacy: bool = False) -> dict | None:
    try:
        resolved = path.resolve()
        stat = resolved.stat()
    except OSError:
        return None
    parent = Path(configured_folder).resolve()
    if not _is_inside(resolved, parent):
        return None
    modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    if writable is None:
        writable = is_folder_writable(parent, probe=False)
    from backend.models.gguf_info import describe_info

    from backend.models.diffusion import annotate as annotate_diffusion, classify as classify_diffusion

    is_gguf = resolved.name.lower().endswith(".gguf")
    try:
        info = describe_info(resolved, size=stat.st_size, mtime=stat.st_mtime) if is_gguf else {}
    except Exception:  # noqa: BLE001
        info = {}
    capabilities = list(info.get("capabilities") or [])
    is_projector = bool(info.get("is_projector"))
    from backend.models.gguf_info import is_draft_file

    draft = bool(is_gguf and is_draft_file(resolved))
    if draft:
        capabilities = ["Draft"]
    diffusion_role = "" if is_projector or draft else classify_diffusion(resolved, info.get("architecture") or "", legacy=legacy)
    if diffusion_role:
        capabilities = []  # LLM badges never apply to image weights
    mmproj_path = ""
    mmproj_candidates: list[str] = []
    if is_gguf and not is_projector and not diffusion_role and not draft:
        from backend.models.gguf_info import find_mmproj, projector_candidates

        mmproj_candidates = [str(item) for item in projector_candidates(resolved)]
        if mmproj_candidates:
            paired = find_mmproj(resolved)
            mmproj_path = str(paired) if paired else ""
            if paired and "Vision" not in capabilities:
                from backend.models.gguf_info import _CAP_ORDER

                capabilities = [tag for tag in _CAP_ORDER if tag in {*capabilities, "Vision"}]
    item = {
        "id": model_id_for(resolved),
        "name": resolved.name[:-5] if resolved.name.lower().endswith(".gguf") else resolved.stem,
        "filename": resolved.name,
        "engine": "basalt" if resolved.suffix.lower() == ".basalt" else "llama.cpp",
        "path": str(resolved),
        "folder": str(parent),
        "size_bytes": stat.st_size,
        "size_human": size_human(stat.st_size),
        "quantisation": parse_quantisation(resolved.name),
        "mtime": stat.st_mtime,
        "modified_at": modified,
        "writable": bool(writable),
        # v1.5.2: LOCAL / NAS pill in the Library (full path stays in the tooltip).
        "location": _model_location(parent),
        # v1.5.3b: Copy to Local is offered only for remote / NAS models.
        "can_copy_to_local": _model_location(parent) in {"NAS", "REMOTE"},
        "info_url": info.get("info_url"),
        "capabilities": capabilities,
        "is_projector": is_projector,
        "draft": draft,
        "role": "draft" if draft else "",
        "mmproj": mmproj_path,
        "mmproj_candidates": mmproj_candidates,
        "architecture": info.get("architecture") or "",
        "expert_count": int(info.get("expert_count") or 0),
        "context_length": int(info.get("context_length") or 0),
        # v1.5.5: RoPE / KV-cache metadata for the context cap, YaRN auto-fill and RAM warning.
        "context_meta": info.get("context_meta") or {},
        "kv_bytes_per_token": int(info.get("kv_bytes_per_token") or 0),
    }
    # v1.5.5: DIFFUSION pill, [D] marker, and which server kind may use this file.
    item = annotate_diffusion(item, diffusion_role, legacy=legacy)
    try:
        from backend.runner.engines.compat import annotate_model

        return annotate_model(item)
    except Exception:  # noqa: BLE001
        item.setdefault("engines", ["llama.cpp"])
        return item


_SCAN_DIRS: dict[str, list[Path]] | None = None
_SCAN_MOUNTS: list | None = None
_LIBRARY_LOCK = threading.Lock()
_LIBRARY_CACHE: list[dict] | None = None
_LIBRARY_INDEX: dict[str, str] = {}
_SCAN_GATE = threading.Lock()
_SCAN_WAIT: threading.Event | None = None
_REFRESHING = False
_LIBRARY_GENERATION = 0
_LIBRARY_STAMP: tuple | None = None
_LIBRARY_CACHED_AT = 0.0
_LIBRARY_CHECKED_AT = 0.0
_LIBRARY_STALE = False
# Default lifetime of a warm library cache. Override with the library_cache_ttl_seconds setting.
LIBRARY_CACHE_TTL_SECONDS = 60


def listed_dir(folder: Path) -> list[Path]:
    """Directory entries, listed once while a library scan is running."""
    if _SCAN_DIRS is None:
        try:
            return list(folder.iterdir())
        except OSError:
            return []
    key = str(folder)
    cached = _SCAN_DIRS.get(key)
    if cached is None:
        try:
            cached = list(folder.iterdir())
        except OSError:
            cached = []
        _SCAN_DIRS[key] = cached
    return cached


def invalidate_library_cache() -> None:
    global _LIBRARY_CACHE, _LIBRARY_INDEX, _LIBRARY_GENERATION, _LIBRARY_STAMP
    global _LIBRARY_CACHED_AT, _LIBRARY_CHECKED_AT, _LIBRARY_STALE
    with _LIBRARY_LOCK:
        _LIBRARY_CACHE = None
        _LIBRARY_INDEX = {}
        _LIBRARY_GENERATION += 1
        _LIBRARY_STAMP = None
        _LIBRARY_CACHED_AT = 0.0
        _LIBRARY_CHECKED_AT = 0.0
        _LIBRARY_STALE = False


def library_cache_ttl() -> float:
    try:
        from backend.config import get_setting

        value = float(get_setting("library_cache_ttl_seconds", str(LIBRARY_CACHE_TTL_SECONDS)) or LIBRARY_CACHE_TTL_SECONDS)
    except (TypeError, ValueError):
        value = float(LIBRARY_CACHE_TTL_SECONDS)
    # The existing suite writes model files and lists them immediately.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return 0.0
    return max(1.0, value)


def effective_capabilities(model_ref: str) -> list[str]:
    """Capabilities for a model id or path, including the per-model override."""
    text = str(model_ref or "").strip()
    if not text:
        return []
    with _LIBRARY_LOCK:
        cached = list(_LIBRARY_CACHE or [])
    match = next(
        (
            item
            for item in cached
            if text in {str(item.get("id") or ""), str(item.get("path") or ""), str(item.get("filename") or ""), str(item.get("name") or "")}
        ),
        None,
    )
    caps: list[str] = []
    model_id = ""
    if match is not None:
        caps = [str(name) for name in (match.get("capabilities") or [])]
        model_id = str(match.get("id") or "")
    else:
        path = Path(text)
        if path.is_file():
            try:
                from backend.models.gguf_info import describe_info

                caps = [str(name) for name in (describe_info(path).get("capabilities") or [])]
                model_id = model_id_for(path)
            except Exception:  # noqa: BLE001
                return []
    if not model_id:
        return caps
    flags = capability_overrides().get(model_id.lower()) or {}
    if flags:
        from backend.models.gguf_info import _CAP_ORDER

        names = set(caps)
        for name, enabled in flags.items():
            if enabled:
                names.add(name)
            else:
                names.discard(name)
        caps = [tag for tag in _CAP_ORDER if tag in names]
    return caps


def library_path_for_id(model_id: str) -> str:
    """Path for a library id, using the cache index. Does not start a scan."""
    with _LIBRARY_LOCK:
        return str(_LIBRARY_INDEX.get(str(model_id or "")) or "")


def _library_stamp() -> tuple:
    """Folder config plus directory mtimes, so a new or removed file is noticed without reading models."""
    rows: list[tuple] = []
    try:
        from backend import config

        rows.append(("data", str(config.DATA_DIR)))
    except Exception:  # noqa: BLE001
        pass
    for folder in get_folders():
        root = Path(str(folder.get("path") or ""))
        rows.append(("folder", str(root), bool(folder.get("recursive", True))))
        if not root.is_dir():
            continue
        for dirpath, dirnames, _filenames in os.walk(root, followlinks=False):
            dirnames[:] = [name for name in dirnames if not name.startswith(".")]
            try:
                rows.append((dirpath, os.stat(dirpath).st_mtime_ns))
            except OSError:
                rows.append((dirpath, 0))
    try:
        from backend.models.diffusion import legacy_dir

        legacy = legacy_dir()
        if legacy.is_dir():
            rows.append(("legacy", str(legacy), legacy.stat().st_mtime_ns))
    except Exception:  # noqa: BLE001
        pass
    return tuple(rows)


def _store_library(models: list[dict], *, stale: bool = False) -> None:
    global _LIBRARY_CACHE, _LIBRARY_INDEX, _LIBRARY_STAMP
    global _LIBRARY_CACHED_AT, _LIBRARY_CHECKED_AT, _LIBRARY_STALE
    stamp = _library_stamp()
    now = time.monotonic()
    with _LIBRARY_LOCK:
        _LIBRARY_CACHE = models
        _LIBRARY_INDEX = {str(item.get("id") or ""): str(item.get("path") or "") for item in models if item.get("id")}
        _LIBRARY_STAMP = stamp
        _LIBRARY_CACHED_AT = now
        _LIBRARY_CHECKED_AT = now
        _LIBRARY_STALE = stale


def _schedule_library_refresh() -> None:
    global _REFRESHING
    with _LIBRARY_LOCK:
        if _REFRESHING:
            return
        _REFRESHING = True

    def run() -> None:
        global _REFRESHING
        try:
            scan_all_models(fresh=True)
        except Exception:  # noqa: BLE001
            pass
        finally:
            with _LIBRARY_LOCK:
                _REFRESHING = False

    threading.Thread(target=run, name="anvil-library-refresh", daemon=True).start()


def cached_library() -> list[dict]:
    """Serve the in-memory library. A folder walk runs at most once per TTL."""
    global _LIBRARY_CHECKED_AT, _LIBRARY_CACHED_AT, _LIBRARY_STALE
    now = time.monotonic()
    ttl = library_cache_ttl()
    with _LIBRARY_LOCK:
        cached = _LIBRARY_CACHE
        cached_at = _LIBRARY_CACHED_AT
        checked_at = _LIBRARY_CHECKED_AT
        stale = _LIBRARY_STALE
    if cached is None:
        return scan_all_models(fresh=True)
    if ttl <= 0:
        stamp = _library_stamp()
        with _LIBRARY_LOCK:
            current = _LIBRARY_CACHE
            same = current is not None and _LIBRARY_STAMP == stamp and not _LIBRARY_STALE
        if same and current is not None:
            return [dict(item) for item in current]
        return scan_all_models(fresh=True)
    if not stale and (now - cached_at) < ttl:
        return [dict(item) for item in cached]
    if stale:
        _schedule_library_refresh()
        return [dict(item) for item in cached]
    if (now - checked_at) < ttl:
        return [dict(item) for item in cached]
    stamp = _library_stamp()
    with _LIBRARY_LOCK:
        _LIBRARY_CHECKED_AT = time.monotonic()
        unchanged = _LIBRARY_CACHE is not None and _LIBRARY_STAMP == stamp and not _LIBRARY_STALE
        if unchanged:
            _LIBRARY_CACHED_AT = _LIBRARY_CHECKED_AT
            cached = _LIBRARY_CACHE
        else:
            _LIBRARY_STALE = True
            cached = _LIBRARY_CACHE
    if unchanged and cached is not None:
        return [dict(item) for item in cached]
    if cached is not None:
        _schedule_library_refresh()
        return [dict(item) for item in cached]
    return scan_all_models(fresh=True)


def _model_location(folder: Path) -> str:
    try:
        from backend.storage.mounts import model_location

        return model_location(folder, _SCAN_MOUNTS)
    except Exception:  # noqa: BLE001
        return "LOCAL"


def _unescape_mount(point: str) -> str:
    return point.encode("utf-8").decode("unicode_escape")


def _is_readonly_mount(path: Path) -> bool:
    resolved = str(path.resolve()) if path.exists() else str(path)
    best = ""
    readonly = False
    try:
        with open("/proc/mounts", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) < 4:
                    continue
                mountpoint = _unescape_mount(parts[1])
                options = parts[3].split(",")
                if resolved == mountpoint or resolved.startswith(mountpoint.rstrip("/") + "/") or mountpoint == "/":
                    if len(mountpoint) >= len(best):
                        best = mountpoint
                        readonly = "ro" in options
    except OSError:
        pass
    if readonly:
        return True
    try:
        flags = os.statvfs(path).f_flag
        if flags & getattr(os, "ST_RDONLY", 1):
            return True
    except OSError:
        pass
    return False


def _can_write_probe(path: Path) -> bool:
    try:
        fd, name = tempfile.mkstemp(prefix=".llm-dash-write-", dir=path)
        os.close(fd)
        Path(name).unlink(missing_ok=True)
        return True
    except OSError:
        return False


def is_folder_writable(path: Path, *, probe: bool = True) -> bool:
    if not path.is_dir():
        return False
    if not os.access(path, os.W_OK | os.X_OK):
        return False
    if _is_readonly_mount(path):
        return False
    if not probe:
        return True
    return _can_write_probe(path)


PROTECTED_DIRECTORY_PATHS = frozenset({
    "/",
    "/bin",
    "/boot",
    "/dev",
    "/etc",
    "/home",
    "/lib",
    "/mnt",
    "/opt",
    "/proc",
    "/root",
    "/run",
    "/sbin",
    "/srv",
    "/sys",
    "/tmp",
    "/usr",
    "/var",
    "/opt/llm-dash",
    "/opt/llm-dash/data",
    "/opt/llm-dash/models",
})

FORBIDDEN_UPLOAD_PREFIXES = (
    "/bin",
    "/boot",
    "/dev",
    "/etc",
    "/lib",
    "/lib32",
    "/lib64",
    "/proc",
    "/root",
    "/run",
    "/sbin",
    "/sys",
)

SAFE_DIR_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._+-]{0,179}$")


def resolve_absolute_dir(raw: str, *, must_exist: bool = True) -> Path:
    if not raw or not str(raw).strip():
        raise _http_error(400, "Folder path is required.")
    path = Path(str(raw).strip()).expanduser()
    if not path.is_absolute():
        raise _http_error(400, "Folder path must be an absolute path.")
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise _http_error(400, f"Cannot resolve path: {exc}") from exc
    if must_exist:
        if not resolved.exists():
            raise _http_error(404, f"Path does not exist: {resolved}")
        if not resolved.is_dir():
            raise _http_error(400, f"Path is not a directory: {resolved}")
    return resolved


def is_protected_directory(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    key = str(resolved)
    if key in PROTECTED_DIRECTORY_PATHS:
        return True
    for item in PROTECTED_DIRECTORY_PATHS:
        candidate = Path(item)
        try:
            if candidate.exists() and candidate.resolve() == resolved:
                return True
        except OSError:
            continue
    return False


def is_forbidden_upload_location(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    key = str(resolved)
    for prefix in FORBIDDEN_UPLOAD_PREFIXES:
        if key == prefix or key.startswith(prefix.rstrip("/") + "/"):
            return True
    if is_protected_directory(resolved):
        default = default_models_dir()
        try:
            if resolved == default.resolve():
                return False
        except OSError:
            if key == str(default):
                return False
        return True
    return False


def sanitize_directory_name(raw: str) -> str:
    if not raw or not str(raw).strip():
        raise _http_error(400, "Folder name is required.")
    text = str(raw).strip()
    if "\x00" in text:
        raise _http_error(400, "Folder name is not allowed.")
    normalized = text.replace(chr(92), "/")
    if "/" in normalized or normalized in {".", ".."} or ".." in normalized:
        raise _http_error(400, "Folder name must not contain a path.")
    if normalized.startswith("."):
        raise _http_error(400, "Folder name must not start with a dot.")
    if not SAFE_DIR_NAME_RE.fullmatch(normalized):
        raise _http_error(400, "Folder name contains characters that are not allowed.")
    return normalized


def folder_disk(path: Path) -> dict:
    try:
        usage = shutil.disk_usage(path)
        return {
            "free_bytes": int(usage.free),
            "total_bytes": int(usage.total),
            "free_human": size_human(usage.free),
        }
    except OSError:
        return {"free_bytes": 0, "total_bytes": 0, "free_human": "0 B"}


def folder_status(entry: dict) -> dict:
    path = Path(entry["path"])
    exists = path.is_dir()
    readable = False
    writable = False
    disk = {"free_bytes": 0, "total_bytes": 0, "free_human": "0 B"}
    if exists:
        readable = os.access(path, os.R_OK) and os.access(path, os.X_OK)
        writable = is_folder_writable(path)
        disk = folder_disk(path)
    count = 0
    if exists and readable:
        count = sum(1 for _ in iter_model_files(path, recursive=bool(entry.get("recursive", True))))
    return {
        "path": str(path.resolve()) if exists else str(path),
        "exists": exists,
        "readable": readable,
        "writable": writable,
        "model_count": count,
        "recursive": bool(entry.get("recursive", True)),
        "free_bytes": disk["free_bytes"],
        "total_bytes": disk["total_bytes"],
        "free_human": disk["free_human"],
        "configured": True,
        "default_upload": False,
    }


def ensure_default_upload_dir() -> Path:
    path = default_models_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def list_folder_payload() -> dict:
    configured = [folder_status(entry) for entry in get_folders()]
    default = ensure_default_upload_dir()
    default_status = folder_status({"path": str(default), "recursive": True})
    default_status["default_upload"] = True
    default_key = str(default)
    already = any(_folder_key(item["path"]) == default_key for item in configured)
    if already:
        for item in configured:
            if _folder_key(item["path"]) == default_key:
                item["default_upload"] = True
    upload_folders = [item for item in configured if item["writable"]]
    if default_status["writable"] and not any(_folder_key(item["path"]) == default_key for item in upload_folders):
        default_status["configured"] = already
        upload_folders.append(default_status)
    return {
        "folders": configured,
        "upload_folders": upload_folders,
        "readonly_folders": [item for item in configured if item["exists"] and not item["writable"]],
    }


def ensure_folder_registered(path: Path) -> None:
    resolved = path.resolve()
    folders = get_folders()
    if any(_folder_key(entry["path"]) == str(resolved) for entry in folders):
        return
    folders.append({"path": str(resolved), "recursive": True})
    set_folders(folders)


def scan_all_models(*, fresh: bool = False) -> list[dict]:
    """Scan the library. Concurrent callers share one scan."""
    global _SCAN_WAIT
    del fresh
    with _LIBRARY_LOCK:
        waiter = _SCAN_WAIT
        mine = waiter is None
        if mine:
            waiter = threading.Event()
            _SCAN_WAIT = waiter
    if not mine and waiter is not None:
        waiter.wait()
        stamp = _library_stamp()
        with _LIBRARY_LOCK:
            cached = _LIBRARY_CACHE
            fresh_cache = cached is not None and _LIBRARY_STAMP == stamp
        if fresh_cache and cached is not None:
            return [dict(item) for item in cached]
    try:
        with _LIBRARY_LOCK:
            generation = _LIBRARY_GENERATION
        stamp_before = _library_stamp()
        models = _scan_all_models()
        stamp_after = _library_stamp()
        with _LIBRARY_LOCK:
            current = _LIBRARY_GENERATION
        if current == generation:
            stale = stamp_before != stamp_after
            _store_library(models, stale=stale)
            if stale:
                _schedule_library_refresh()
        return models
    finally:
        if mine and waiter is not None:
            waiter.set()
            with _LIBRARY_LOCK:
                if _SCAN_WAIT is waiter:
                    _SCAN_WAIT = None


def _scan_all_models() -> list[dict]:
    global _SCAN_DIRS, _SCAN_MOUNTS
    from backend.storage.mounts import read_proc_mounts

    _SCAN_DIRS = {}
    try:
        _SCAN_MOUNTS = read_proc_mounts()
    except Exception:  # noqa: BLE001
        _SCAN_MOUNTS = []
    try:
        return _scan_all_models_body()
    finally:
        _SCAN_DIRS = None
        _SCAN_MOUNTS = None


def _scan_all_models_body() -> list[dict]:
    models: list[dict] = []
    seen: set[str] = set()
    for folder in get_folders():
        root = Path(folder["path"])
        if not root.is_dir():
            continue
        writable = is_folder_writable(root, probe=False)
        from backend.models.shards import apply_split_annotation, select_library_paths

        scanned = list(iter_model_files(root, recursive=bool(folder.get("recursive", True))))
        for file_path in select_library_paths(scanned):
            try:
                item = describe_model(file_path, str(root), writable=writable)
            except Exception:  # noqa: BLE001
                continue
            if item:
                item = apply_split_annotation(item)
            if not item or item["id"] in seen:
                continue
            seen.add(item["id"])
            models.append(item)
    # v1.5.5: still read the old Image Generation model folder (read-only until the user migrates).
    from backend.models.diffusion import legacy_dir, legacy_files

    legacy_root = legacy_dir()
    from backend.models.shards import apply_split_annotation, select_library_paths

    for file_path in select_library_paths(list(legacy_files())):
        try:
            item = describe_model(file_path, str(legacy_root), writable=is_folder_writable(legacy_root, probe=False), legacy=True)
        except Exception:  # noqa: BLE001
            continue
        if item:
            item = apply_split_annotation(item)
        if not item or item["id"] in seen:
            continue
        seen.add(item["id"])
        models.append(item)
    models.sort(key=lambda item: (-float(item.get("mtime") or 0), item["name"].lower()))
    from backend.models.diffusion import annotate_requirements

    annotate_requirements(models)
    try:
        from backend.models.gguf_info import flush_disk_cache

        flush_disk_cache()
    except Exception:  # noqa: BLE001
        pass
    return models


def default_browse_path() -> Path:
    root = Path("/")
    if root.is_dir() and os.access(root, os.R_OK | os.X_OK):
        return root
    mnt = Path("/mnt")
    if mnt.is_dir() and os.access(mnt, os.R_OK | os.X_OK):
        return mnt
    return root


@router.get("/folders")
def list_folders() -> dict:
    return list_folder_payload()


@router.post("/folders")
def add_folder(body: FolderCreate) -> dict:
    resolved = resolve_configured_path(body.path, create_if_missing=body.create_if_missing)
    folders = get_folders()
    if any(_folder_key(entry["path"]) == str(resolved) for entry in folders):
        raise _http_error(409, f"That folder is already configured: {resolved}")
    folders.append({"path": str(resolved), "recursive": body.recursive})
    set_folders(folders)
    invalidate_library_cache()
    return {"folder": folder_status({"path": str(resolved), "recursive": body.recursive}), "models": scan_all_models()}


@router.patch("/folders")
def patch_folder(body: FolderPatch) -> dict:
    folders = get_folders()
    updated = None
    next_folders = []
    for entry in folders:
        if _folder_key(entry["path"]) == _folder_key(body.path) or entry["path"] == body.path.strip():
            entry = {**entry, "recursive": body.recursive}
            updated = entry
        next_folders.append(entry)
    if updated is None:
        raise _http_error(404, f"Folder is not configured: {body.path}")
    set_folders(next_folders)
    invalidate_library_cache()
    return {"folder": folder_status(updated), "models": scan_all_models()}


@router.delete("/folders")
def delete_folder(
    path: str | None = Query(default=None),
    body: FolderDelete | None = None,
) -> dict:
    target = path or (body.path if body else "")
    if not target.strip():
        raise _http_error(400, "Folder path is required.")
    folders = get_folders()
    remaining = [
        entry
        for entry in folders
        if _folder_key(entry["path"]) != _folder_key(target) and entry["path"] != target.strip()
    ]
    if len(remaining) == len(folders):
        raise _http_error(404, f"Folder is not configured: {target}")
    set_folders(remaining)
    invalidate_library_cache()
    return {"folders": [folder_status(entry) for entry in remaining], "models": scan_all_models()}


class BrowseMkdir(BaseModel):
    parent_path: str
    name: str


class BrowseRmdir(BaseModel):
    path: str


@router.get("/browse")
def browse_folders(path: str | None = Query(default=None)) -> dict:
    current = default_browse_path() if not path or not path.strip() else Path(path).expanduser()
    if not current.is_absolute():
        raise _http_error(400, "Browse path must be absolute.")
    current = resolve_absolute_dir(str(current))
    writable = is_folder_writable(current)
    disk = folder_disk(current)

    entries: list[dict] = []
    try:
        names = sorted(os.listdir(current), key=str.lower)
    except OSError:
        names = []
    for name in names:
        if name in {".", ".."}:
            continue
        child = current / name
        try:
            if not child.is_dir():
                continue
            child_path = child.resolve() if child.exists() else child
        except OSError:
            continue
        entries.append({
            "name": name,
            "path": str(child_path),
            "is_dir": True,
            "writable": is_folder_writable(child, probe=False),
            "deletable": writable and not is_protected_directory(child),
        })

    parent = None if current == current.root or current.parent == current else str(current.parent)
    return {
        "current": str(current),
        "parent": parent,
        "entries": entries,
        "writable": writable,
        "free_bytes": disk["free_bytes"],
        "free_human": disk["free_human"],
        "total_bytes": disk["total_bytes"],
    }


@router.post("/browse/mkdir")
def browse_mkdir(body: BrowseMkdir) -> dict:
    parent = resolve_absolute_dir(body.parent_path)
    if not is_folder_writable(parent):
        raise _http_error(403, f"Cannot create a folder on a read-only path: {parent}")
    name = sanitize_directory_name(body.name)
    dest = parent / name
    try:
        if dest.exists() or dest.is_symlink():
            raise _http_error(409, f"That folder already exists: {dest}")
        dest.mkdir(mode=0o755)
    except HTTPException:
        raise
    except OSError as exc:
        raise _http_error(400, f"Could not create folder: {exc}") from exc
    resolved = dest.resolve()
    if resolved.parent != parent.resolve():
        try:
            dest.rmdir()
        except OSError:
            pass
        raise _http_error(400, "Folder name is not allowed.")
    return {"path": str(resolved), "name": resolved.name, "writable": True}


@router.delete("/browse/rmdir")
def browse_rmdir(body: BrowseRmdir) -> dict:
    path = resolve_absolute_dir(body.path)
    if is_protected_directory(path):
        raise _http_error(403, f"Refusing to delete a protected system directory: {path}")
    parent = path.parent
    if not is_folder_writable(parent) or _is_readonly_mount(path):
        raise _http_error(403, f"Cannot delete a folder on a read-only path: {path}")
    try:
        next(path.iterdir())
        nonempty = True
    except StopIteration:
        nonempty = False
    except OSError as exc:
        raise _http_error(400, f"Could not inspect folder: {exc}") from exc
    if nonempty:
        raise _http_error(409, f"Folder is not empty: {path}. Delete its contents first.")
    try:
        path.rmdir()
    except OSError as exc:
        if exc.errno in {errno.ENOTEMPTY, errno.EEXIST}:
            raise _http_error(409, f"Folder is not empty: {path}. Delete its contents first.") from exc
        if exc.errno in {errno.EROFS, errno.EACCES, errno.EPERM}:
            raise _http_error(403, f"Cannot delete a folder on a read-only path: {path}") from exc
        raise _http_error(400, f"Could not delete folder: {exc}") from exc
    return {"deleted": str(path)}



class DeleteBatch(BaseModel):
    ids: list[str]


READONLY_DELETE_MESSAGE = "This model is on a read-only mount and cannot be deleted."


def _configured_root_for(path: Path) -> Path | None:
    for folder in get_folders():
        root = Path(folder["path"])
        if root.is_dir() and _is_inside(path, root) and path != root.resolve():
            return root.resolve()
    return None


def _unlink_model_file(path: Path) -> None:
    from backend.models.shards import local_parts_to_delete

    targets = local_parts_to_delete(path)
    last_exc: OSError | None = None
    deleted = 0
    for target in targets:
        try:
            target.unlink()
            deleted += 1
        except OSError as exc:
            if exc.errno in {errno.EROFS, errno.EACCES, errno.EPERM}:
                raise _http_error(403, READONLY_DELETE_MESSAGE) from exc
            last_exc = exc
    if deleted == 0 and last_exc is not None:
        raise _http_error(400, f"Could not delete model: {last_exc}") from last_exc
    if last_exc is not None:
        raise _http_error(400, f"Could not delete every part of the model: {last_exc}") from last_exc


def resolve_deletable_model(model_id: str, models: list[dict] | None = None) -> dict:
    catalog = models if models is not None else scan_all_models()
    match = next((item for item in catalog if item["id"] == model_id), None)
    if match is None:
        raise _http_error(404, "Model not found in the configured folders.")
    path = Path(match["path"]).resolve()
    root = _configured_root_for(path)
    if root is None:
        raise _http_error(403, "Refusing to delete a file outside the configured model folders.")
    # v1.5.9e: image models and companions (.safetensors) can be deleted too, e.g. an unused T5-XXL fp16.
    if not path.is_file() or not path.name.lower().endswith((".gguf", ".safetensors", ".ckpt", ".sft")):
        raise _http_error(400, "Only .gguf and .safetensors files inside a configured folder can be deleted.")
    if not is_folder_writable(root) or match.get("writable") is False:
        raise _http_error(403, READONLY_DELETE_MESSAGE)
    return {**match, "path": str(path)}


def library_delete_payload(deleted, failed=None) -> dict:
    invalidate_library_cache()
    payload = list_folder_payload()
    models = scan_all_models()
    result = {
        "deleted": deleted,
        "models": models,
        "count": len(models),
        "folders": payload["folders"],
        "upload_folders": payload["upload_folders"],
    }
    if failed is not None:
        result["failed"] = failed
    return result


# --- v1.5.5: favourite models (★), stored in SQLite so every device sees the same set ------
FAVOURITES_KEY = "favourite_models"
MODEL_ID_RE = re.compile(r"^[0-9a-f]{16}$")
MAX_FAVOURITES = 500


class FavouriteBody(BaseModel):
    favourite: bool = True


def favourite_ids() -> list[str]:
    import json

    from backend.config import get_setting

    try:
        raw = json.loads(get_setting(FAVOURITES_KEY, "[]") or "[]")
    except ValueError:
        return []
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip().lower()
        if MODEL_ID_RE.fullmatch(text) and text not in out:
            out.append(text)
    return out[:MAX_FAVOURITES]


def set_favourite(model_id: str, favourite: bool) -> list[str]:
    import json

    from backend.config import set_setting

    text = str(model_id or "").strip().lower()
    if not MODEL_ID_RE.fullmatch(text):
        raise HTTPException(status_code=400, detail="Invalid model id.")
    ids = [item for item in favourite_ids() if item != text]
    if favourite:
        ids.append(text)
    set_setting(FAVOURITES_KEY, json.dumps(ids[-MAX_FAVOURITES:]))
    return ids


CAPABILITY_OVERRIDES_KEY = "model_capability_overrides"


class CapabilityOverrideBody(BaseModel):
    capability: str
    enabled: bool


def capability_overrides() -> dict[str, dict[str, bool]]:
    import json

    from backend.config import get_setting

    try:
        raw = json.loads(get_setting(CAPABILITY_OVERRIDES_KEY, "{}") or "{}")
    except ValueError:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, bool]] = {}
    for model_id, flags in raw.items():
        if not isinstance(flags, dict):
            continue
        cleaned = {str(name): bool(value) for name, value in flags.items() if isinstance(value, bool)}
        if cleaned:
            out[str(model_id).lower()] = cleaned
    return out


def apply_capability_overrides(models: list[dict]) -> list[dict]:
    from backend.models.gguf_info import _CAP_ORDER

    overrides = capability_overrides()
    for item in models:
        flags = overrides.get(str(item.get("id") or "").lower()) or {}
        item["capability_overrides"] = flags
        if not flags:
            continue
        caps = {str(name) for name in (item.get("capabilities") or [])}
        for name, enabled in flags.items():
            if enabled:
                caps.add(name)
            else:
                caps.discard(name)
        item["capabilities"] = [tag for tag in _CAP_ORDER if tag in caps]
    return models


def annotate_favourites(models: list[dict]) -> list[dict]:
    """Mark favourites and list them first (stable: newest-first order is kept within groups)."""
    favs = set(favourite_ids())
    for item in models:
        item["favourite"] = item.get("id") in favs
    apply_capability_overrides(models)
    return sorted(models, key=lambda item: 0 if item.get("favourite") else 1)


@router.get("/diffusion/legacy")
def diffusion_legacy_status() -> dict:
    """v1.5.5: files still in the old image-model folder (offer "Move to main models folder")."""
    from backend.models.diffusion import legacy_status

    return legacy_status()


@router.get("/diffusion/requirements")
def diffusion_requirements(name: str = Query(..., min_length=1, max_length=400), architecture: str = Query(default="", max_length=40)) -> dict:
    """v1.5.5: architecture + required companions for a file name (Marketplace cards), present/missing here."""
    from backend.models.diffusion import classify, describe_requirements

    info = describe_requirements(name, architecture, scan_all_models())
    role = classify(Path(name).name, architecture) if Path(name).suffix.lower() in {".gguf", ".safetensors", ".ckpt", ".sft"} else ""
    info["is_diffusion"] = bool(role) or info["architecture"] != "Unknown"
    info["role"] = role
    return info


@router.post("/diffusion/migrate")
def diffusion_migrate() -> dict:
    """v1.5.5: user-triggered move of the old image-model folder into the main models folder."""
    from backend.models.diffusion import migrate_legacy

    result = migrate_legacy()
    result["models"] = annotate_favourites(scan_all_models())
    return result


@router.get("/favourites")
def list_favourites() -> dict:
    ids = favourite_ids()
    return {"favourites": ids, "count": len(ids)}


@router.put("/{model_id}/capabilities")
def update_capability_override(model_id: str, body: CapabilityOverrideBody) -> dict:
    import json

    from backend.config import set_setting
    from backend.models.gguf_info import LEGACY_CAPABILITY_ALIASES, _CAP_ORDER

    name = LEGACY_CAPABILITY_ALIASES.get(body.capability, body.capability)
    if name not in _CAP_ORDER or name in {"MoE", "Uncensored", "Projector"}:
        raise _http_error(400, "That capability cannot be overridden.")
    overrides = capability_overrides()
    key = str(model_id or "").lower()
    flags = dict(overrides.get(key) or {})
    flags[name] = bool(body.enabled)
    overrides[key] = flags
    set_setting(CAPABILITY_OVERRIDES_KEY, json.dumps(overrides))
    invalidate_library_cache()
    return {"ok": True, "id": key, "capability": name, "enabled": bool(body.enabled), "overrides": flags}


@router.put("/{model_id}/favourite")
def update_favourite(model_id: str, body: FavouriteBody) -> dict:
    ids = set_favourite(model_id, body.favourite)
    return {"ok": True, "id": model_id.lower(), "favourite": body.favourite, "favourites": ids}


@router.get("")
@router.get("/")
def list_models() -> dict:
    from backend.radar.router import annotate_models

    models = annotate_favourites(annotate_models(cached_library()))
    return {"models": models, "count": len(models)}


@router.post("/scan")
def scan_models() -> dict:
    from backend.radar.router import annotate_models

    invalidate_library_cache()
    payload = list_folder_payload()
    models = annotate_favourites(annotate_models(scan_all_models()))
    return {
        "folders": payload["folders"],
        "upload_folders": payload["upload_folders"],
        "readonly_folders": payload["readonly_folders"],
        "models": models,
        "folder_count": len(payload["folders"]),
        "count": len(models),
    }


@router.post("/delete-batch")
def delete_models_batch(body: DeleteBatch) -> dict:
    ids = [str(item).strip() for item in body.ids if str(item).strip()]
    if not ids:
        raise _http_error(400, "At least one model id is required.")
    catalog = scan_all_models()
    deleted: list[str] = []
    failed: list[dict] = []
    seen: set[str] = set()
    for model_id in ids:
        if model_id in seen:
            continue
        seen.add(model_id)
        try:
            match = resolve_deletable_model(model_id, catalog)
            _unlink_model_file(Path(match["path"]))
            deleted.append(match["id"])
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
            failed.append({"id": model_id, "reason": detail})
    payload = library_delete_payload(deleted, failed)
    return payload


@router.delete("/{model_id}")
def delete_model(model_id: str) -> dict:
    match = resolve_deletable_model(model_id)
    _unlink_model_file(Path(match["path"]))
    payload = library_delete_payload(match["id"])
    return payload
