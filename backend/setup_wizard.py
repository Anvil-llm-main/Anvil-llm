"""v1.5.2: First-Run Setup Wizard status + Factory Reset (Settings -> Danger Zone).

Factory Reset never deletes anything on /mnt, /media, a network share, or any read-only mount.
Model files are only removed when the user explicitly ticks "Also remove local model files",
and then only regular files physically inside the local writable models folder
(``/opt/llm-dash/models`` on a live install) on the same filesystem as that folder.
"""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import __version__
from backend import config

router = APIRouter(tags=["setup"])

RESET_CONFIRMATION = "RESET"
MODEL_SUFFIXES = (".gguf", ".gguf.part", ".bin", ".safetensors", ".onnx", ".partial")
STARTER_MODELS = [
    {
        "id": "qwen2.5-1.5b",
        "label": "Qwen2.5 1.5B Instruct (Q4_K_M · ~1.1 GB)",
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "min_vram_gb": 0,
        "note": "Tiny and fast — runs on CPU-only machines.",
    },
    {
        "id": "llama-3.2-3b",
        "label": "Llama 3.2 3B Instruct (Q4_K_M · ~2.0 GB)",
        "repo_id": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "filename": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "min_vram_gb": 4,
        "note": "Good everyday chat model for 4 GB+ GPUs.",
    },
    {
        "id": "qwen2.5-7b",
        "label": "Qwen2.5 7B Instruct (Q4_K_M · ~4.7 GB)",
        "repo_id": "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "min_vram_gb": 8,
        "note": "Stronger chat + tools for 8 GB+ GPUs.",
    },
    {
        "id": "nomic-embed",
        "label": "Nomic Embed Text v1.5 (Q8_0 · ~140 MB, embeddings)",
        "repo_id": "nomic-ai/nomic-embed-text-v1.5-GGUF",
        "filename": "nomic-embed-text-v1.5.Q8_0.gguf",
        "min_vram_gb": 0,
        "note": "Powers /v1/embeddings for RAG apps.",
    },
    {
        "id": "qwen4-35b-a3b",
        "label": "Qwen4 35B A3B (Q4_K_M · ~37 GB, MoE)",
        "repo_id": "bartowski/Qwen4-35B-A3B-GGUF",
        "filename": "Qwen4-35B-A3B-Q4_K_M.gguf",
        "min_vram_gb": 24,
        "note": "Large MoE (about 3B active). Needs about 24 GB VRAM; the file is a single GGUF on Hugging Face.",
    },
]


def starter_models_for(vram_gb: float) -> list[dict[str, Any]]:
    """Annotate starters with whether this host's VRAM meets ``min_vram_gb`` (0 always fits)."""
    host = max(0.0, float(vram_gb or 0))
    rows = []
    for item in STARTER_MODELS:
        need = float(item.get("min_vram_gb") or 0)
        rows.append({**item, "fits_vram": need <= 0 or host + 0.05 >= need, "host_vram_gb": round(host, 1)})
    return rows


def setup_completed() -> bool:
    return config._as_bool(config.get_setting(config.SETUP_COMPLETED_KEY, "true"), True)


def _hardware() -> dict[str, Any]:
    from backend.system import list_gpus

    try:
        import psutil

        cores = psutil.cpu_count(logical=False) or psutil.cpu_count() or 0
        threads = psutil.cpu_count() or 0
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except Exception:  # noqa: BLE001
        cores = threads = os.cpu_count() or 0
        ram_gb = 0.0
    cpu_name = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    cpu_name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        gpus = list_gpus()
    except Exception:  # noqa: BLE001
        gpus = {"gpus": [], "detected_backend": "cpu"}
    return {
        "cpu": {"name": cpu_name, "cores": cores, "threads": threads},
        "ram_gb": ram_gb,
        "gpus": gpus.get("gpus") or [],
        "detected_backend": gpus.get("detected_backend") or "cpu",
    }


@router.get("/api/setup/status")
def setup_status() -> dict:
    from backend.auth import has_account
    from backend.servers_store import list_configs

    completed = setup_completed()
    try:
        users = 1 if has_account() else 0
    except Exception:  # noqa: BLE001
        users = 0
    hardware = _hardware()
    vram_gb = sum(int(gpu.get("memory_mb") or 0) for gpu in (hardware.get("gpus") or [])) / 1024
    return {
        "setup_completed": completed,
        # Only a genuinely fresh install auto-opens the wizard.
        # (The dashboard syncs an empty default server card on first load, so only cards that
        # already point at a model count as "configured".)
        "show_wizard": (not completed) and users == 0 and not any(item.get("model") for item in list_configs()),
        "app_version": __version__,
        "default_models_dir": str(config.default_models_dir()),
        "folders": config.get_folders(),
        "has_users": users > 0,
        "login_required": config._as_bool(config.get_setting("login_required", "false"), False),
        "starter_models": starter_models_for(vram_gb),
        "hardware": hardware,
    }


class SetupCompleteBody(BaseModel):
    models_folder: str | None = Field(default=None, max_length=4096)
    gpu_backend: str | None = Field(default=None, max_length=10)
    skipped: bool = False


@router.post("/api/setup/complete")
def complete_setup(body: SetupCompleteBody | None = None) -> dict:
    body = body or SetupCompleteBody()
    if body.models_folder:
        folder = Path(body.models_folder).expanduser()
        if not folder.is_absolute():
            raise HTTPException(status_code=400, detail="Model folder must be an absolute path.")
        if not folder.exists():
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise HTTPException(status_code=400, detail=f"Could not create {folder}: {exc}") from exc
        folders = config.get_folders()
        if not any(item["path"] == str(folder) for item in folders):
            folders.append({"path": str(folder), "recursive": True})
            config.set_folders(folders)
    if body.gpu_backend:
        try:
            config.update_app_settings({"gpu_backend": body.gpu_backend})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    config.set_setting(config.SETUP_COMPLETED_KEY, "true")
    return setup_status()


# --------------------------------------------------------------------------------------------
# Factory Reset
# --------------------------------------------------------------------------------------------
class FactoryResetBody(BaseModel):
    confirm: str = Field(..., max_length=16)
    remove_local_models: bool = False


def _is_protected_model_root(root: Path) -> str | None:
    from backend.storage.mounts import is_network_path, read_proc_mounts
    from backend.models.scanner import _is_readonly_mount

    text = str(root)
    if text in {"/", ""} or text.startswith(("/mnt", "/media")):
        return "is under /mnt or /media"
    if is_network_path(root, read_proc_mounts()):
        return "is on a network share"
    if _is_readonly_mount(root):
        return "is on a read-only mount"
    if not os.access(root, os.W_OK):
        return "is not writable"
    return None


def remove_local_model_files(root: Path | None = None) -> dict[str, Any]:
    """Delete model files from the local writable models folder only (no symlinks, no mounts)."""
    base = (root or config.default_models_dir())
    result: dict[str, Any] = {"root": str(base), "removed": 0, "bytes": 0, "skipped": []}
    if not base.is_dir():
        return result
    if base.is_symlink():
        result["skipped"].append(f"{base} is a symlink")
        return result
    base = base.resolve()
    reason = _is_protected_model_root(base)
    if reason:
        result["skipped"].append(f"{base} {reason}")
        return result
    root_dev = base.stat().st_dev
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        kept_dirs = []
        for name in dirnames:
            child = current / name
            try:
                if child.is_symlink() or child.stat().st_dev != root_dev or os.path.ismount(child):
                    result["skipped"].append(str(child))
                    continue
            except OSError:
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in filenames:
            path = current / name
            if not name.lower().endswith(MODEL_SUFFIXES):
                continue
            try:
                info = path.lstat()
            except OSError:
                continue
            if path.is_symlink() or info.st_dev != root_dev or not path.is_file():
                result["skipped"].append(str(path))
                continue
            resolved = path.resolve()
            if not str(resolved).startswith(str(base) + os.sep):
                result["skipped"].append(str(path))
                continue
            try:
                path.unlink()
                result["removed"] += 1
                result["bytes"] += info.st_size
            except OSError as exc:
                result["skipped"].append(f"{path}: {exc}")
    return result


_RESET_TABLES = ("settings", "folders", "marketplace_sources", "server_configs", "storage_mounts", "sessions", "users", "radar_cache")


async def factory_reset(remove_local_models: bool = False) -> dict[str, Any]:
    from backend.backups import snapshot_db
    from backend.runner import manager
    from backend.storage import mounts

    snapshot = snapshot_db("pre-factory-reset")
    # Stop everything and forget desired_running so nothing auto-restores afterwards.
    for item in manager.list_runtimes():
        try:
            await manager.stop_runtime(item["id"], user=True)
        except Exception:  # noqa: BLE001
            pass
    try:
        mounts.unmount_all_managed()
    except Exception:  # noqa: BLE001
        pass
    creds = config.DATA_DIR / "creds"
    if creds.is_dir() and not creds.is_symlink():
        shutil.rmtree(creds, ignore_errors=True)
    with config.connect() as conn:
        for table in _RESET_TABLES:
            try:
                conn.execute(f"DELETE FROM {table}")
            except Exception:  # noqa: BLE001
                pass
    for name in ("gguf_info_cache.json", "config.json"):
        target = config.DATA_DIR / name
        if target.is_file() and not target.is_symlink():
            target.unlink(missing_ok=True)
    with manager._LOCK:
        manager._RUNTIMES.clear()
    models = remove_local_model_files() if remove_local_models else None
    config.ensure_layout()
    config.set_setting(config.SETUP_COMPLETED_KEY, "false")
    return {
        "ok": True,
        "pre_reset_snapshot": str(snapshot) if snapshot else None,
        "models": models,
        "setup_completed": False,
    }


@router.post("/api/system/factory-reset")
async def factory_reset_endpoint(body: FactoryResetBody) -> dict:
    if body.confirm != RESET_CONFIRMATION:
        raise HTTPException(status_code=400, detail="Type RESET exactly to confirm the factory reset.")
    return await factory_reset(remove_local_models=bool(body.remove_local_models))
