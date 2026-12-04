"""llama.cpp core update status, GitHub check, staging, and rollback."""

from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import __version__
from backend.config import default_data_dir, get_app_settings
from backend.runner.dev_emulator import is_enabled as emulator_enabled
from backend.runner.manager import running_servers
from backend.system import detect_backend
from backend.updater.platform import detect_host_platform, pick_release_asset

router = APIRouter(prefix="/api/updates", tags=["updates"])
GITHUB_DEFAULT = "https://api.github.com"
REPO = "ggml-org/llama.cpp"
CACHE_NAME = "latest.json"
USER_AGENT = f"Anvil-LLM/{__version__}"


def github_base() -> str:
    return (os.environ.get("LLM_DASH_GITHUB_API") or GITHUB_DEFAULT).rstrip("/")


def core_root() -> Path:
    override = os.environ.get("LLM_DASH_LLAMA_CORE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return default_data_dir() / "llama-core"


def _paths() -> dict[str, Path]:
    root = core_root()
    return {
        "root": root,
        "current": root / "current",
        "previous": root / "previous",
        "staged": root / "staged",
        "cache": root / CACHE_NAME,
    }


def _ensure_root() -> dict[str, Path]:
    paths = _paths()
    paths["root"].mkdir(parents=True, exist_ok=True)
    return paths


def resolve_gpu_backend() -> str:
    settings = get_app_settings()
    chosen = str(settings.get("gpu_backend") or "auto").lower()
    if chosen in {"cuda", "vulkan", "rocm", "hip", "cpu", "metal", "sycl", "openvino"}:
        return "rocm" if chosen == "hip" else chosen
    return str(settings.get("detected_backend") or detect_backend().get("detected_backend") or "cpu")


def host_update_platform(backend: str | None = None) -> dict[str, str]:
    """Detected ``(os, arch, backend)`` used to pick updater / installer assets."""
    return detect_host_platform(backend or resolve_gpu_backend())


def find_llama_server() -> Path | None:
    paths = _paths()
    candidates: list[Path] = []
    current = paths["current"]
    if current.is_dir():
        candidates.extend(current.rglob("llama-server"))
    which = shutil.which("llama-server")
    if which:
        candidates.append(Path(which))
    for item in (Path("/opt/llm-dash/bin/llama-server"), Path("/usr/local/bin/llama-server")):
        candidates.append(item)
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def llama_server_version(path: Path | None = None) -> str | None:
    binary = path or find_llama_server()
    if not binary:
        return None
    import subprocess

    try:
        proc = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = (proc.stdout or proc.stderr or "").strip()
    if not text:
        return None
    first = text.splitlines()[0].strip()
    return first[:200]


def _read_cache() -> dict[str, Any] | None:
    cache = _paths()["cache"]
    if not cache.is_file():
        return None
    try:
        return json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_cache(payload: dict[str, Any]) -> dict[str, Any]:
    paths = _ensure_root()
    paths["cache"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def pick_linux_asset(
    assets: list[dict[str, Any]],
    backend: str,
    arch: str | None = None,
) -> dict[str, Any] | None:
    """Pick a Linux llama.cpp build that strictly matches ``backend`` and CPU arch.

    ``arch`` defaults to this host. Size is never used as a primary key (the
    larger OpenVINO archive used to beat the plain CPU ``ubuntu-x64`` build).
    """
    host = host_update_platform(backend)
    return pick_release_asset(
        assets,
        os_name="linux",
        arch=arch or host["arch"],
        backend=host["backend"],
    )


def pick_host_asset(assets: list[dict[str, Any]], backend: str | None = None) -> dict[str, Any] | None:
    """Pick a llama.cpp release asset for this host's OS, arch and GPU/CPU backend."""
    host = host_update_platform(backend)
    return pick_release_asset(assets, os_name=host["os"], arch=host["arch"], backend=host["backend"])


def summarize_notes(body: str, *, limit: int = 600) -> str:
    text = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[#*_`>]+", "", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _real_llama_running() -> bool:
    return any(item.status == "running" and not item.emulated for item in running_servers())


def _status_payload(cache: dict[str, Any] | None = None) -> dict[str, Any]:
    paths = _ensure_root()
    binary = find_llama_server()
    version = llama_server_version(binary) if binary else None
    emulator = emulator_enabled()
    if binary:
        core_status = "installed"
        core_label = version or str(binary)
    elif emulator:
        core_status = "emulator"
        core_label = "Not installed yet (Emulated mode active)"
    else:
        core_status = "missing"
        core_label = "Not installed"
    cached = cache if cache is not None else _read_cache()
    release = (cached or {}).get("release") if isinstance(cached, dict) else None
    return {
        "app_version": __version__,
        "gpu_backend": resolve_gpu_backend(),
        "detected_backend": detect_backend().get("detected_backend"),
        "llama_server": {
            "status": core_status,
            "label": core_label,
            "path": str(binary) if binary else None,
            "version": version,
        },
        "release": release,
        "last_check": (cached or {}).get("checked_at") if cached else None,
        "backup_available": paths["previous"].exists(),
        "staged_available": any(paths["staged"].glob("*")) if paths["staged"].is_dir() else False,
        "emulator_enabled": emulator,
        "swap_blocked": _real_llama_running(),
    }


@router.get("/status")
def updates_status() -> dict:
    # v1.5.2: one payload for llama.cpp core + Anvil-LLM self-update + schedule + notices.
    from backend.updater.anvil import updates_overview

    return updates_overview()


@router.post("/check")
async def updates_check() -> dict:
    backend = resolve_gpu_backend()
    host = host_update_platform(backend)
    url = f"{github_base()}/repos/{REPO}/releases/latest"
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    from backend.updater.channels import llama_channel

    channel = llama_channel()
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=headers) as client:
            raw, asset = ({}, None)
            if channel == "nightly":
                raw, asset = await _resolve_nightly(client, backend, host=host)
            if not asset:
                response = await client.get(url)
                response.raise_for_status()
                raw = response.json()
                raw, asset = await _resolve_build(client, raw if isinstance(raw, dict) else {}, backend, host=host)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Could not reach GitHub Releases: {exc}") from exc
    release = {
        "tag": raw.get("tag_name") or raw.get("name") or "",
        "stable_tag": raw.get("stable_tag") or "",
        "name": raw.get("name") or raw.get("tag_name") or "",
        "published_at": raw.get("published_at") or "",
        "html_url": raw.get("html_url") or "",
        "notes": summarize_notes(raw.get("body") or ""),
        "asset": None,
        "backend": backend,
        "host": host,
        "channel": channel,
    }
    if asset:
        release["asset"] = {
            "name": asset.get("name"),
            "size": int(asset.get("size") or 0),
            "url": asset.get("browser_download_url") or asset.get("url") or "",
        }
    cached = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "release": release}
    _write_cache(cached)
    return _status_payload(cached)


async def _resolve_build(
    client: httpx.AsyncClient,
    latest: dict[str, Any],
    backend: str,
    host: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return the release that actually carries binaries for this host.

    Stable llama.cpp releases (e.g. ``v1.1.0``) can ship only a ``nightly-tag.txt``
    pointing at the ``bNNNN`` build that holds the platform archives.
    """
    host = host or host_update_platform(backend)

    def _pick(assets: list[dict[str, Any]]) -> dict[str, Any] | None:
        return pick_release_asset(assets, os_name=host["os"], arch=host["arch"], backend=host["backend"])

    assets = list(latest.get("assets") or [])
    asset = _pick(assets)
    if asset:
        return latest, asset
    pointer = next((item for item in assets if str(item.get("name") or "") == "nightly-tag.txt"), None)
    if pointer and pointer.get("browser_download_url"):
        try:
            text = (await client.get(pointer["browser_download_url"])).text.strip()
        except httpx.HTTPError:
            text = ""
        tag = text.split()[0] if text else ""
        if re.fullmatch(r"b\d+", tag):
            response = await client.get(f"{github_base()}/repos/{REPO}/releases/tags/{tag}")
            if response.status_code == 200:
                build = response.json()
                asset = _pick(list(build.get("assets") or []))
                if asset:
                    build = dict(build)
                    build["stable_tag"] = latest.get("tag_name") or ""
                    build["body"] = latest.get("body") or build.get("body") or ""
                    return build, asset
    response = await client.get(f"{github_base()}/repos/{REPO}/releases", params={"per_page": 10})
    if response.status_code == 200:
        for item in response.json() or []:
            asset = _pick(list(item.get("assets") or []))
            if asset:
                return item, asset
    return latest, None


async def _resolve_nightly(
    client: httpx.AsyncClient,
    backend: str,
    host: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """v1.5.6 Nightly channel: the newest ``bNNNN`` build (prerelease) with an asset for this host."""
    host = host or host_update_platform(backend)
    response = await client.get(f"{github_base()}/repos/{REPO}/releases", params={"per_page": 15})
    if response.status_code != 200:
        return {}, None
    for item in response.json() or []:
        if not isinstance(item, dict) or not re.fullmatch(r"b\d+", str(item.get("tag_name") or "")):
            continue
        asset = pick_release_asset(list(item.get("assets") or []), os_name=host["os"], arch=host["arch"], backend=host["backend"])
        if asset:
            return item, asset
    return {}, None


class StageBody(BaseModel):
    url: str | None = Field(default=None, max_length=2000)


def _safe_extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:*") as handle:
            handle.extractall(dest, filter="data")
        return
    shutil.unpack_archive(str(archive), str(dest))


@router.post("/stage")
async def updates_stage(body: StageBody | None = None) -> dict:
    if _real_llama_running():
        raise HTTPException(status_code=409, detail="Stop running llama-server instances before updating the core.")
    cache = _read_cache() or {}
    release = cache.get("release") if isinstance(cache, dict) else None
    asset = (release or {}).get("asset") if isinstance(release, dict) else None
    url = (body.url if body else None) or (asset or {}).get("url")
    if not url or not str(url).startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Check for updates first so a matching OS/arch/backend asset can be selected.")
    paths = _ensure_root()
    if paths["staged"].exists():
        shutil.rmtree(paths["staged"], ignore_errors=True)
    paths["staged"].mkdir(parents=True, exist_ok=True)
    filename = (asset or {}).get("name") or "llama-core.tgz"
    archive = paths["staged"] / Path(str(filename)).name
    headers = {"User-Agent": USER_AGENT, "Accept": "application/octet-stream"}
    try:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True, headers=headers) as client:
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                with open(archive, "wb") as handle:
                    async for chunk in response.aiter_bytes(1024 * 64):
                        handle.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Could not download the llama.cpp asset: {exc}") from exc
    expected = int((asset or {}).get("size") or 0)
    if expected and archive.stat().st_size != expected:
        raise HTTPException(status_code=502, detail="Downloaded llama.cpp archive size did not match the release asset.")
    unpacked = paths["staged"] / "unpacked"
    if unpacked.exists():
        shutil.rmtree(unpacked, ignore_errors=True)
    try:
        _safe_extract(archive, unpacked)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Could not unpack the llama.cpp archive: {exc}") from exc
    if paths["current"].exists():
        if paths["previous"].exists():
            shutil.rmtree(paths["previous"], ignore_errors=True)
        paths["current"].replace(paths["previous"])
    unpacked.replace(paths["current"])
    return _status_payload()


@router.post("/rollback")
def updates_rollback() -> dict:
    if _real_llama_running():
        raise HTTPException(status_code=409, detail="Stop running llama-server instances before rolling back the core.")
    paths = _ensure_root()
    if not paths["previous"].exists():
        raise HTTPException(status_code=400, detail="No previous llama.cpp core backup is available.")
    staged_swap = paths["root"] / "rollback-temp"
    if staged_swap.exists():
        shutil.rmtree(staged_swap, ignore_errors=True)
    if paths["current"].exists():
        paths["current"].replace(staged_swap)
    paths["previous"].replace(paths["current"])
    if staged_swap.exists():
        staged_swap.replace(paths["previous"])
    return _status_payload()
