"""llama.cpp core update status, GitHub check, staging, and rollback."""

from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import logging
import zipfile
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
from backend.updater import platform as _platform
from backend.updater.platform import detect_host_platform, pick_release_asset

router = APIRouter(prefix="/api/updates", tags=["updates"])
GITHUB_DEFAULT = "https://api.github.com"
REPO = "ggml-org/llama.cpp"
CACHE_NAME = "latest.json"
USER_AGENT = f"Anvil-LLM/{__version__}"
log = logging.getLogger("anvil-llm.updater")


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


def list_test_llama_builds() -> list[dict[str, str]]:
    """Extra llama-server binaries under ``llama-core/test-*``, labelled by folder name."""
    root = core_root()
    found: list[dict[str, str]] = []
    if not root.is_dir():
        return found
    for folder in sorted(root.glob("test-*")):
        if not folder.is_dir():
            continue
        binary = folder / "llama-server"
        if not binary.is_file():
            binary = next((path for path in folder.rglob("llama-server") if path.is_file()), None)
        if binary is None or not os.access(binary, os.X_OK):
            continue
        label = "Test llama (mmproj vram-swap)" if folder.name == "test-mmproj-vram-swap" else f"Test llama ({folder.name})"
        found.append({"id": folder.name, "label": label, "path": str(binary)})
    return found


def find_test_llama_server(choice: str) -> Path | None:
    wanted = str(choice or "").strip().lower()
    if not wanted.startswith("test-"):
        return None
    for item in list_test_llama_builds():
        if item["id"] == wanted:
            path = Path(item["path"])
            return path if path.is_file() and os.access(path, os.X_OK) else None
    return None


def find_llama_server(prefer: str | None = None) -> Path | None:
    """Locate llama-server. ``prefer`` is ``cpu``, ``gpu`` or ``auto``.

    v1.6.2m keeps a CPU build and a GPU build side by side (``llama-server.cpu`` and
    ``llama-server.cuda`` / ``.vulkan`` / ``.rocm``). Auto uses the GPU build when it
    is present and this host has a GPU, otherwise the CPU build.
    """
    paths = _paths()
    named = _named_binaries(paths["current"])
    choice = (prefer or "auto").lower()
    if choice == "cpu" and named.get("cpu"):
        return named["cpu"]
    if choice in {"gpu", "cuda", "vulkan", "rocm"} and named.get("gpu"):
        return named["gpu"]
    if choice == "auto":
        try:
            from backend.system import detect_backend

            gpu = str(detect_backend().get("detected_backend") or "cpu") != "cpu"
        except Exception:  # noqa: BLE001
            gpu = False
        if gpu and named.get("gpu"):
            return named["gpu"]
        if named.get("cpu"):
            return named["cpu"]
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
        if path.is_file() and os.access(path, os.X_OK) and path.name == "llama-server":
            return path
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def _named_binaries(current: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not current.is_dir():
        return found
    for path in current.rglob("llama-server*"):
        if not path.is_file() or not os.access(path, os.X_OK):
            continue
        name = path.name.lower()
        if name.endswith(".cpu") or name == "llama-server.cpu":
            found.setdefault("cpu", path)
        elif any(name.endswith(suffix) for suffix in (".cuda", ".vulkan", ".rocm", ".gpu")):
            found.setdefault("gpu", path)
    return found


def publish_side_by_side(binary: Path, kind: str) -> Path | None:
    """Copy ``binary`` to ``llama-server.<kind>`` beside it so both builds can stay installed."""
    if kind not in {"cpu", "cuda", "vulkan", "rocm", "gpu"}:
        return None
    suffix = "gpu" if kind == "gpu" else kind
    dest = binary.parent / f"llama-server.{suffix if suffix != 'gpu' else 'cuda'}"
    if kind == "cpu":
        dest = binary.parent / "llama-server.cpu"
    try:
        if binary.resolve() != dest.resolve():
            shutil.copy2(binary, dest)
            dest.chmod(0o755)
    except OSError:
        return None
    return dest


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


def _driver_cuda(backend: str) -> tuple[int, int] | None:
    return _platform.driver_cuda_version() if str(backend or "").lower() == "cuda" else None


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
        driver_cuda=_driver_cuda(host["backend"]),
    )


def pick_host_asset(assets: list[dict[str, Any]], backend: str | None = None) -> dict[str, Any] | None:
    """Pick a llama.cpp release asset for this host's OS, arch and GPU/CPU backend."""
    host = host_update_platform(backend)
    return pick_release_asset(assets, os_name=host["os"], arch=host["arch"], backend=host["backend"], driver_cuda=_driver_cuda(host["backend"]))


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
        "cuda_warning": _read_cuda_state().get("warning"),
        "cuda_repair_needed": cuda_repair_needed(),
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
        return pick_release_asset(assets, os_name=host["os"], arch=host["arch"], backend=host["backend"], driver_cuda=_driver_cuda(host["backend"]))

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
        asset = pick_release_asset(list(item.get("assets") or []), os_name=host["os"], arch=host["arch"], backend=host["backend"], driver_cuda=_driver_cuda(host["backend"]))
        if asset:
            return item, asset
    return {}, None


class StageBody(BaseModel):
    url: str | None = Field(default=None, max_length=2000)


# --------------------------------------------------------------------------------------------
# v1.6.2j: CUDA runtime (cudart) for llama.cpp CUDA builds
# --------------------------------------------------------------------------------------------
CUDA_STATE_NAME = "cuda-state.json"


def _log(level: str, message: str) -> None:
    try:
        from backend.updater.anvil import _log as anvil_log

        anvil_log(level, message)
    except Exception:  # noqa: BLE001
        pass
    (log.warning if level == "WARN" else log.info)(message)


def _cuda_state_path() -> Path:
    return core_root() / CUDA_STATE_NAME


def _read_cuda_state() -> dict[str, Any]:
    try:
        data = json.loads(_cuda_state_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_cuda_state(state: dict[str, Any]) -> None:
    try:
        _ensure_root()
        _cuda_state_path().write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass


def _find_binary_in(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    for name in ("llama-server", "llama-server.exe"):
        for path in sorted(root.rglob(name)):
            if path.is_file():
                return path
    return None


def _is_cuda_install(bin_dir: Path) -> bool:
    try:
        names = [p.name.lower() for p in bin_dir.iterdir()]
    except OSError:
        return False
    return any("ggml-cuda" in n for n in names)


def _runtime_lib_present(bin_dir: Path) -> bool:
    """True when the CUDA runtime library sits next to llama-server."""
    try:
        names = [p.name.lower() for p in bin_dir.iterdir()]
    except OSError:
        return False
    return any(n.startswith("libcudart.so") or (n.startswith("cudart64") and n.endswith(".dll")) for n in names)


def _installed_cuda_major(bin_dir: Path) -> int | None:
    try:
        for p in bin_dir.iterdir():
            m = re.match(r"(?:libcudart\.so\.|cudart64_)(\d+)", p.name.lower())
            if m:
                return int(m.group(1))
    except OSError:
        pass
    return None


def cuda_repair_needed() -> bool:
    """Installed core is a CUDA build but its CUDA runtime libraries are missing."""
    binary = _find_binary_in(_paths()["current"])
    if not binary:
        return False
    return _is_cuda_install(binary.parent) and not _runtime_lib_present(binary.parent)


def pick_cudart_asset(
    assets: list[dict[str, Any]],
    *,
    os_name: str,
    arch: str,
    cuda_version: tuple[int, int] | None = None,
    cuda_major: int | None = None,
) -> dict[str, Any] | None:
    """The cudart archive for this OS/arch and CUDA version (exact version preferred, else same major)."""
    best = None
    best_key: tuple[int, ...] = ()
    for item in assets or []:
        name = str(item.get("name") or "")
        if not _platform.is_cudart_asset(name) or not name.lower().endswith((".tar.gz", ".tgz", ".zip")):
            continue
        if _platform.asset_os(name) != _platform.normalize_os(os_name):
            continue
        if _platform.asset_arch(name) != _platform.normalize_arch(arch):
            continue
        ver = _platform.cuda_asset_version(name)
        if cuda_version and cuda_version != (0, 0):
            if ver == tuple(cuda_version):
                key = (3, 0, 0)
            elif ver[0] == cuda_version[0]:
                key = (2, -abs(ver[1] - cuda_version[1]), 0)
            else:
                continue
        elif cuda_major:
            key = (2 if ver[0] == cuda_major else 1, ver[0] if ver[0] != cuda_major else 0, ver[1])
        else:
            key = (1, ver[0], ver[1])
        if best is None or key > best_key:
            best, best_key = item, key
    return best


def _extract_runtime(archive: Path, bin_dir: Path) -> int:
    """Copy the runtime libraries from a cudart archive flat into ``bin_dir``. Returns files copied."""
    copied = 0
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:*") as handle:
            for member in handle.getmembers():
                if not (member.isfile() or member.issym() or member.islnk()):
                    continue
                name = Path(member.name).name
                if not name or name.startswith("."):
                    continue
                src = handle.extractfile(member) if member.isfile() else None
                if src is None and member.issym():
                    # symlink: copy the target file's content if it is inside the archive
                    target = str(Path(member.name).parent / member.linkname)
                    try:
                        src = handle.extractfile(target)
                    except KeyError:
                        src = None
                elif src is None and member.islnk():
                    try:
                        src = handle.extractfile(member.linkname)
                    except KeyError:
                        src = None
                if src is None:
                    continue
                with src, open(bin_dir / name, "wb") as out:
                    shutil.copyfileobj(src, out)
                os.chmod(bin_dir / name, 0o755)
                copied += 1
        return copied
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if not name:
                continue
            with zf.open(info) as src, open(bin_dir / name, "wb") as out:
                shutil.copyfileobj(src, out)
            copied += 1
    return copied


async def _download(client: httpx.AsyncClient, url: str, dest: Path, expected: int = 0) -> None:
    async with client.stream("GET", url) as response:
        response.raise_for_status()
        with open(dest, "wb") as handle:
            async for chunk in response.aiter_bytes(1024 * 64):
                handle.write(chunk)
    if expected and dest.stat().st_size != expected:
        raise OSError(f"downloaded size of {dest.name} did not match the release asset")


async def _fetch_release_assets(client: httpx.AsyncClient, tag: str) -> list[dict[str, Any]]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    if tag:
        response = await client.get(f"{github_base()}/repos/{REPO}/releases/tags/{tag}", headers=headers)
        if response.status_code == 200:
            return list((response.json() or {}).get("assets") or [])
    response = await client.get(f"{github_base()}/repos/{REPO}/releases/latest", headers=headers)
    response.raise_for_status()
    return list((response.json() or {}).get("assets") or [])


async def install_cuda_runtime(
    client: httpx.AsyncClient,
    bin_dir: Path,
    *,
    assets: list[dict[str, Any]],
    build_name: str | None,
    work: Path,
) -> str | None:
    """Download and unpack the matching cudart archive into ``bin_dir``. Returns a warning or None."""
    host = host_update_platform("cuda")
    version = _platform.cuda_asset_version(build_name or "") if build_name else None
    runtime = pick_cudart_asset(
        assets,
        os_name=host["os"],
        arch=host["arch"],
        cuda_version=version,
        cuda_major=_installed_cuda_major(bin_dir),
    )
    if not runtime:
        msg = f"No matching CUDA runtime (cudart) download was found for {build_name or 'the installed CUDA build'}; llama.cpp may fall back to CPU."
        _log("WARN", msg)
        return msg
    name = Path(str(runtime.get("name"))).name
    archive = work / name
    try:
        await _download(client, runtime.get("browser_download_url") or runtime.get("url") or "", archive, int(runtime.get("size") or 0))
        copied = _extract_runtime(archive, bin_dir)
    except Exception as exc:  # noqa: BLE001
        msg = f"Could not install the CUDA runtime {name}: {exc}"
        _log("WARN", msg)
        return msg
    finally:
        archive.unlink(missing_ok=True)
    if not copied or not _runtime_lib_present(bin_dir):
        msg = f"CUDA runtime {name} was unpacked but libcudart is still missing next to llama-server."
        _log("WARN", msg)
        return msg
    _log("INFO", f"installed CUDA runtime {name} ({copied} files) into {bin_dir}")
    return None


def check_cuda_devices(binary: Path) -> tuple[bool, str]:
    """Run ``llama-server --list-devices`` and report whether a CUDA device is listed."""
    import subprocess

    env = os.environ.copy()
    lib_dir = str(binary.parent)
    env["LD_LIBRARY_PATH"] = lib_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["PATH"] = lib_dir + os.pathsep + env.get("PATH", "")
    try:
        proc = subprocess.run([str(binary), "--list-devices"], capture_output=True, text=True, timeout=30, check=False, env=env, cwd=lib_dir)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"could not run llama-server --list-devices: {exc}"
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    devices = [line.strip() for line in text.splitlines() if re.match(r"^\s*CUDA\d+", line)]
    if devices:
        return True, "; ".join(devices)[:300]
    missing = [line.strip() for line in text.splitlines() if "not found" in line or "failed to load" in line.lower()]
    return False, (missing[0] if missing else "llama-server --list-devices listed no CUDA device")[:300]


async def finish_cuda_install(
    root: Path,
    *,
    asset_name: str | None,
    tag: str = "",
    assets: list[dict[str, Any]] | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """After a core swap: add cudart when the CUDA build needs it, then verify the GPUs are seen."""
    binary = _find_binary_in(root)
    state: dict[str, Any] = {"backend": resolve_gpu_backend(), "asset": asset_name, "warning": None, "devices": None}
    if not binary or not _is_cuda_install(binary.parent):
        if state["backend"] == "cuda" and binary:
            state["warning"] = "GPU backend is CUDA but the installed llama.cpp core is not a CUDA build; models will run on CPU."
            _log("WARN", state["warning"])
        _write_cuda_state(state)
        return state
    warnings: list[str] = []
    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(timeout=120.0, follow_redirects=True)
    try:
        if not _runtime_lib_present(binary.parent):
            if assets is None:
                try:
                    assets = await _fetch_release_assets(client, tag)
                except Exception as exc:  # noqa: BLE001
                    assets = []
                    warnings.append(f"Could not list llama.cpp release files to fetch the CUDA runtime: {exc}")
            work = _ensure_root()["staged"]
            work.mkdir(parents=True, exist_ok=True)
            warn = await install_cuda_runtime(client, binary.parent, assets=assets or [], build_name=asset_name, work=work)
            if warn:
                warnings.append(warn)
    finally:
        if own_client:
            await client.aclose()
    import asyncio

    ok, detail = await asyncio.to_thread(check_cuda_devices, binary)
    state["devices"] = detail
    if ok:
        _log("INFO", f"llama.cpp CUDA check OK: {detail}")
    else:
        warnings.append(f"llama.cpp CUDA build installed but no CUDA GPU was detected ({detail}); models will run on CPU.")
        _log("WARN", warnings[-1])
    state["warning"] = " ".join(warnings) or None
    _write_cuda_state(state)
    return state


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
    # v1.6.2j: re-check the cached choice for CUDA (it may predate this version or a driver change).
    if not (body and body.url) and resolve_gpu_backend() == "cuda" and (release or {}).get("tag"):
        try:
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                fresh = await _fetch_release_assets(client, str(release.get("tag") or ""))
            host = host_update_platform("cuda")
            picked = pick_release_asset(fresh, os_name=host["os"], arch=host["arch"], backend="cuda",
                                       driver_cuda=_platform.driver_cuda_version())
            if picked:
                asset = {"name": picked.get("name"), "size": int(picked.get("size") or 0),
                         "url": picked.get("browser_download_url") or picked.get("url") or ""}
                url = asset["url"]
        except Exception as exc:  # noqa: BLE001
            _log("WARN", f"could not re-check the CUDA llama.cpp asset, using the cached choice: {exc}")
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
    # Extra test llama.cpp folders (llama-core/test-*) sit beside current/ and are left in place.
    # v1.6.2j: CUDA builds need the separate cudart runtime archive next to llama-server.
    try:
        await finish_cuda_install(
            paths["current"],
            asset_name=(asset or {}).get("name") or Path(str(filename)).name,
            tag=str((release or {}).get("tag") or ""),
        )
    except Exception as exc:  # noqa: BLE001 - never fail the install over the runtime check
        _log("WARN", f"CUDA runtime check after llama.cpp install failed: {exc}")
    # v1.6.2m: keep the build we just installed AND the other of CPU / GPU, side by side.
    try:
        installed = _find_binary_in(paths["current"])
        backend = resolve_gpu_backend()
        if installed is not None:
            if backend == "cpu":
                publish_side_by_side(installed, "cpu")
            else:
                publish_side_by_side(installed, backend if backend in {"cuda", "vulkan", "rocm"} else "cuda")
        await ensure_companion_build(paths, release if isinstance(release, dict) else None, backend)
    except Exception as exc:  # noqa: BLE001
        _log("WARN", f"Side-by-side llama.cpp build was not installed: {exc}")
    return _status_payload()


async def ensure_companion_build(paths: dict[str, Path], release: dict[str, Any] | None, backend: str) -> None:
    """Download the build we did not just install (CPU when the host is GPU, and the reverse)."""
    tag = str((release or {}).get("tag") or "")
    if not tag:
        return
    want = "cpu" if backend != "cpu" else (detect_backend().get("detected_backend") or "cpu")
    if want == "cpu" and backend == "cpu":
        return
    if want not in {"cpu", "cuda", "vulkan", "rocm"}:
        return
    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        assets = await _fetch_release_assets(client, tag)
    host = host_update_platform(want if want != "cpu" else "cpu")
    picked = pick_release_asset(
        assets, os_name=host["os"], arch=host["arch"], backend=want if want != "cpu" else "cpu",
        driver_cuda=_driver_cuda(want) if want == "cuda" else None,
    )
    if not picked:
        _log("WARN", f"No llama.cpp {want} build for this OS/arch (aarch64 CUDA builds are published only when upstream ships them).")
        return
    dest_root = paths["root"] / f"build-{want}"
    if dest_root.exists():
        shutil.rmtree(dest_root, ignore_errors=True)
    dest_root.mkdir(parents=True, exist_ok=True)
    url = picked.get("browser_download_url") or picked.get("url")
    archive = dest_root / Path(str(picked.get("name") or "llama.tgz")).name
    headers = {"User-Agent": USER_AGENT, "Accept": "application/octet-stream"}
    async with httpx.AsyncClient(timeout=120.0, follow_redirects=True, headers=headers) as client:
        async with client.stream("GET", str(url)) as response:
            response.raise_for_status()
            with open(archive, "wb") as handle:
                async for chunk in response.aiter_bytes(1024 * 64):
                    handle.write(chunk)
    unpacked = dest_root / "unpacked"
    _safe_extract(archive, unpacked)
    binary = _find_binary_in(unpacked)
    current_bin = _find_binary_in(paths["current"])
    if binary and current_bin:
        publish_side_by_side(binary, want if want != "gpu" else "cuda")
        # publish_side_by_side copies next to ``binary``. Also drop a copy beside the active server.
        suffix = "cpu" if want == "cpu" else want
        target = current_bin.parent / f"llama-server.{suffix}"
        try:
            shutil.copy2(binary, target)
            target.chmod(0o755)
        except OSError as exc:
            _log("WARN", f"Could not place llama-server.{suffix}: {exc}")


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


async def repair_cuda_runtime() -> dict[str, Any]:
    """v1.6.2j: fetch the missing CUDA runtime for the installed CUDA build, in place."""
    paths = _ensure_root()
    binary = _find_binary_in(paths["current"])
    if not binary or not _is_cuda_install(binary.parent):
        return _status_payload()
    tag = str(((_read_cache() or {}).get("release") or {}).get("tag") or "")
    build = None
    try:
        async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
            assets = await _fetch_release_assets(client, tag)
            host = host_update_platform("cuda")
            builds = [a for a in assets if not _platform.is_cudart_asset(str(a.get("name") or ""))
                      and _platform.asset_matches(str(a.get("name") or ""), os_name=host["os"], arch=host["arch"], backend="cuda")]
            # The installed build's CUDA version is unknown until cudart is present; match by the
            # libcudart soname libggml-cuda needs when possible, else the driver-preferred build.
            need = _needed_cudart_major(binary.parent)
            if need:
                builds = [a for a in builds if _platform.cuda_asset_version(str(a.get("name")))[0] == need] or builds
            else:
                picked = pick_release_asset(assets, os_name=host["os"], arch=host["arch"], backend="cuda",
                                           driver_cuda=_platform.driver_cuda_version())
                builds = [picked] if picked else builds
            if len(builds) == 1:
                build = str(builds[0].get("name"))
            await finish_cuda_install(paths["current"], asset_name=build, tag=tag, assets=assets, client=client)
    except Exception as exc:  # noqa: BLE001
        _log("WARN", f"CUDA runtime repair failed: {exc}")
    return _status_payload()


def _needed_cudart_major(bin_dir: Path) -> int | None:
    """CUDA major that libggml-cuda links against (from its DT_NEEDED libcudart.so.N)."""
    import subprocess

    libs = sorted(bin_dir.glob("*ggml-cuda*"))
    if not libs:
        return None
    try:
        out = subprocess.run(["ldd", str(libs[0])], capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"libcudart\.so\.(\d+)", out or "")
    return int(m.group(1)) if m else None
