"""Find or fetch a CUDA compiler that can build Strata.

Ubuntu 24.04's nvidia-cuda-toolkit is CUDA 12.0, and Strata v0.2.41 needs
__bfloat16_as_ushort, which starts in CUDA 12.1. A usable compiler is 12.1
through 12.9, or 13.0 and newer when the driver is 580 or newer. When none
is installed, NVIDIA's redistributable build tools are unpacked under the
Strata data folder. The system CUDA install is never changed.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import threading
from pathlib import Path
from typing import Any

import httpx

REDIST = "https://developer.download.nvidia.com/compute/cuda/redist"
COMPONENTS = ("cuda_nvcc", "cuda_crt", "cuda_cudart", "libnvvm", "cuda_nvml_dev", "libcublas")
DOWNLOAD_NOTE = "Anvil will also download NVIDIA's build tools (about 0.9 GB)."
# Peak space while one archive is downloaded and the unpacked tree is kept.
TOOLS_DISK_BYTES = 2_600_000_000
_VERSION = re.compile(r"V(\d+)\.(\d+)\.(\d+)")
_RELEASE = re.compile(r"release\s+(\d+)\.(\d+)", re.I)


def parse_nvcc_version(text: str) -> tuple[int, int, int] | None:
    found = _VERSION.search(text or "")
    if found:
        return int(found.group(1)), int(found.group(2)), int(found.group(3))
    found = _RELEASE.search(text or "")
    if found:
        return int(found.group(1)), int(found.group(2)), 0
    return None


def nvcc_usable(version: tuple[int, int, int] | None, driver: int, sm120: bool) -> bool:
    if not version:
        return False
    if version >= (13, 0, 0):
        if driver < 580:
            return False
        if sm120 and version[:2] == (13, 2) and version[2] < 86:
            return False
        return True
    return (12, 1, 0) <= version < (13, 0, 0)


def download_version(driver: int) -> str:
    return "13.0.2" if driver >= 580 else "12.9.1"


def tools_dir(root: Path, version: str) -> Path:
    return root / f"cuda-{version}"


def _nvcc_version(nvcc: Path) -> tuple[int, int, int] | None:
    try:
        out = subprocess.run(
            [str(nvcc), "--version"], capture_output=True, text=True, timeout=8, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_nvcc_version((out.stdout or "") + "\n" + (out.stderr or ""))


def candidate_nvccs(root: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()

    def add(path: Path | None) -> None:
        if path is None:
            return
        try:
            resolved = str(path.resolve())
        except OSError:
            resolved = str(path)
        if resolved in seen or not path.is_file():
            return
        seen.add(resolved)
        found.append(path)

    which = shutil.which("nvcc")
    add(Path(which) if which else None)
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or ""
    if cuda_home:
        add(Path(cuda_home) / "bin" / "nvcc")
    for pattern in ("/usr/local/cuda*/bin/nvcc", "/opt/cuda*/bin/nvcc"):
        for path in sorted(Path("/").glob(pattern.lstrip("/"))):
            add(path)
    if root.is_dir():
        for path in sorted(root.glob("cuda-*/bin/nvcc")):
            add(path)
    return found


def find_cuda_compiler(root: Path, driver: int, sm120: bool) -> Path | None:
    best: tuple[tuple[int, int, int], Path] | None = None
    for nvcc in candidate_nvccs(root):
        version = _nvcc_version(nvcc)
        if not nvcc_usable(version, driver, sm120) or version is None:
            continue
        if best is None or version > best[0]:
            best = (version, nvcc)
    return None if best is None else best[1]


def lib_dirs(tools: Path) -> list[str]:
    found = []
    for name in ("lib", "lib64"):
        path = tools / name
        if path.is_dir():
            found.append(str(path))
    return found


class _Stopped(Exception):
    """The download was cancelled while a worker thread was still running."""


def _check_stop(stop: threading.Event | None) -> None:
    if stop is not None and stop.is_set():
        raise _Stopped()


def _sha256(path: Path, stop: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            _check_stop(stop)
            digest.update(chunk)
    return digest.hexdigest()


def unpack_component(archive: Path, dest: Path, stop: threading.Event | None = None) -> None:
    """Unpack one redistributable archive, dropping its top folder, into dest."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:xz") as tar:
        for member in tar:
            _check_stop(stop)
            parts = Path(member.name).parts
            if not parts or member.name.startswith("/") or ".." in parts:
                continue
            rest = parts[1:]
            if not rest:
                continue
            target = dest.joinpath(*rest)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if member.issym():
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(member.linkname)
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            with source, open(target, "wb") as out:
                while True:
                    _check_stop(stop)
                    chunk = source.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            os.chmod(target, member.mode & 0o777)


async def _in_thread(stop: threading.Event, fn, *args):
    """Run fn in a worker. On cancel, ask it to stop and wait until it has finished."""
    worker = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        stop.set()
        try:
            await worker
        except Exception:
            pass
        raise


def _wipe(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


async def ensure_cuda_tools(root: Path, job: dict[str, Any], driver: int, sm120: bool) -> Path:
    """Return a usable nvcc, downloading NVIDIA's tools into root when needed."""
    from backend.net_proxy import client_kwargs
    from backend.runner.engines import install

    found = find_cuda_compiler(root, driver, sm120)
    if found:
        return found
    import platform

    if platform.machine() not in {"x86_64", "amd64"}:
        raise RuntimeError("No usable CUDA compiler was found. NVIDIA's build tools download is for x86_64.")
    version = download_version(driver)
    final = tools_dir(root, version)
    existing = final / "bin" / "nvcc"
    if existing.is_file() and nvcc_usable(_nvcc_version(existing), driver, sm120):
        return existing
    part = root / f".cuda-{version}.part"
    stop = threading.Event()
    await _in_thread(stop, _wipe, part)
    part.mkdir(parents=True, exist_ok=True)
    job.update(stage="Downloading NVIDIA build tools", progress=2)
    install.log_line(job, DOWNLOAD_NOTE)
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True, **client_kwargs()) as client:
            manifest_url = f"{REDIST}/redistrib_{version}.json"
            resp = await client.get(manifest_url)
            resp.raise_for_status()
            manifest = resp.json()
            planned = []
            for name in COMPONENTS:
                entry = manifest.get(name) if isinstance(manifest, dict) else None
                asset = entry.get("linux-x86_64") if isinstance(entry, dict) else None
                if not isinstance(asset, dict) or not asset.get("relative_path") or not asset.get("sha256"):
                    continue
                planned.append((name, asset))
            if not any(name == "cuda_nvcc" for name, _asset in planned):
                raise RuntimeError("NVIDIA's build-tools manifest has no CUDA compiler for this machine.")
            total = sum(int(asset.get("size") or 0) for _name, asset in planned) or 1
            done = 0
            for name, asset in planned:
                url = f"{REDIST}/{asset['relative_path']}"
                archive = part / f"{name}.tar.xz"
                install.log_line(job, f"Downloading {url}")
                async with client.stream("GET", url, timeout=None) as stream:
                    stream.raise_for_status()
                    with open(archive, "wb") as out:
                        async for chunk in stream.aiter_bytes(1 << 20):
                            out.write(chunk)
                            done += len(chunk)
                            job["progress"] = min(8, 2 + int(done * 6 / total))
                if await _in_thread(stop, _sha256, archive, stop) != str(asset["sha256"]).lower():
                    raise RuntimeError(f"Checksum mismatch for {archive.name}")
                await _in_thread(stop, unpack_component, archive, part / "root", stop)
                archive.unlink(missing_ok=True)
        nvcc = part / "root" / "bin" / "nvcc"
        if not nvcc.is_file():
            raise RuntimeError("NVIDIA's build tools unpacked, but nvcc was not in them.")
        os.chmod(nvcc, 0o755)
        await _in_thread(stop, _wipe, final)
        (part / "root").rename(final)
        await _in_thread(stop, _wipe, part)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.to_thread(_wipe, part)
        raise
    except Exception:
        await asyncio.to_thread(_wipe, part)
        raise
    ready = final / "bin" / "nvcc"
    if not ready.is_file():
        raise RuntimeError("NVIDIA's build tools were downloaded, but nvcc is missing.")
    return ready
