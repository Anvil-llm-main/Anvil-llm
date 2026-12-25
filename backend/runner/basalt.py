"""v1.6.1: Basalt engine (https://github.com/jesdga95/basalt), selectable per server.

Basalt is an OpenAI-compatible local inference engine for NVIDIA Blackwell GPUs (compute
capability 12.x) that runs its own ``.basalt`` model packs (not GGUF). This module checks the
host can run it, installs the latest release archive into ``<data>/engines/basalt`` with a
Python venv for its server, and builds the ``basalt serve`` command the llama runner launches.
Nothing here is tied to one machine: every check reads the host it runs on.
"""
from __future__ import annotations

import asyncio
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException

from backend.config import DATA_DIR

REPO = "jesdga95/basalt"
router = APIRouter(prefix="/api/basalt", tags=["basalt"])
_JOB: dict[str, Any] = {"state": "idle"}


def root() -> Path:
    return Path(DATA_DIR) / "engines" / "basalt"


def current_dir() -> Path | None:
    marker = root() / "current"
    try:
        name = marker.read_text().strip()
    except OSError:
        return None
    path = root() / name
    return path if re.fullmatch(r"v?[0-9][0-9A-Za-z._-]{0,40}", name) and path.is_dir() else None


def find_binary() -> Path | None:
    env = os.environ.get("ANVIL_BASALT_BIN", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    base = current_dir()
    if base:
        for candidate in (base / "bin" / "basalt", *base.glob("*/bin/basalt")):
            if candidate.is_file():
                return candidate
    found = shutil.which("basalt")
    return Path(found) if found else None


def _venv(binary: Path | None) -> Path | None:
    if not binary:
        return None
    for path in (binary.parent.parent / ".venv", root() / "venv"):
        if (path / "bin" / "python").exists():
            return path
    return None


def _glibc() -> tuple[int, int] | None:
    try:
        text = os.confstr("CS_GNU_LIBC_VERSION") or ""
    except (ValueError, OSError, AttributeError):
        return None
    match = re.search(r"(\d+)\.(\d+)", text)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _gpus() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8, check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            cap = float(parts[1])
        except ValueError:
            cap = 0.0
        gpus.append({"name": parts[0], "compute_cap": parts[1], "driver": parts[2], "blackwell": cap >= 12.0})
    return gpus


def _python() -> str | None:
    for name in ("python3.14", "python3.13", "python3.12"):
        found = shutil.which(name)
        if found:
            return found
    if sys.version_info >= (3, 12):
        return sys.executable
    return None


def _asset_suffix() -> str | None:
    if platform.system() != "Linux":
        return None
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        return "linux-x64"
    if machine in {"aarch64", "arm64"}:
        return "linux-arm64"
    return None


def requirements() -> dict:
    """What this host has against Basalt's published requirements (docs/platforms.md)."""
    problems: list[str] = []
    suffix = _asset_suffix()
    if not suffix:
        problems.append("Basalt release archives are for Linux x86-64 or Arm64 only here.")
    glibc = _glibc()
    if glibc is not None and glibc < (2, 38):
        problems.append(f"glibc {glibc[0]}.{glibc[1]} is too old: the prebuilt archive needs glibc 2.38+ (Ubuntu 24.04 or newer).")
    gpus = _gpus()
    if not gpus:
        problems.append("No NVIDIA GPU found (nvidia-smi): Basalt needs an NVIDIA Blackwell GPU.")
    elif not any(g["blackwell"] for g in gpus):
        problems.append("No Blackwell GPU (compute capability 12.x) found: Basalt does not run on older NVIDIA cards.")
    else:
        try:
            major = int(str(gpus[0]["driver"]).split(".")[0])
            if major < 580:
                problems.append(f"NVIDIA driver {gpus[0]['driver']} is too old: Basalt's CUDA 13 build needs the R580 branch or newer.")
        except ValueError:
            pass
    if not _python():
        problems.append("Python 3.12+ is needed for Basalt's server and was not found.")
    binary = find_binary()
    return {
        "ok": not problems,
        "problems": problems,
        "gpus": gpus,
        "glibc": f"{glibc[0]}.{glibc[1]}" if glibc else "",
        "asset": suffix or "",
        "installed": bool(binary),
        "version": current_dir().name if current_dir() else "",
        "previous_version": (root() / "previous").read_text().strip() if (root() / "previous").is_file() else "",
        "venv": bool(_venv(binary)),
        "job": public_job(),
        "repo": f"https://github.com/{REPO}",
    }


def public_job() -> dict:
    return {k: v for k, v in _JOB.items() if k in {"state", "stage", "progress", "error", "version", "started_at", "finished_at"}}


def preflight(runtime: Any) -> Path:
    """Binary to launch, or a clear HTTP 400 with why Basalt cannot start this server."""
    binary = find_binary()
    if not binary:
        raise HTTPException(status_code=400, detail="Basalt is not installed. Install it from the server's Engine setting (Settings → Servers), or switch the engine back to llama.cpp.")
    model = Path(getattr(runtime, "model", "") or "")
    if model.suffix.lower() != ".basalt" or not model.is_file():
        raise HTTPException(status_code=400, detail="Basalt runs .basalt model packs, not GGUF. Choose a .basalt file (from the Basalt Hugging Face packs) or switch the engine to llama.cpp.")
    if getattr(runtime, "rpc_endpoints", None) or (getattr(runtime, "config", None) or {}).get("rpc_workers"):
        raise HTTPException(status_code=400, detail="Cluster (RPC) splitting is llama.cpp only. Clear the cluster workers or switch the engine to llama.cpp.")
    return binary


def key_file(api_key: str | None) -> Path | None:
    if not api_key:
        return None
    path = root() / "api-key"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(api_key + "\n")
    return path


def build_command(binary: Path, runtime: Any, api_key: str | None, host: str) -> list[str]:
    if host not in {"127.0.0.1", "localhost"} and not api_key:
        host = "127.0.0.1"  # Basalt: never serve the network without an API key.
    command = [
        str(binary), "serve",
        "--model", str(runtime.model),
        "--alias", runtime.model_name or Path(runtime.model).stem,
        "--host", host,
        "--port", str(int(runtime.port)),
        "--max-context", str(max(256, int(runtime.context or 8192))),
        "--health-loading", "503",
    ]
    keyf = key_file(api_key)
    if keyf:
        command.extend(["--api-key-file", str(keyf)])
    from backend.runner.llama import _extra_args, extra_flags_for_launch

    command.extend(_extra_args(extra_flags_for_launch(runtime)))
    return command


def env_for(binary: Path, base: dict[str, str]) -> dict[str, str]:
    env = dict(base)
    env.pop("LLAMA_API_KEY", None)
    venv = _venv(binary)
    if venv:
        env["VIRTUAL_ENV"] = str(venv)
        env["PATH"] = str(venv / "bin") + os.pathsep + env.get("PATH", "")
    return env


# --- install -------------------------------------------------------------------------------

def _safe_extract(archive: Path, dest: Path) -> None:
    dest_real = dest.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest_real) + os.sep) and target != dest_real:
                raise RuntimeError(f"Unsafe path in archive: {member.name}")
            if member.issym() or member.islnk():
                link = (target.parent / member.linkname).resolve()
                if not str(link).startswith(str(dest_real)):
                    raise RuntimeError(f"Unsafe link in archive: {member.name}")
        tar.extractall(dest, filter="data")


async def _install() -> None:
    from backend.net_proxy import client_kwargs

    suffix = _asset_suffix()
    _JOB.update(state="running", stage="Finding the latest release", progress=0, error="", started_at=time.time())
    try:
        if not suffix:
            raise RuntimeError("No Basalt release archive for this platform.")
        async with httpx.AsyncClient(timeout=30, follow_redirects=True, **client_kwargs()) as client:
            from backend.updater.anvil import _headers

            rel = (await client.get(f"https://api.github.com/repos/{REPO}/releases/latest", headers=_headers())).json()
            tag = str(rel.get("tag_name") or "")
            if not re.fullmatch(r"v?[0-9][0-9A-Za-z._-]{0,40}", tag):
                raise RuntimeError("Could not read the latest Basalt release.")
            asset = next((a for a in rel.get("assets") or [] if str(a.get("name", "")).endswith(f"{suffix}.tar.gz")), None)
            if not asset:
                raise RuntimeError(f"Release {tag} has no {suffix} archive.")
            dest = root() / f".staging-{tag}"
            tmp = root() / f".{tag}.tar.gz"
            root().mkdir(parents=True, exist_ok=True)
            _JOB.update(stage=f"Downloading {asset['name']}", version=tag)
            async with client.stream("GET", asset["browser_download_url"], timeout=None) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or asset.get("size") or 0)
                done = 0
                with open(tmp, "wb") as out:
                    async for chunk in resp.aiter_bytes(1 << 20):
                        out.write(chunk)
                        done += len(chunk)
                        if total:
                            _JOB["progress"] = min(80, int(done * 80 / total))
        _JOB.update(stage="Unpacking", progress=82)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        await asyncio.to_thread(_safe_extract, tmp, dest)
        tmp.unlink(missing_ok=True)
        base = dest
        inner = [p for p in dest.iterdir() if p.is_dir()]
        if not (dest / "bin").is_dir() and len(inner) == 1:
            base = inner[0]
        req = base / "requirements.txt"
        py = _python()
        if py and req.is_file():
            _JOB.update(stage="Installing the server's Python packages", progress=88)
            venv = base / ".venv"
            await _run([py, "-m", "venv", str(venv)])
            await _run([str(venv / "bin" / "python"), "-m", "pip", "install", "-q", "-r", str(req)])
        from backend.runner.engines.versions import activate_dir, keep_current_and_previous, read_marker, write_marker

        if not find_in(dest):
            raise RuntimeError("The Basalt archive has no basalt binary.")
        current = read_marker(root() / "current")
        activate_dir(dest, root() / tag)
        previous = read_marker(root() / "previous")
        if current and current != tag:
            previous = current
            write_marker(root() / "previous", previous)
        write_marker(root() / "current", tag)
        for child in list(root().iterdir()):
            if child.is_dir() and child.name not in {tag, previous} and re.fullmatch(r"v?[0-9][0-9A-Za-z._-]{0,40}", child.name):
                shutil.rmtree(child, ignore_errors=True)
            elif child.name.startswith(".staging-"):
                shutil.rmtree(child, ignore_errors=True)
        _JOB.update(state="done", stage="Installed", progress=100, finished_at=time.time())
    except Exception as exc:  # noqa: BLE001
        _JOB.update(state="error", error=str(exc)[:400], finished_at=time.time())


async def _run(cmd: list[str]) -> None:
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    if proc.returncode:
        tail = (out or b"").decode(errors="replace").strip().splitlines()[-1:] or [""]
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {tail[0][:300]}")


@router.get("/status")
def status() -> dict:
    return requirements()


def find_in(folder: Path) -> Path | None:
    for candidate in (folder / "bin" / "basalt", *folder.glob("*/bin/basalt")):
        if candidate.is_file():
            return candidate
    return None


def _busy() -> str:
    from backend.runner.manager import running_servers

    if _JOB.get("state") == "running":
        return "A Basalt install is already running."
    for item in running_servers():
        if str((item.config or {}).get("engine") or "") == "basalt" and item.status in {"running", "starting", "loading"}:
            return f"{item.name or item.id} is using basalt. Stop it first."
    return ""


def rollback_version() -> str:
    from backend.runner.engines.versions import read_marker, write_marker

    previous = read_marker(root() / "previous")
    current = read_marker(root() / "current")
    if not previous or not (root() / previous).is_dir():
        raise RuntimeError("No previous Basalt version is kept.")
    write_marker(root() / "current", previous)
    if current:
        write_marker(root() / "previous", current)
    return previous


@router.post("/install")
async def install(force: bool = False) -> dict:
    busy = _busy()
    if busy:
        raise HTTPException(status_code=409, detail=busy)
    req = requirements()
    if not req["ok"] and not force:
        raise HTTPException(status_code=400, detail="This host cannot run Basalt: " + " ".join(req["problems"]))
    asyncio.create_task(_install())
    return public_job()
