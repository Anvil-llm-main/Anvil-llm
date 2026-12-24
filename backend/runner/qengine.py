"""QEngine adapter (https://github.com/bpx03/QEngine), MIT licence.

QEngine does not check API keys, so Anvil binds it to loopback and enforces keys
in the proxy. The metrics port stays on 127.0.0.1. Latest GitHub releases are
Windows-only, so Linux installs from source.
"""

from __future__ import annotations

import asyncio
import os
import socket
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException

from backend.config import DATA_DIR
from backend.runner.engines import host, install

REPO = "bpx03/QEngine"
LICENCE = "MIT"
router = APIRouter(prefix="/api/engines/qengine", tags=["engines"])
_JOB: dict[str, Any] = {"state": "idle", "log": []}
MIN_COMPUTE_CAP = 8.6  # upstream: RTX 3000 / sm_86 or newer

DEFAULTS = {
    "qengine_max_seqs": 4,
    "qengine_kv_bits": 8,
    "qengine_small_vram": "auto",
    "qengine_metrics_port": 0,
}


def root() -> Path:
    return Path(DATA_DIR) / "engines" / "qengine"


def find_runner() -> Path | None:
    env = host.env_bin("ANVIL_QENGINE_BIN")
    if env:
        return env
    for candidate in (root() / "server" / "run.sh", root() / "src" / "server" / "run.sh", *root().glob("**/server/run.sh")):
        if candidate.is_file():
            return candidate
    return None


def requirements() -> dict[str, Any]:
    problems: list[str] = []
    gpus = host.nvidia_gpus()
    if not gpus:
        problems.append("QEngine needs an NVIDIA GPU.")
    elif not any(g["compute_cap"] >= MIN_COMPUTE_CAP for g in gpus):
        caps = ", ".join(f"{g['name']} (sm_{int(g['compute_cap'] * 10)})" for g in gpus)
        problems.append(f"QEngine needs compute capability 8.6 or newer. This host has {caps}. Tesla T4 is sm_75 and cannot run QEngine.")
    runner = find_runner()
    return {
        "ok": not problems,
        "problems": problems,
        "licence": LICENCE,
        "repo": f"https://github.com/{REPO}",
        "installed": bool(runner),
        "version": (root() / "VERSION").read_text().strip() if (root() / "VERSION").is_file() else "",
        "gpus": gpus,
        "disk_needed_bytes": 2_000_000_000,
        "disk_free_bytes": host.disk_free_bytes(root()),
        "source_build": True,
        "job": install.public_job(_JOB),
        "defaults": DEFAULTS,
        "fields": ["context", "qengine_max_seqs", "qengine_kv_bits", "gpu_assignment", "qengine_small_vram"],
    }


def preflight(runtime: Any) -> Path:
    req = requirements()
    if not req["ok"]:
        raise HTTPException(status_code=400, detail="This host cannot run QEngine: " + " ".join(req["problems"]))
    runner = find_runner()
    if not runner:
        raise HTTPException(status_code=400, detail="QEngine is not installed. Install it from the server's Engine setting.")
    model = Path(getattr(runtime, "model", "") or "")
    if not model.exists():
        raise HTTPException(status_code=400, detail="Choose a QEngine checkpoint folder that exists.")
    return runner


def _free_port(preferred: int = 0) -> int:
    if preferred:
        sock = socket.socket()
        try:
            sock.bind(("127.0.0.1", preferred))
            sock.close()
            return preferred
        except OSError:
            sock.close()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def metrics_port_for(runtime: Any) -> int:
    cfg = getattr(runtime, "config", None) or {}
    stored = int(cfg.get("qengine_metrics_port") or 0)
    if stored:
        return stored
    port = _free_port(0)
    if isinstance(cfg, dict):
        cfg["qengine_metrics_port"] = port
    return port


def _devices(runtime: Any) -> str:
    from backend.licensing.gate import feature_allowed

    raw = str((getattr(runtime, "config", None) or {}).get("gpu_assignment") or getattr(runtime, "gpu_assignment", "") or "auto")
    if not feature_allowed("multi_gpu"):
        return "0"
    if raw in {"", "auto", "all", "split"}:
        gpus = host.nvidia_gpus()
        return ",".join(str(g["index"]) for g in gpus) or "0"
    return raw


def build_command(binary: Path, runtime: Any, api_key: str | None, host_bind: str) -> list[str]:
    # Always loopback: QEngine has no API key check. Anvil's proxy enforces keys.
    del api_key, host_bind
    cfg = getattr(runtime, "config", None) or {}
    metrics = metrics_port_for(runtime)
    command = [
        "bash", str(binary), str(int(runtime.port)),
        "--model", str(runtime.model),
        "--host", "127.0.0.1",
        "--metrics-port", str(metrics),
        "--metrics-host", "127.0.0.1",
        "--max-ctx", str(int(getattr(runtime, "context", 0) or 8192)),
        "--served-name", getattr(runtime, "model_name", "") or Path(str(runtime.model)).name,
    ]
    return command


def env_for(binary: Path, base: dict[str, str], runtime: Any | None = None) -> dict[str, str]:
    env = dict(base)
    env.pop("LLAMA_API_KEY", None)
    if runtime is not None:
        cfg = getattr(runtime, "config", None) or {}
        env["QE_DEVICES"] = _devices(runtime)
        env["QE_MAX_SEQS"] = str(int(cfg.get("qengine_max_seqs") or DEFAULTS["qengine_max_seqs"]))
        env["QE_KV_BITS"] = str(int(cfg.get("qengine_kv_bits") or DEFAULTS["qengine_kv_bits"]))
        small = str(cfg.get("qengine_small_vram") or DEFAULTS["qengine_small_vram"])
        if small == "off":
            env["FLASH_SMALL_VRAM"] = "0"
        elif small == "on":
            env["FLASH_SMALL_VRAM"] = "1"
    env["PATH"] = str(Path(binary).parent) + os.pathsep + env.get("PATH", "")
    return env


def health_ok(response: httpx.Response) -> bool:
    return response.status_code == 200


def metrics_url(runtime: Any) -> str:
    port = int((getattr(runtime, "config", None) or {}).get("qengine_metrics_port") or 0)
    if not port:
        return ""
    return f"http://127.0.0.1:{port}/metrics"


async def _install(source_build: bool = True) -> None:
    import time

    _JOB.update(state="running", stage="Preparing", progress=0, error="", log=[], started_at=time.time())
    try:
        req = requirements()
        if not req["ok"]:
            raise RuntimeError(" ".join(req["problems"]))
        install.require_space(root(), int(req["disk_needed_bytes"]), _JOB)
        src = root() / "src"
        install.wipe(src)
        root().mkdir(parents=True, exist_ok=True)
        await install.run_logged(["git", "clone", "--depth", "1", f"https://github.com/{REPO}.git", str(src)], _JOB)
        if not host.cuda_toolkit_present():
            install.log_line(_JOB, "CUDA toolkit (nvcc) was not found. A source build needs it.")
        build = src / "build"
        arches = sorted({int(g["compute_cap"] * 10) for g in host.nvidia_gpus() if g["compute_cap"] >= MIN_COMPUTE_CAP})
        arch_flag = ";".join(str(a) for a in arches) or "86"
        await install.run_logged(["cmake", "-S", str(src), "-B", str(build), "-G", "Ninja", f"-DCMAKE_CUDA_ARCHITECTURES={arch_flag}"], _JOB)
        await install.run_logged(["cmake", "--build", str(build)], _JOB)
        (root() / "VERSION").write_text("source")
        _JOB.update(state="done", stage="Installed", progress=100, finished_at=time.time())
    except Exception as exc:  # noqa: BLE001
        _JOB.update(state="error", error=str(exc)[:400], finished_at=time.time())
        install.log_line(_JOB, f"Install failed: {exc}")


@router.get("/status")
def status() -> dict:
    return requirements()


@router.post("/install")
async def start_install(source_build: bool = True) -> dict:
    if _JOB.get("state") == "running":
        raise HTTPException(status_code=409, detail="A QEngine install is already running.")
    asyncio.create_task(_install(source_build=source_build))
    return install.public_job(_JOB)


@router.post("/uninstall")
def uninstall() -> dict:
    install.wipe(root())
    return requirements()
