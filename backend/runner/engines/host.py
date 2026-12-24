"""Host probes used by engine adapters. OS-specific bits stay in this module."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path


def system() -> str:
    return platform.system()


def machine() -> str:
    return platform.machine().lower()


def linux_asset_arch() -> str | None:
    if system() != "Linux":
        return None
    name = machine()
    if name in {"x86_64", "amd64"}:
        return "linux-x86_64"
    if name in {"aarch64", "arm64"}:
        return "linux-aarch64"
    return None


def cpu_features() -> set[str]:
    flags: set[str] = set()
    path = Path("/proc/cpuinfo")
    if path.is_file():
        try:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("flags") or line.lower().startswith("features"):
                    flags.update(part.strip().lower() for part in line.split(":", 1)[-1].split())
        except OSError:
            pass
    return flags


def disk_free_bytes(path: Path) -> int:
    try:
        probe = path
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        usage = shutil.disk_usage(probe if probe.exists() else Path("/"))
        return int(usage.free)
    except OSError:
        return 0


def nvidia_gpus() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,compute_cap,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        try:
            cap = float(parts[2])
        except ValueError:
            cap = 0.0
        try:
            memory_mb = int(float(parts[4])) if len(parts) > 4 and parts[4] else 0
        except ValueError:
            memory_mb = 0
        gpus.append({
            "index": index,
            "name": parts[1],
            "compute_cap": cap,
            "compute_cap_text": parts[2],
            "driver": parts[3],
            "memory_mb": memory_mb,
        })
    return gpus


def driver_major(gpus: list[dict] | None = None) -> int:
    gpus = gpus if gpus is not None else nvidia_gpus()
    if not gpus:
        return 0
    try:
        return int(str(gpus[0].get("driver") or "0").split(".")[0])
    except ValueError:
        return 0


def cuda_toolkit_present() -> bool:
    return bool(shutil.which("nvcc") or Path("/usr/local/cuda").is_dir())


def which(name: str) -> Path | None:
    found = shutil.which(name)
    return Path(found) if found else None


def env_bin(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    if raw and Path(raw).is_file():
        return Path(raw)
    return None
