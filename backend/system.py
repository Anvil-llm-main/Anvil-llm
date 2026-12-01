"""Host GPU inventory for telemetry and instance assignment."""

from __future__ import annotations

import shutil
import subprocess

FALLBACK_NAME = "Detected GPU (standby)"


def memory_label(memory_mb: int) -> str:
    if memory_mb >= 1024:
        gb = memory_mb / 1024
        text = f"{gb:.1f}".rstrip("0").rstrip(".")
        return f"{text} GB"
    if memory_mb > 0:
        return f"{memory_mb} MB"
    return ""


def gpu_label(index: int, name: str, memory_mb: int) -> str:
    mem = memory_label(memory_mb)
    if mem:
        return f"GPU {index} — {name} ({mem})"
    return f"GPU {index} — {name}"


def fallback_gpus() -> dict:
    return {
        "gpus": [
            {
                "index": 0,
                "id": "0",
                "name": FALLBACK_NAME,
                "memory_mb": 0,
                "label": gpu_label(0, FALLBACK_NAME, 0),
            }
        ],
        "count": 1,
        "source": "fallback",
    }


def _parse_smi_line(line: str) -> dict | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 2:
        return None
    try:
        index = int(parts[0])
    except ValueError:
        return None
    name = parts[1] or f"GPU {index}"
    try:
        memory_mb = int(float(parts[2])) if len(parts) > 2 and parts[2] else 0
    except ValueError:
        memory_mb = 0
    return {
        "index": index,
        "id": str(index),
        "name": name,
        "memory_mb": memory_mb,
        "label": gpu_label(index, name, memory_mb),
    }


def list_gpus() -> dict:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return fallback_gpus()
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return fallback_gpus()
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return fallback_gpus()
    gpus = []
    for line in proc.stdout.splitlines():
        item = _parse_smi_line(line)
        if item:
            gpus.append(item)
    if not gpus:
        return fallback_gpus()
    return {"gpus": gpus, "count": len(gpus), "source": "nvidia-smi"}
