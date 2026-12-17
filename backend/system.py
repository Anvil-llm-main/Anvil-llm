"""Host GPU inventory, vendor detection, and backend defaults."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

FALLBACK_NAME = "Detected GPU (standby)"
DRM_ROOT = Path("/sys/class/drm")
VENDOR_MAP = {
    "0x10de": "nvidia",
    "0x1002": "amd",
    "0x8086": "intel",
}
BACKEND_LABELS = {
    "cuda": "CUDA",
    "rocm": "ROCm",
    "vulkan": "Vulkan",
    "cpu": "CPU",
}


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


def _sysfs_vendors() -> list[str]:
    vendors: list[str] = []
    if not DRM_ROOT.is_dir():
        return vendors
    for card in sorted(DRM_ROOT.glob("card*")):
        if "-" in card.name:
            continue
        vendor_file = card / "device" / "vendor"
        try:
            raw = vendor_file.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        vendor = VENDOR_MAP.get(raw)
        if vendor and vendor not in vendors:
            vendors.append(vendor)
    return vendors


def _lspci_vendors() -> list[str]:
    lspci = shutil.which("lspci")
    if not lspci:
        return []
    try:
        proc = subprocess.run(
            [lspci, "-nn"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    vendors: list[str] = []
    for line in proc.stdout.splitlines():
        lower = line.lower()
        if not any(token in lower for token in ("vga", "3d controller", "display controller")):
            continue
        if "10de]" in lower or "nvidia" in lower:
            if "nvidia" not in vendors:
                vendors.append("nvidia")
        elif "1002]" in lower or "amd" in lower or "ati" in lower:
            if "amd" not in vendors:
                vendors.append("amd")
        elif "8086]" in lower or "intel" in lower:
            if "intel" not in vendors:
                vendors.append("intel")
    return vendors


def _nvidia_smi_gpus() -> list[dict]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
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
        return []
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return []
    gpus = []
    for line in proc.stdout.splitlines():
        item = _parse_smi_line(line)
        if item:
            gpus.append(item)
    return gpus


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
        "vendor": "nvidia",
    }


def detect_backend() -> dict:
    nvidia = _nvidia_smi_gpus()
    vendors = _sysfs_vendors() or _lspci_vendors()
    if nvidia or "nvidia" in vendors:
        backend = "cuda"
        vendor = "nvidia"
    elif shutil.which("rocm-smi") or "amd" in vendors:
        backend = "rocm"
        vendor = "amd"
    elif shutil.which("vulkaninfo") or "intel" in vendors or vendors:
        backend = "vulkan"
        vendor = "intel" if "intel" in vendors else (vendors[0] if vendors else "generic")
    else:
        backend = "cpu"
        vendor = "none"
    return {
        "detected_backend": backend,
        "detected_vendor": vendor,
        "detected_label": BACKEND_LABELS[backend],
    }


def fallback_gpus(detection: dict | None = None) -> dict:
    info = detection or detect_backend()
    return {
        "gpus": [
            {
                "index": 0,
                "id": "0",
                "name": FALLBACK_NAME,
                "memory_mb": 0,
                "label": gpu_label(0, FALLBACK_NAME, 0),
                "vendor": info["detected_vendor"] if info["detected_vendor"] != "none" else "unknown",
            }
        ],
        "count": 1,
        "source": "fallback",
        **info,
    }


def list_gpus() -> dict:
    info = detect_backend()
    nvidia = _nvidia_smi_gpus()
    if nvidia:
        unified = _unified_memory(nvidia)
        for gpu in nvidia:
            if unified:
                gpu["unified_memory"] = True
        return {
            "gpus": nvidia,
            "count": len(nvidia),
            "source": "nvidia-smi",
            "unified_memory": unified,
            "dgx_spark": _is_dgx_spark(nvidia),
            **info,
        }
    # v1.6.2m: a CPU host must not invent "GPU 0 — Detected GPU (standby)".
    # That placeholder was what the Primary GPU dropdown showed next to a CPU backend.
    if info.get("detected_backend") == "cpu":
        return {"gpus": [], "count": 0, "source": "none", "unified_memory": False, "dgx_spark": False, **info}
    return fallback_gpus(info)


def _is_dgx_spark(gpus: list[dict]) -> bool:
    import platform as _platform

    arch = (_platform.machine() or "").lower()
    if arch not in {"aarch64", "arm64"}:
        return False
    for gpu in gpus:
        name = str(gpu.get("name") or "").lower()
        if "gb10" in name or "dgx spark" in name or "grace blackwell" in name:
            return True
    return False


def _unified_memory(gpus: list[dict]) -> bool:
    """GB10 / DGX Spark share one memory pool between CPU and GPU."""
    return _is_dgx_spark(gpus)
