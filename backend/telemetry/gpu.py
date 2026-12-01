"""Pluggable GPU telemetry: NVIDIA (pynvml / nvidia-smi), AMD/Intel sysfs, or none."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

DRM_ROOT = Path("/sys/class/drm")


def _empty_gpu(name: str = "No GPU detected") -> dict:
    return {
        "available": False,
        "index": 0,
        "name": name,
        "util_percent": 0.0,
        "memory": {"used_mb": 0, "total_mb": 0, "percent": 0.0},
        "temperature_c": None,
        "power_w": None,
        "power_limit_w": None,
    }


def _unavailable() -> dict:
    return {"gpu_available": False, "source": "none", "gpus": [], "gpu": _empty_gpu()}


def _with_percent(used: int, total: int) -> dict:
    percent = round((used / total) * 100, 1) if total else 0.0
    return {"used_mb": int(used), "total_mb": int(total), "percent": percent}


def _read_pynvml() -> list[dict] | None:
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        count = int(pynvml.nvmlDeviceGetCount())
        gpus = []
        for index in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            try:
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", "replace")
            except Exception:
                name = f"GPU {index}"
            try:
                util = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:
                util = 0.0
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                memory = _with_percent(int(mem.used / 1024 / 1024), int(mem.total / 1024 / 1024))
            except Exception:
                memory = _with_percent(0, 0)
            try:
                temp = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                temp = None
            power_w = None
            power_limit = None
            try:
                power_w = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 1)
            except Exception:
                power_w = None
            try:
                power_limit = round(pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0, 1)
            except Exception:
                try:
                    power_limit = round(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0, 1)
                except Exception:
                    power_limit = None
            gpus.append(
                {
                    "available": True,
                    "index": index,
                    "name": name,
                    "util_percent": round(util, 1),
                    "memory": memory,
                    "temperature_c": temp,
                    "power_w": power_w,
                    "power_limit_w": power_limit,
                }
            )
        return gpus
    except Exception:
        return None


def _parse_smi_number(raw: str) -> float | None:
    text = (raw or "").strip().lower()
    if not text or text in {"n/a", "[n/a]", "na"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _read_nvidia_smi() -> list[dict] | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return None
    gpus = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        name = parts[1] or f"GPU {index}"
        util = _parse_smi_number(parts[2]) or 0.0
        used = int(_parse_smi_number(parts[3]) or 0) if len(parts) > 3 else 0
        total = int(_parse_smi_number(parts[4]) or 0) if len(parts) > 4 else 0
        temp = _parse_smi_number(parts[5]) if len(parts) > 5 else None
        power = _parse_smi_number(parts[6]) if len(parts) > 6 else None
        limit = _parse_smi_number(parts[7]) if len(parts) > 7 else None
        gpus.append(
            {
                "available": True,
                "index": index,
                "name": name,
                "util_percent": round(util, 1),
                "memory": _with_percent(used, total),
                "temperature_c": int(temp) if temp is not None else None,
                "power_w": round(power, 1) if power is not None else None,
                "power_limit_w": round(limit, 1) if limit is not None else None,
            }
        )
    return gpus or None


def _read_sysfs_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _hwmon_value(device: Path, names: tuple[str, ...], scale: float = 1.0) -> float | None:
    hwmon = device / "hwmon"
    if not hwmon.is_dir():
        return None
    for mon in hwmon.glob("hwmon*"):
        for name in names:
            raw = _read_sysfs_int(mon / name)
            if raw is not None:
                return raw / scale
    return None


def _read_sysfs_gpus() -> list[dict]:
    if not DRM_ROOT.is_dir():
        return []
    gpus = []
    for card in sorted(DRM_ROOT.glob("card*")):
        if "-" in card.name:
            continue
        device = card / "device"
        if not device.is_dir():
            continue
        vendor = ""
        try:
            vendor = (device / "vendor").read_text(encoding="utf-8").strip().lower()
        except OSError:
            vendor = ""
        busy = _read_sysfs_int(device / "gpu_busy_percent")
        used = _read_sysfs_int(device / "mem_info_vram_used")
        total = _read_sysfs_int(device / "mem_info_vram_total")
        temp = _hwmon_value(device, ("temp1_input", "temp2_input"), 1000.0)
        power = _hwmon_value(device, ("power1_average", "power1_input"), 1_000_000.0)
        limit = _hwmon_value(device, ("power1_cap", "power1_max"), 1_000_000.0)
        if busy is None and used is None and temp is None and power is None:
            continue
        index = len(gpus)
        if vendor == "0x1002":
            name = "AMD GPU"
        elif vendor == "0x8086":
            name = "Intel GPU"
        else:
            name = card.name
        gpus.append(
            {
                "available": True,
                "index": index,
                "name": name,
                "util_percent": round(float(busy or 0), 1),
                "memory": _with_percent(int((used or 0) / 1024 / 1024), int((total or 0) / 1024 / 1024)),
                "temperature_c": int(temp) if temp is not None else None,
                "power_w": round(power, 1) if power is not None else None,
                "power_limit_w": round(limit, 1) if limit is not None else None,
            }
        )
    return gpus


def read_gpus() -> dict:
    nvidia = _read_pynvml()
    source = "pynvml"
    if nvidia is None:
        nvidia = _read_nvidia_smi()
        source = "nvidia-smi"
    if nvidia:
        return {"gpu_available": True, "source": source, "gpus": nvidia, "gpu": nvidia[0]}
    sysfs = _read_sysfs_gpus()
    if sysfs:
        vendor_source = "sysfs"
        return {"gpu_available": True, "source": vendor_source, "gpus": sysfs, "gpu": sysfs[0]}
    return _unavailable()
