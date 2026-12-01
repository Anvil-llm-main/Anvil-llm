"""System metrics via psutil."""

from __future__ import annotations

import time

try:
    import psutil
except ImportError:  # pragma: no cover - installed in deploy
    psutil = None


def _bytes_to_gb(value: int) -> float:
    return round(value / (1024 ** 3), 2)


def prime_cpu() -> None:
    if psutil is not None:
        psutil.cpu_percent(interval=None)


def read_host() -> dict:
    if psutil is None:
        return {
            "cpu_percent": 0.0,
            "cpu_count": 0,
            "cpu_freq_mhz": None,
            "memory": {"used_gb": 0.0, "total_gb": 0.0, "percent": 0.0},
            "uptime_seconds": 0,
            "disk": {"path": "/", "used_gb": 0.0, "total_gb": 0.0, "percent": 0.0},
        }
    mem = psutil.virtual_memory()
    try:
        disk = psutil.disk_usage("/")
        disk_payload = {
            "path": "/",
            "used_gb": _bytes_to_gb(disk.used),
            "total_gb": _bytes_to_gb(disk.total),
            "percent": round(float(disk.percent), 1),
        }
    except OSError:
        disk_payload = {"path": "/", "used_gb": 0.0, "total_gb": 0.0, "percent": 0.0}
    freq = None
    try:
        info = psutil.cpu_freq()
        if info and info.current:
            freq = round(float(info.current), 0)
    except Exception:
        freq = None
    try:
        uptime = max(0, int(time.time() - psutil.boot_time()))
    except Exception:
        uptime = 0
    return {
        "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 1),
        "cpu_count": int(psutil.cpu_count() or 0),
        "cpu_freq_mhz": freq,
        "memory": {
            "used_gb": _bytes_to_gb(mem.used),
            "total_gb": _bytes_to_gb(mem.total),
            "percent": round(float(mem.percent), 1),
        },
        "uptime_seconds": uptime,
        "disk": disk_payload,
    }
