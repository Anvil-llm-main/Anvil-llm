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


def _status_kb(pid: int, field: str) -> int:
    try:
        with open(f"/proc/{int(pid)}/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return 0
    return 0


def model_mmap_bytes() -> int:
    """Resident file-backed pages (mmap'd GGUF weights) of the llama-server processes we run."""
    total = 0
    try:
        from backend.runner.llama import get_runner

        procs = list(get_runner()._procs.values())
    except Exception:  # noqa: BLE001
        return 0
    for proc in procs:
        if getattr(proc, "returncode", None) is None and getattr(proc, "pid", None):
            total += _status_kb(proc.pid, "RssFile") * 1024
    return total


def memory_breakdown(mem=None) -> dict:
    """System memory plus the Linux page cache split (v1.5.1 RAM card).

    llama-server mmaps GGUF weights, so they show up as page cache ("Cached") rather than
    "used" memory. Reporting Cached/Buffers and the model's resident mmap pages explains
    why RAM can look nearly empty while a 17 GB model is loaded.
    """
    mem = mem if mem is not None else psutil.virtual_memory()
    cached = int(getattr(mem, "cached", 0) or 0)
    buffers = int(getattr(mem, "buffers", 0) or 0)
    available = int(getattr(mem, "available", 0) or 0)
    mmap = model_mmap_bytes()
    return {
        "used_gb": _bytes_to_gb(mem.used),
        "total_gb": _bytes_to_gb(mem.total),
        "percent": round(float(mem.percent), 1),
        "available_gb": _bytes_to_gb(available),
        "cached_gb": _bytes_to_gb(cached + buffers),
        "buffers_gb": _bytes_to_gb(buffers),
        "model_mmap_gb": _bytes_to_gb(mmap),
    }


def read_host() -> dict:
    if psutil is None:
        return {
            "cpu_percent": 0.0,
            "cpu_count": 0,
            "cpu_freq_mhz": None,
            "memory": {"used_gb": 0.0, "total_gb": 0.0, "percent": 0.0, "available_gb": 0.0, "cached_gb": 0.0,
                       "buffers_gb": 0.0, "model_mmap_gb": 0.0},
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
        "memory": memory_breakdown(mem),
        "uptime_seconds": uptime,
        "disk": disk_payload,
    }
