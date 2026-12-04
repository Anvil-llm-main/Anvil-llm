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


def model_server_pids() -> list[int]:
    """PIDs of the llama-server processes Anvil-LLM runs, including re-attached ones.

    v1.5.5: after a zero-downtime self-update the dashboard re-attaches to llama-server by
    PID (no Process handle), so those PIDs must count too or "Model mmap" reads 0.0 GB.
    """
    pids: list[int] = []
    try:
        from backend.runner.llama import get_runner

        runner = get_runner()
        for proc in list(getattr(runner, "_procs", {}).values()):
            if getattr(proc, "returncode", None) is None and getattr(proc, "pid", None):
                pids.append(int(proc.pid))
        for pid in list(getattr(runner, "_attached", {}).values()):
            if pid:
                pids.append(int(pid))
    except Exception:  # noqa: BLE001
        return []
    seen: set[int] = set()
    return [pid for pid in pids if not (pid in seen or seen.add(pid))]


def _model_memory(field: str) -> int:
    return sum(_status_kb(pid, field) * 1024 for pid in model_server_pids())


def model_mmap_bytes() -> int:
    """Resident file-backed pages (mmap'd GGUF weights) of the llama-server processes we run."""
    return _model_memory("RssFile")


def model_rss_bytes() -> int:
    """Total resident memory of our llama-server processes (weights + KV cache + buffers).

    With ``--no-mmap`` / ``--mlock`` the weights are anonymous memory, so RssFile alone
    reads ~0 while the model really holds many GB; VmRSS covers both cases.
    """
    return _model_memory("VmRSS")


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
    rss = model_rss_bytes()
    return {
        "used_gb": _bytes_to_gb(mem.used),
        "total_gb": _bytes_to_gb(mem.total),
        "percent": round(float(mem.percent), 1),
        "available_gb": _bytes_to_gb(available),
        "cached_gb": _bytes_to_gb(cached + buffers),
        "buffers_gb": _bytes_to_gb(buffers),
        "model_mmap_gb": _bytes_to_gb(mmap),
        "model_rss_gb": _bytes_to_gb(max(rss, mmap)),
    }


def read_host() -> dict:
    if psutil is None:
        return {
            "cpu_percent": 0.0,
            "cpu_count": 0,
            "cpu_freq_mhz": None,
            "memory": {"used_gb": 0.0, "total_gb": 0.0, "percent": 0.0, "available_gb": 0.0, "cached_gb": 0.0,
                       "buffers_gb": 0.0, "model_mmap_gb": 0.0, "model_rss_gb": 0.0},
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
