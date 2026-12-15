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
    prime_network()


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


# Virtual / overlay interfaces excluded from the host throughput total unless
# they are the only ones present (so a container-only or Tailscale-only host
# still shows traffic).
_SKIP_IFACE_EXACT = frozenset({"lo", "lo0"})
_SKIP_IFACE_PREFIXES = ("docker", "veth", "br-", "tailscale", "loopback")

_net_prev: tuple[float, int, int] | None = None


def _iface_skipped(name: str) -> bool:
    lower = (name or "").strip().lower()
    if not lower or lower in _SKIP_IFACE_EXACT:
        return True
    return lower.startswith(_SKIP_IFACE_PREFIXES)


def _parse_proc_net_dev() -> dict[str, tuple[int, int]]:
    """bytes_recv, bytes_sent per interface from /proc/net/dev."""
    counters: dict[str, tuple[int, int]] = {}
    try:
        with open("/proc/net/dev", encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return counters
    for line in lines[2:]:
        if ":" not in line:
            continue
        name, rest = line.split(":", 1)
        parts = rest.split()
        if len(parts) < 9:
            continue
        try:
            counters[name.strip()] = (int(parts[0]), int(parts[8]))
        except ValueError:
            continue
    return counters


def _pernic_counters() -> dict[str, tuple[int, int]]:
    if psutil is not None:
        try:
            raw = psutil.net_io_counters(pernic=True) or {}
            out: dict[str, tuple[int, int]] = {}
            for name, stats in raw.items():
                out[str(name)] = (int(getattr(stats, "bytes_recv", 0) or 0), int(getattr(stats, "bytes_sent", 0) or 0))
            if out:
                return out
        except Exception:
            pass
    return _parse_proc_net_dev()


def _selected_ifaces(pernic: dict[str, tuple[int, int]]) -> list[str]:
    names = list(pernic.keys())
    physical = [name for name in names if not _iface_skipped(name)]
    return physical or names


def _net_totals() -> tuple[int, int, list[str]]:
    pernic = _pernic_counters()
    ifaces = _selected_ifaces(pernic)
    rx = tx = 0
    for name in ifaces:
        recv, sent = pernic.get(name, (0, 0))
        rx += recv
        tx += sent
    return rx, tx, ifaces

def prime_network() -> None:
    """Take a baseline counter reading so the first rate sample is not a huge delta."""
    global _net_prev
    rx, tx, _ifaces = _net_totals()
    _net_prev = (time.monotonic(), rx, tx)


def read_network() -> dict:
    """Live receive/transmit throughput in MB/s (1 MB = 1,000,000 bytes).

    Rates are computed from counter deltas since the previous call (the 1s
    telemetry sampler). Always available, independent of running jobs.
    """
    global _net_prev
    rx_total, tx_total, ifaces = _net_totals()
    now = time.monotonic()
    rx_bps = tx_bps = 0.0
    prev = _net_prev
    if prev is not None:
        prev_t, prev_rx, prev_tx = prev
        dt = now - prev_t
        if dt < 0.2 or dt > 15:
            # Too soon (prime then immediate snapshot) or a long gap (sleep):
            # keep a zero reading and refresh the baseline.
            _net_prev = (now, rx_total, tx_total)
            return {
                "rx_bytes_per_sec": 0.0,
                "tx_bytes_per_sec": 0.0,
                "rx_mb_per_sec": 0.0,
                "tx_mb_per_sec": 0.0,
                "interfaces": ifaces,
            }
        if rx_total >= prev_rx:
            rx_bps = (rx_total - prev_rx) / dt
        if tx_total >= prev_tx:
            tx_bps = (tx_total - prev_tx) / dt
    _net_prev = (now, rx_total, tx_total)
    rx_mbs = rx_bps / 1_000_000
    tx_mbs = tx_bps / 1_000_000
    return {
        "rx_bytes_per_sec": round(rx_bps, 1),
        "tx_bytes_per_sec": round(tx_bps, 1),
        "rx_mb_per_sec": round(rx_mbs, 5),
        "tx_mb_per_sec": round(tx_mbs, 5),
        "interfaces": ifaces,
    }


def read_cpu_temps() -> list[dict]:
    """v1.6.2j: CPU package temperatures from psutil (empty in most VMs)."""
    if psutil is None or not hasattr(psutil, "sensors_temperatures"):
        return []
    try:
        sensors = psutil.sensors_temperatures() or {}
    except Exception:  # noqa: BLE001
        return []
    found = []
    for chip in ("coretemp", "k10temp", "zenpower", "cpu_thermal"):
        for entry in sensors.get(chip, []) or []:
            label = str(getattr(entry, "label", "") or "")
            if chip != "coretemp" or label.lower().startswith("package"):
                found.append(entry)
    if not found:
        cores = [e for chip in ("coretemp", "k10temp") for e in (sensors.get(chip, []) or [])]
        if cores:
            found = [max(cores, key=lambda e: float(getattr(e, "current", 0) or 0))]
    out = []
    for i, entry in enumerate(found, 1):
        try:
            temp = float(entry.current)
        except (TypeError, ValueError):
            continue
        high = getattr(entry, "high", None)
        crit = getattr(entry, "critical", None)
        out.append({
            "label": f"CPU{i}" if len(found) > 1 else "CPU",
            "temp_c": round(temp, 1),
            "warn_c": float(high) if high else 70.0,
            "crit_c": float(crit) if crit else 85.0,
            "source": "host",
        })
    return out
