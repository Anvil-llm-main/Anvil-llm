"""Model-load progress for llama-server starts, with live upload tracking for cluster (RPC) loads.

When a server is split over RPC workers, the first load after a worker cache clear sends the
model over the network. llama-server prints nothing during that time, so the UI used to look
hung. This module watches two things and turns them into a stage, a progress figure and per-worker
upload speed:

* the llama-server log file (stage markers, and the exact per-worker buffer sizes when printed);
* the TCP sockets from the llama-server process to each worker (``ss -tin``: ``bytes_acked`` per
  connection, readable without root for our own process).

Nothing here is tied to a particular host. If ``ss`` is missing or unreadable the tracker falls
back to stage-only feedback.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import socket
import time
from pathlib import Path
from typing import Any

MIB = 1024 * 1024
STALL_SECONDS = 30.0
# Below this speed an upload is considered idle (protocol chatter, not tensor data).
ACTIVE_BYTES_PER_SEC = 128 * 1024
# Enough bytes to be more than the RPC handshake and tensor-hash checks.
UPLOAD_MIN_BYTES = 2 * MIB
POLL_SECONDS = 1.0
RATE_WINDOW = 5.0

STAGES = ("starting", "connecting", "uploading", "loading", "warming", "ready", "failed")
STAGE_TEXT = {
    "starting": "Starting llama-server",
    "connecting": "Connecting to workers",
    "uploading": "Uploading model to workers",
    "loading": "Loading layers",
    "warming": "Warming up",
    "ready": "Ready",
    "failed": "Failed",
}

_BUFFER_RE = re.compile(r"(RPC\d*)(?:\[([^\]]+)\])?\s+model buffer size\s*=\s*([\d.]+)\s*MiB", re.I)
_LOADING_MARKERS = ("load_tensors", "offloading ", "offloaded ", "model buffer size")
_POST_LOAD_MARKERS = ("llama_context:", "llama_kv_cache", "kv cache", "compute buffer size", "graph_reserve", "sched_reserve", "warming up")
_WARMING_MARKERS = ("warming up",)
_READY_MARKERS = ("server is listening", "all slots are idle", "model loaded")


def model_bytes(model: str) -> int:
    """File size of the model, summing every part of a split GGUF."""
    path = Path(model or "")
    try:
        from backend.models.shards import inspect_set

        info = inspect_set(path)
        if info and info.get("total_size"):
            return int(info["total_size"])
    except Exception:  # noqa: BLE001
        pass
    try:
        return int(path.stat().st_size)
    except OSError:
        return 0


def _resolve_ips(host: str) -> set[str]:
    ips = {host}
    try:
        for item in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP):
            ips.add(str(item[4][0]))
    except OSError:
        pass
    return ips


def _split_endpoint(endpoint: str) -> tuple[str, int]:
    text = (endpoint or "").strip()
    if text.startswith("["):
        host, _, rest = text[1:].partition("]")
        return host, int(rest.lstrip(":") or 0)
    host, _, port = text.rpartition(":")
    try:
        return host, int(port)
    except ValueError:
        return text, 0


def _split_addr(addr: str) -> tuple[str, int]:
    """'1.2.3.4:50052', '[::1]:5' or '[::ffff:1.2.3.4]:5' -> (ip, port)."""
    host, port = _split_endpoint(addr)
    if host.lower().startswith("::ffff:"):
        host = host[7:]
    return host, port


def ss_available() -> bool:
    return shutil.which("ss") is not None


def parse_ss(text: str) -> list[dict[str, Any]]:
    """Parse ``ss -tinp`` output into one dict per socket (peer, pid list, bytes_acked, bytes_sent)."""
    sockets: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw in text.splitlines():
        if not raw.strip():
            continue
        if not raw[0].isspace():
            # [State] Recv-Q Send-Q Local Peer [users:(...)] — the State column is absent with -H and a
            # state filter on some ss versions, so take the last address before the process list.
            parts = re.sub(r"\s*users:\(.*$", "", raw).split()
            if len(parts) < 4 or ":" not in parts[-1]:
                current = None
                continue
            peer = parts[-1]
            pids = {int(pid) for pid in re.findall(r"pid=(\d+)", raw)}
            current = {"peer": _split_addr(peer), "pids": pids, "acked": 0, "sent": 0}
            sockets.append(current)
            continue
        if current is None:
            continue
        acked = re.search(r"\bbytes_acked:(\d+)", raw)
        sent = re.search(r"\bbytes_sent:(\d+)", raw)
        if acked:
            current["acked"] = int(acked.group(1))
        if sent:
            current["sent"] = int(sent.group(1))
    return sockets


async def read_sockets() -> list[dict[str, Any]] | None:
    """Established TCP sockets with byte counters, or None when ``ss`` cannot be used."""
    if not ss_available():
        return None
    try:
        proc = await asyncio.create_subprocess_exec(
            "ss", "-tinpHn", "state", "established",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=4.0)
    except (OSError, asyncio.TimeoutError):
        return None
    if proc.returncode not in (0, None):
        return None
    return parse_ss(out.decode("utf-8", "replace"))


def descendants(pid: int) -> set[int]:
    """The process and its children (llama-server does not fork, but stay safe)."""
    found = {pid}
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            if ppid == pid:
                found.add(int(entry.name))
    except OSError:
        pass
    return found


class _Worker:
    def __init__(self, endpoint: str, name: str) -> None:
        self.endpoint = endpoint
        self.name = name or endpoint
        host, self.port = _split_endpoint(endpoint)
        self.ips: set[str] = set()
        self.host = host
        self.sent = 0
        self.expected = 0
        self.exact = False
        self.samples: list[tuple[float, int]] = []
        self.last_move = time.monotonic()
        self.connected = False
        self.peak_rate = 0.0

    def rate(self, now: float) -> float:
        window = [(t, b) for t, b in self.samples if now - t <= RATE_WINDOW]
        if len(window) < 2:
            return 0.0
        (t0, b0), (t1, b1) = window[0], window[-1]
        if t1 <= t0:
            return 0.0
        return max(0.0, (b1 - b0) / (t1 - t0))


class LoadTracker:
    """One per llama-server start. Call ``await poll(...)`` about once a second."""

    def __init__(self, endpoints: list[str], names: list[str], model: str, log_file: Path | None, pid: int | None, log_offset: int | None = None) -> None:
        self.started = time.monotonic()
        self.pid = pid
        self.log_file = log_file
        self.log_offset = 0
        if log_offset is not None:
            self.log_offset = log_offset
        elif log_file is not None:
            try:
                self.log_offset = log_file.stat().st_size
            except OSError:
                self.log_offset = 0
        self.workers = [_Worker(ep, names[i] if i < len(names) else "") for i, ep in enumerate(endpoints)]
        self.model_size = model_bytes(model)
        self.stage = "starting"
        self.stall = False
        self.log_seen_loading = False
        self.log_seen_post = False
        self.log_seen_warming = False
        self.log_seen_ready = False
        self.ss_ok: bool | None = None
        self.progress = 0
        self._last_poll = 0.0
        self._resolved = False
        self._pids: set[int] = {pid} if pid else set()
        self._cache_flag: dict[str, bool] = {}

    # -- log ------------------------------------------------------------------------------
    def _read_log(self) -> str:
        if self.log_file is None:
            return ""
        try:
            with open(self.log_file, "rb") as handle:
                handle.seek(0, 2)
                if handle.tell() < self.log_offset:
                    self.log_offset = 0
                handle.seek(self.log_offset)
                chunk = handle.read(1 << 20)
                self.log_offset += len(chunk)
                return chunk.decode("utf-8", "replace")
        except OSError:
            return ""

    def _scan_log(self, text: str) -> None:
        for line in text.splitlines():
            low = line.lower()
            match = _BUFFER_RE.search(line)
            if match:
                wanted = int(float(match.group(3)) * MIB)
                target = None
                if match.group(2):
                    for worker in self.workers:
                        if match.group(2) == worker.endpoint or _split_addr(match.group(2)) == (worker.host, worker.port):
                            target = worker
                            break
                else:
                    digits = re.sub(r"\D", "", match.group(1))
                    if digits and int(digits) < len(self.workers):
                        target = self.workers[int(digits)]
                if target is not None:
                    target.expected = wanted
                    target.exact = True
            if any(marker in low for marker in _LOADING_MARKERS):
                self.log_seen_loading = True
            if any(marker in low for marker in _POST_LOAD_MARKERS):
                self.log_seen_post = True
            if any(marker in low for marker in _WARMING_MARKERS):
                self.log_seen_warming = True
            if any(marker in low for marker in _READY_MARKERS):
                self.log_seen_ready = True

    # -- sockets --------------------------------------------------------------------------
    async def _scan_sockets(self, now: float) -> None:
        if not self.workers:
            return
        if not self._resolved:
            for worker in self.workers:
                worker.ips = await asyncio.to_thread(_resolve_ips, worker.host)
            self._resolved = True
        if self.pid:
            self._pids = await asyncio.to_thread(descendants, self.pid)
        sockets = await read_sockets()
        if sockets is None:
            self.ss_ok = False
            return
        self.ss_ok = True
        have_pid_info = any(item["pids"] for item in sockets)
        for worker in self.workers:
            total = 0
            seen = False
            for item in sockets:
                ip, port = item["peer"]
                if port != worker.port or ip not in worker.ips:
                    continue
                # Only count our own llama-server's sockets when the kernel shows owners;
                # otherwise (not our process / no permission) the peer address is all we have.
                if item["pids"] and not (item["pids"] & self._pids):
                    continue
                if not item["pids"] and have_pid_info and self.pid:
                    continue
                seen = True
                total += int(item["acked"] or item["sent"])
            worker.connected = seen
            if seen:
                if total > worker.sent:
                    worker.last_move = now
                worker.sent = max(worker.sent, total)
                worker.samples.append((now, worker.sent))
                worker.samples = [(t, b) for t, b in worker.samples if now - t <= RATE_WINDOW * 2]
                worker.peak_rate = max(worker.peak_rate, worker.rate(now))

    # -- state ----------------------------------------------------------------------------
    def _expected_for(self, worker: _Worker) -> tuple[int, bool]:
        if worker.exact and worker.expected:
            return worker.expected, True
        return self.model_size, False

    def _uploading_now(self, now: float) -> bool:
        return any(w.rate(now) >= ACTIVE_BYTES_PER_SEC for w in self.workers)

    async def poll(self, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if not force and now - self._last_poll < POLL_SECONDS:
            return self.snapshot(now)
        self._last_poll = now
        self._scan_log(await asyncio.to_thread(self._read_log))
        if self.workers:
            await self._scan_sockets(now)
        return self._advance(now)

    def _advance(self, now: float) -> dict[str, Any]:
        stage = "starting"
        any_connected = any(w.connected for w in self.workers)
        moved = any(w.sent >= UPLOAD_MIN_BYTES for w in self.workers)
        uploading = self._uploading_now(now)
        past_upload = self.log_seen_post or self.log_seen_warming or self.log_seen_ready
        stall = False
        if self.log_seen_warming:
            stage = "warming"
        elif past_upload:
            stage = "loading"
        elif self.workers:
            if uploading:
                stage = "uploading"
            elif moved:
                # Data went out earlier but nothing is moving now.
                stage = "uploading"
                idle = min(now - w.last_move for w in self.workers if w.sent >= UPLOAD_MIN_BYTES)
                done = all(self._worker_done(w) for w in self.workers if w.sent >= UPLOAD_MIN_BYTES)
                if idle >= STALL_SECONDS and not done:
                    stall = True
                elif done:
                    stage = "loading"
            elif any_connected or self.log_seen_loading:
                stage = "loading"
            else:
                stage = "connecting" if now - self.started >= 3.0 else "starting"
        elif self.log_seen_loading:
            stage = "loading"
        # Never step backwards (a stray log line must not make the bar jump).
        if STAGES.index(stage) < STAGES.index(self.stage) and self.stage in {"loading", "warming"}:
            stage = self.stage
        self.stage = stage
        self.stall = stall
        self._set_progress(now)
        return self.snapshot(now)

    def _worker_done(self, worker: _Worker) -> bool:
        expected, exact = self._expected_for(worker)
        if not expected:
            return False
        # Exact share known: done at ~98%. Only an upper bound known: we can't tell, so never "done"
        # by size alone (callers then rely on log markers to leave the upload stage).
        return exact and worker.sent >= expected * 0.98

    def _set_progress(self, now: float) -> None:
        stage = self.stage
        if stage == "starting":
            value = 2
        elif stage == "connecting":
            value = 5
        elif stage == "uploading":
            sent = sum(w.sent for w in self.workers)
            total = sum(self._expected_for(w)[0] for w in self.workers) or 0
            if total:
                value = 5 + int(85 * min(1.0, sent / total))
            else:
                value = max(self.progress, 10)
        elif stage == "loading":
            value = 92
        elif stage == "warming":
            value = 97
        else:
            value = 100
        self.progress = max(self.progress, min(99, value))

    def has_bar(self) -> bool:
        return bool(self.workers)

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now is None else now
        workers = []
        total_sent = 0
        total_expected = 0
        total_rate = 0.0
        all_exact = bool(self.workers)
        for worker in self.workers:
            expected, exact = self._expected_for(worker)
            rate = worker.rate(now) if self.stage == "uploading" else 0.0
            remaining = max(0, expected - worker.sent) if expected else 0
            eta = int(remaining / rate) if rate >= ACTIVE_BYTES_PER_SEC and remaining else None
            if exact and worker.sent >= expected * 0.98:
                state = "done"
            elif self.stage in {"loading", "warming", "ready"} and worker.sent < UPLOAD_MIN_BYTES:
                state = "cached"
            elif rate >= ACTIVE_BYTES_PER_SEC:
                state = "uploading"
            elif self.stall and worker.sent >= UPLOAD_MIN_BYTES:
                state = "stalled"
            elif worker.connected:
                state = "connected"
            else:
                state = "waiting"
            workers.append({
                "endpoint": worker.endpoint,
                "name": worker.name,
                "sent": int(worker.sent),
                "expected": int(expected),
                "expected_exact": bool(exact),
                "rate": int(rate),
                "eta": eta,
                "state": state,
            })
            total_sent += worker.sent
            total_expected += expected
            total_rate += rate
            all_exact = all_exact and exact
        remaining_total = max(0, total_expected - total_sent)
        return {
            "stage": self.stage,
            "stage_text": STAGE_TEXT.get(self.stage, self.stage),
            "stalled": bool(self.stall),
            "rpc": bool(self.workers),
            "tracking": self.ss_ok if self.workers else None,
            "workers": workers,
            "sent": int(total_sent),
            "expected": int(total_expected),
            "expected_exact": bool(all_exact),
            "model_size": int(self.model_size),
            "rate": int(total_rate),
            "eta": int(remaining_total / total_rate) if total_rate >= ACTIVE_BYTES_PER_SEC and remaining_total else None,
            "elapsed": int(now - self.started),
            "progress": int(self.progress),
        }


def status_line(snap: dict[str, Any], model_label: str) -> str:
    """One readable line for the existing status_text field."""
    stage = snap.get("stage") or "starting"
    text = snap.get("stage_text") or STAGE_TEXT.get(stage, "Loading")
    if snap.get("stalled"):
        return f"{text}: no data sent for {int(STALL_SECONDS)} s — check the worker"
    if stage == "uploading" and snap.get("sent"):
        sent = snap["sent"] / MIB
        expected = snap.get("expected") or 0
        if expected:
            bound = "" if snap.get("expected_exact") else "up to "
            return f"{text} · {sent:,.0f} of {bound}{expected / MIB:,.0f} MB"
        return f"{text} · {sent:,.0f} MB sent"
    return f"{text} · {model_label}" if model_label else text
