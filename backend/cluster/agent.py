#!/usr/bin/env python3
"""anvil-worker: the light Anvil-LLM cluster worker agent (Stage 4c-5).

Stdlib only, single file, so a worker needs nothing but Python 3.8+. It:

* joins an Anvil-LLM master with the master's address + join token,
* runs llama.cpp's ``rpc-server`` (the same llama.cpp build as the master; downloaded if
  missing) and restarts it if it crashes,
* sends a heartbeat with telemetry (CPU, RAM, GPUs, rpc-server state) every few seconds,
* can also supervise a local ``llama-server`` on this machine and advertise it to the master,
* serves a small local status page (default http://<worker>:50070/).

Run with no arguments for the guided menu:
  1) Add this worker to a master   2) Remove it from the master   3) Uninstall   4) Status
  5) Configure a local llama-server   6) Autostart at logon (on / off)   7) Change cache/data drive

Setup asks whether the worker should start automatically when you log in (default No).
``anvil-worker autostart on|off|status`` changes or shows that later. Without autostart, setup
starts the worker in the background for this session; run ``anvil-worker run`` to start it again.

``anvil-worker cache-dir [PATH] [--move]`` shows or changes where the RPC tensor cache (and new
llama.cpp downloads) are kept, for example on another drive. Setup also asks, or takes ``--cache-dir PATH``.

Non-interactive: ``anvil-worker setup --master https://192.168.1.143 --token anvj_… [--insecure]``.

Workers are free; Cluster Control on the master needs a Pro licence.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import html
import json
import os
import platform
import re
import secrets
import shutil
import signal
import struct
import socket
import ssl
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if os.name == "nt":
    # A worker started in the background has no console, so every child
    # process (rpc-server, netstat, schtasks, powershell...) would otherwise
    # pop up its own cmd window. Hide them unless a caller sets flags itself.
    _CREATE_NO_WINDOW = 0x08000000
    _OrigPopen = subprocess.Popen

    class _HiddenPopen(_OrigPopen):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            if not kwargs.get("creationflags"):
                kwargs["creationflags"] = _CREATE_NO_WINDOW
            super().__init__(*args, **kwargs)

    subprocess.Popen = _HiddenPopen  # type: ignore[misc]

AGENT_VERSION = "1.3.2"  # 1.3.2: no local rpc-server probe while a peer is connected (v1.6.2f)  # 1.3.1: Windows worker folder = the folder anvil-worker.bat runs from (v1.6.1c)  # 1.3.0: rpc-server auto-update to the master build, "copy_model" (v1.6.1)  # 1.2.0: understands the master's "clear_cache" command (v1.5.10i)
DEFAULT_RPC_PORT = 50052
DEFAULT_AGENT_PORT = 50070
LLAMA_REPO = os.environ.get("ANVIL_LLAMA_REPO", "ggml-org/llama.cpp")
GITHUB_API = os.environ.get("ANVIL_GITHUB_API", "https://api.github.com").rstrip("/")
SERVICE_NAME = "anvil-worker"
SERVICE_USER = "anvil-worker"
TASK_NAME = "Anvil-Worker"
RPC_SERVER_NAMES = ("ggml-rpc-server.exe", "ggml-rpc-server", "rpc-server.exe", "rpc-server")
LLAMA_SERVER_NAMES = ("llama-server.exe", "llama-server")
DEFAULT_SERVER_PORT = 8081
DEFAULT_SERVER_NGL = 99
DEFAULT_SERVER_CTX = 8192
FIREWALL_SERVER_RULE = "Anvil-Worker llama-server"
EXCLUDE_TOKENS = ("cuda", "rocm", "hip", "sycl", "openvino", "kleidiai", "musa", "cann", "s390x", "xcframework")


# ---------------------------------------------------------------------------------------
# paths + config
# ---------------------------------------------------------------------------------------
def is_windows() -> bool:
    return os.name == "nt"


def is_root() -> bool:
    if is_windows():
        try:
            import ctypes
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:  # noqa: BLE001
            return False
    return hasattr(os, "geteuid") and os.geteuid() == 0


def home_dir() -> Path:
    override = os.environ.get("ANVIL_WORKER_HOME")
    if override:
        return Path(override).expanduser()
    if is_windows():
        # v1.6.1c: on Windows the worker lives in the folder anvil-worker.bat was run from.
        # anvil-worker.ps1 passes that folder in ANVIL_WORKER_HOME (above). Without it, use the
        # folder this agent script is in. Old installs used %LOCALAPPDATA%\Anvil-Worker; see
        # migrate_legacy_windows_home().
        return Path(__file__).resolve().parent
    if is_root() or Path("/opt/anvil-worker/anvil_worker.py").exists():
        return Path("/opt/anvil-worker")
    return Path.home() / ".local" / "share" / "anvil-worker"


def legacy_windows_home() -> Path | None:
    """Where Windows workers lived before v1.6.1c: %LOCALAPPDATA%\\Anvil-Worker."""
    if not is_windows():
        return None
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Anvil-Worker"


_legacy_checked = False


def migrate_legacy_windows_home() -> None:
    """Copy an old %LOCALAPPDATA%\\Anvil-Worker\\config.json into the new worker folder once.

    Only when the new folder has no config.json yet, so an existing worker keeps its id and
    secret. The old folder is never deleted or changed. When the copied config does not say
    where the big files are (data_dir / rpc_cache_dir) and the old folder has a llama.cpp
    download or an RPC cache, point it at the old folder so nothing is downloaded again.
    """
    global _legacy_checked
    if _legacy_checked or not is_windows() or os.environ.get("ANVIL_WORKER_CONFIG"):
        return
    _legacy_checked = True
    legacy = legacy_windows_home()
    if legacy is None:
        return
    home = home_dir()
    try:
        if _same_path(legacy, home):
            return
        legacy_config = legacy / "config.json"
        new_config = home / "config.json"
        if not legacy_config.is_file() or new_config.exists():
            return
        cfg = json.loads(legacy_config.read_text())
        if not isinstance(cfg, dict):
            return
    except (OSError, ValueError):
        return
    try:
        if not cfg.get("data_dir") and ((legacy / "llama").is_dir() or (legacy / "rpc-cache").is_dir()):
            cfg["data_dir"] = str(legacy)
        if not cfg.get("rpc_cache_dir") and (legacy / "rpc-cache").is_dir():
            cfg["rpc_cache_dir"] = str(legacy / "rpc-cache")
        home.mkdir(parents=True, exist_ok=True)
        tmp = new_config.with_suffix(".migrating")
        tmp.write_text(json.dumps(cfg, indent=2))
        os.replace(tmp, new_config)
        print(f"Copied the existing worker settings from {legacy} to {home} (the old folder was left as it is).", flush=True)
    except OSError:
        pass


def config_path() -> Path:
    override = os.environ.get("ANVIL_WORKER_CONFIG")
    if override:
        return Path(override).expanduser()
    if os.environ.get("ANVIL_WORKER_HOME") or is_windows():
        return home_dir() / "config.json"
    if is_root() or Path("/etc/anvil-worker/config.json").exists():
        return Path("/etc/anvil-worker/config.json")
    return Path.home() / ".config" / "anvil-worker" / "config.json"


def load_config() -> dict:
    migrate_legacy_windows_home()
    try:
        data = json.loads(config_path().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(cfg: dict) -> None:
    migrate_legacy_windows_home()
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True))
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    if is_root():
        _chown_service_user(path)


def _chown_service_user(path: Path) -> None:
    try:
        import pwd

        entry = pwd.getpwnam(SERVICE_USER)
        os.chown(path, entry.pw_uid, entry.pw_gid)
    except (KeyError, ImportError, OSError):
        pass


def joined(cfg: dict) -> bool:
    return bool(cfg.get("master") and cfg.get("worker_id") and cfg.get("secret"))


# ---------------------------------------------------------------------------------------
# HTTP to the master
# ---------------------------------------------------------------------------------------
class MasterError(Exception):
    def __init__(self, status: int, message: str, payload: object = None):
        super().__init__(message)
        self.status = status
        self.payload = payload


def _normalize_fingerprint(value: str) -> str:
    return "".join(ch for ch in str(value or "").upper() if ch in "0123456789ABCDEF")


def _peer_fingerprint(host: str, port: int, timeout: float = 10.0) -> str:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with socket.create_connection((host, port), timeout=timeout) as sock:
        with ctx.wrap_socket(sock, server_hostname=host) as wrapped:
            der = wrapped.getpeercert(binary_form=True) or b""
    return hashlib.sha256(der).hexdigest().upper()


def _assert_master_fingerprint(cfg: dict) -> None:
    expected = _normalize_fingerprint(cfg.get("fingerprint") or "")
    if not expected:
        return
    parsed = urllib.parse.urlparse(str(cfg.get("master") or ""))
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    got = _peer_fingerprint(host, port)
    if got != expected:
        raise MasterError(0, "master certificate fingerprint did not match; refusing to join")


def _ssl_context(cfg: dict):
    if cfg.get("ca_file") and not cfg.get("fingerprint"):
        return ssl.create_default_context(cafile=cfg["ca_file"])
    if cfg.get("fingerprint"):
        # Pin the certificate on this connection. Hostname / IP need not match,
        # because workers join by LAN IP or Tailscale name.
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    if cfg.get("insecure"):
        # Already-joined workers from before fingerprint pinning keep working.
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    return ssl.create_default_context()


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    fingerprint = ""

    def connect(self):
        super().connect()
        expected = _normalize_fingerprint(self.fingerprint)
        if not expected:
            return
        der = self.sock.getpeercert(binary_form=True) or b""
        got = hashlib.sha256(der).hexdigest().upper()
        if got != expected:
            self.close()
            raise ssl.SSLError("master certificate fingerprint did not match")


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, fingerprint: str, context):
        super().__init__(context=context)
        self.fingerprint = fingerprint

    def https_open(self, req):
        fingerprint = self.fingerprint

        def _conn(host, **kwargs):
            conn = _PinnedHTTPSConnection(host, context=self._context, **kwargs)
            conn.fingerprint = fingerprint
            return conn

        return self.do_open(_conn, req)


def master_request(cfg: dict, method: str, path: str, body: dict | None = None, *, auth: bool = True, timeout: float = 10.0) -> dict:
    url = str(cfg.get("master") or "").rstrip("/") + path
    data = json.dumps(body or {}).encode() if body is not None else None
    headers = {"Content-Type": "application/json", "User-Agent": f"anvil-worker/{AGENT_VERSION}"}
    if auth:
        headers["X-Anvil-Worker"] = str(cfg.get("worker_id") or "")
        headers["Authorization"] = f"Bearer {cfg.get('secret') or ''}"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    kwargs = {"timeout": timeout}
    opener = None
    if url.startswith("https://"):
        ctx = _ssl_context(cfg)
        kwargs["context"] = ctx
        if cfg.get("fingerprint"):
            opener = urllib.request.build_opener(_PinnedHTTPSHandler(str(cfg.get("fingerprint") or ""), ctx))
    try:
        if opener is not None:
            kwargs.pop("context", None)
            opened = opener.open(request, timeout=timeout)
        else:
            opened = urllib.request.urlopen(request, **kwargs)  # noqa: S310 (master URL is user-chosen)
        with opened as response:
            raw = response.read()
            return json.loads(raw.decode() or "{}")
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read().decode() or "{}")
        except Exception:  # noqa: BLE001
            payload = {}
        detail = payload.get("detail") if isinstance(payload, dict) else None
        message = detail.get("message") if isinstance(detail, dict) else detail
        raise MasterError(exc.code, str(message or exc.reason), payload) from None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        raise MasterError(0, f"could not reach the master at {cfg.get('master')}: {reason}") from None


def normalize_master(value: str) -> str:
    text = str(value or "").strip().rstrip("/")
    if not text:
        return ""
    if not re.match(r"^https?://", text):
        text = "https://" + text
    return text


def local_ip_towards(master: str) -> str:
    """The address this machine uses to reach the master (what the master should dial)."""
    host = urllib.parse.urlparse(master).hostname or "8.8.8.8"
    try:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        with socket.socket(family, socket.SOCK_DGRAM) as sock:
            sock.connect((host, 9))
            return sock.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return ""


def machine_id() -> str:
    if is_windows():
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as key:
                text, _ = winreg.QueryValueEx(key, "MachineGuid")
                if text:
                    return hashlib.sha256(str(text).encode()).hexdigest()[:32]
        except OSError:
            pass
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            text = Path(path).read_text().strip()
            if text:
                return hashlib.sha256(text.encode()).hexdigest()[:32]
        except OSError:
            continue
    return hashlib.sha256(socket.gethostname().encode()).hexdigest()[:32]


# ---------------------------------------------------------------------------------------
# telemetry
# ---------------------------------------------------------------------------------------
_CPU_PREV: tuple[int, int] | None = None


def _cpu_times_windows() -> tuple[int, int] | None:
    import ctypes
    from ctypes import wintypes

    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None

    def quad(ft: FILETIME) -> int:
        return (ft.dwHighDateTime << 32) + ft.dwLowDateTime

    idle_t, kernel_t, user_t = quad(idle), quad(kernel), quad(user)
    # Kernel time includes idle time on Windows.
    return kernel_t + user_t, idle_t


def _cpu_times() -> tuple[int, int] | None:
    if is_windows():
        try:
            return _cpu_times_windows()
        except (OSError, AttributeError, ValueError):
            return None
    try:
        parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
        values = [int(x) for x in parts]
    except (OSError, ValueError, IndexError):
        return None
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


def cpu_percent() -> float | None:
    global _CPU_PREV
    now = _cpu_times()
    if now is None:
        return None
    prev, _CPU_PREV = _CPU_PREV, now
    if prev is None:
        return None
    total = now[0] - prev[0]
    idle = now[1] - prev[1]
    return round(100.0 * (total - idle) / total, 1) if total > 0 else 0.0


def _meminfo_windows() -> dict:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return {}
    total = int(stat.ullTotalPhys)
    available = int(stat.ullAvailPhys)
    return {"ram_total": total, "ram_used": max(0, total - available), "ram_available": available}


def meminfo() -> dict:
    if is_windows():
        try:
            return _meminfo_windows()
        except (OSError, AttributeError, ValueError):
            return {}
    out: dict = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            out[key] = int(rest.strip().split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        return {}
    total = out.get("MemTotal", 0)
    available = out.get("MemAvailable", out.get("MemFree", 0))
    return {"ram_total": total, "ram_used": max(0, total - available), "ram_available": available}


def nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe")
    if exe:
        return exe
    if is_windows():
        roots = [
            Path(os.environ.get("ProgramW6432") or r"C:\Program Files") / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
            Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "nvidia-smi.exe",
        ]
        for path in roots:
            if path.is_file():
                return str(path)
    return None


def gpu_stats() -> list[dict]:
    exe = nvidia_smi()
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in proc.stdout.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 6:
            continue

        def num(value: str):
            try:
                return float(value)
            except ValueError:
                return None

        gpus.append({
            "index": int(num(cols[0]) or 0), "name": cols[1], "util": num(cols[2]),
            "vram_used": int((num(cols[3]) or 0) * 1024 * 1024), "vram_total": int((num(cols[4]) or 0) * 1024 * 1024),
            "temp": num(cols[5]),
            "power_w": num(cols[6]) if len(cols) > 6 else None,
            "power_limit_w": num(cols[7]) if len(cols) > 7 else None,
        })
    return gpus


def _cpu_model() -> str:
    if is_windows():
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return str(value or "").strip()
        except OSError:
            return (platform.processor() or "").strip()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def host_info() -> dict:
    cpu_model = _cpu_model()
    gpus = gpu_stats()
    return {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count() or 1,
        "ram_total": meminfo().get("ram_total", 0),
        "gpus": [{"name": g["name"], "vram_total": g["vram_total"]} for g in gpus],
        "agent_version": AGENT_VERSION,
        "python": platform.python_version(),
    }


def telemetry() -> dict:
    mem = meminfo()
    try:
        load = list(os.getloadavg())
    except (OSError, AttributeError):
        load = []
    return {"cpu_percent": cpu_percent(), **mem, "load": load, "gpus": gpu_stats(), "ts": time.time()}


# ---------------------------------------------------------------------------------------
# llama.cpp rpc-server: find, download, supervise
# ---------------------------------------------------------------------------------------
def _is_rpc_server(path: Path) -> bool:
    return path.is_file() and path.name.lower() in {n.lower() for n in RPC_SERVER_NAMES}


def _rpc_servers_under(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob("*") if _is_rpc_server(path))


def _executable(path: Path) -> bool:
    if not path.is_file():
        return False
    if is_windows():
        return path.suffix.lower() in {".exe", ".bat", ".cmd"} or _is_rpc_server(path)
    return os.access(path, os.X_OK)


def find_rpc_server(cfg: dict | None = None) -> Path | None:
    cfg = cfg or {}
    candidates: list[Path] = []
    for value in (os.environ.get("ANVIL_RPC_SERVER"), cfg.get("rpc_server")):
        if value:
            candidates.append(Path(value).expanduser())
    build = str(cfg.get("llama_build") or "")
    for llama_dir in llama_roots(cfg):
        if build and (llama_dir / build).is_dir():
            candidates.extend(_rpc_servers_under(llama_dir / build))
        if llama_dir.is_dir():
            candidates.extend(reversed(_rpc_servers_under(llama_dir)))
    anvil_core = Path("/opt/llm-dash/data/llama-core/current")
    if anvil_core.is_dir():
        candidates.extend(_rpc_servers_under(anvil_core))
    for name in RPC_SERVER_NAMES:
        which = shutil.which(name)
        if which:
            candidates.append(Path(which))
    for path in candidates:
        if _executable(path):
            return path
    return None


def _is_llama_server(path: Path) -> bool:
    return path.is_file() and path.name.lower() in {n.lower() for n in LLAMA_SERVER_NAMES}


def _llama_servers_under(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob("*") if _is_llama_server(path))


def find_llama_server(cfg: dict | None = None) -> Path | None:
    """Locate llama-server in the same downloaded llama.cpp folder as rpc-server."""
    cfg = cfg or {}
    candidates: list[Path] = []
    for value in (os.environ.get("ANVIL_LLAMA_SERVER"), cfg.get("llama_server")):
        if value:
            candidates.append(Path(value).expanduser())
    rpc = find_rpc_server(cfg)
    if rpc is not None:
        for name in LLAMA_SERVER_NAMES:
            candidates.append(rpc.parent / name)
    build = str(cfg.get("llama_build") or "")
    for llama_dir in llama_roots(cfg):
        if build and (llama_dir / build).is_dir():
            candidates.extend(_llama_servers_under(llama_dir / build))
        if llama_dir.is_dir():
            candidates.extend(reversed(_llama_servers_under(llama_dir)))
    anvil_core = Path("/opt/llm-dash/data/llama-core/current")
    if anvil_core.is_dir():
        candidates.extend(_llama_servers_under(anvil_core))
    for name in LLAMA_SERVER_NAMES:
        which = shutil.which(name)
        if which:
            candidates.append(Path(which))
    for path in candidates:
        if _executable(path):
            return path
    return None


def _arch_token() -> str:
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        return "x64"
    if machine in {"aarch64", "arm64"}:
        return "arm64"
    return machine


def _has_token(name: str, token: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", name) is not None


def _os_tokens(system: str) -> tuple[str, ...]:
    system = (system or "").lower()
    if system in {"windows", "win", "win32", "cygwin", "msys"}:
        return ("win", "windows")
    if system == "linux":
        return ("ubuntu", "linux")
    if system in {"darwin", "macos"}:
        return ("macos",)
    return (system,)


def _cuda_major(name: str) -> int | None:
    match = re.search(r"(?:cuda[-_]?|cu)(\d{1,2})(?:\.\d+)?", name, re.I)
    return int(match.group(1)) if match else None


def _cuda_minor(name: str) -> int:
    match = re.search(r"(?:cuda[-_]?|cu)\d{1,2}\.(\d+)", name, re.I)
    return int(match.group(1)) if match else 0


def pick_asset(assets: list[dict], backend: str = "cpu", arch: str | None = None, system: str | None = None) -> dict | None:
    """Pick the llama.cpp release archive for this host.

    Linux: ``…-bin-ubuntu-<arch>`` (CPU or Vulkan). Windows CUDA: the official
    ``…-bin-win-cuda-12.x-<arch>.zip`` (not the cudart zip, which is separate).
    """
    arch = arch or _arch_token()
    system = (system or platform.system()).lower()
    os_tokens = _os_tokens(system)
    backend = (backend or "cpu").lower()
    want_cuda = backend in {"cuda", "cuda12"}
    best = None
    best_key: tuple = ()
    for asset in assets or []:
        name = str(asset.get("name") or "").lower()
        if not (name.endswith(".zip") or name.endswith(".tar.gz")):
            continue
        if not any(_has_token(name, tok) for tok in os_tokens) or not _has_token(name, arch):
            continue
        if _has_token(name, "cudart"):
            continue
        if want_cuda:
            if not _has_token(name, "cuda"):
                continue
            if any(_has_token(name, tok) for tok in EXCLUDE_TOKENS if tok != "cuda"):
                continue
            major = _cuda_major(name) or 0
            # Prefer official CUDA 12 builds; fall back to another CUDA major if needed.
            score = (2, major, _cuda_minor(name), -len(name)) if major == 12 else (1, major, _cuda_minor(name), -len(name))
        else:
            if any(_has_token(name, tok) for tok in EXCLUDE_TOKENS):
                continue
            has_vulkan = _has_token(name, "vulkan")
            if backend == "vulkan" and not has_vulkan:
                continue
            if backend != "vulkan" and has_vulkan:
                continue
            score = (0, 0, 0, -len(name))
        if best is None or score > best_key:
            best, best_key = asset, score
    return best


def pick_cudart_asset(assets: list[dict], arch: str | None = None, cuda_major: int = 12) -> dict | None:
    """Pick the matching Windows CUDA runtime zip (``cudart-llama-bin-win-cuda-12.x-…``)."""
    arch = arch or _arch_token()
    best = None
    best_key: tuple = ()
    for asset in assets or []:
        name = str(asset.get("name") or "").lower()
        if not name.endswith(".zip") or not _has_token(name, "cudart"):
            continue
        if not any(_has_token(name, tok) for tok in ("win", "windows")) or not _has_token(name, arch):
            continue
        major = _cuda_major(name) or 0
        score = (2, major, _cuda_minor(name), -len(name)) if major == cuda_major else (1, major, _cuda_minor(name), -len(name))
        if best is None or score > best_key:
            best, best_key = asset, score
    return best


def _http_get(url: str, timeout: float = 30) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.github+json, text/html, */*", "User-Agent": "anvil-worker"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return response.read()


def _github_json(url: str):
    return json.loads(_http_get(url).decode())


def _valid_build_tag(build: str) -> str:
    text = str(build or "").strip()
    if re.fullmatch(r"b\d{3,6}", text, re.I):
        return "b" + str(int(text[1:]))
    if re.fullmatch(r"\d{3,6}", text):
        return f"b{int(text)}"
    return ""


def _assets_from_html(html: str) -> list[dict]:
    assets: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for tag, name in re.findall(
        r'/releases/download/([^/"\s]+)/([^"\s]+\.(?:zip|tar\.gz))', html, re.I
    ):
        key = (tag, name)
        if key in seen:
            continue
        seen.add(key)
        assets.append({
            "name": name,
            "browser_download_url": f"https://github.com/{LLAMA_REPO}/releases/download/{tag}/{name}",
            "tag_name": tag,
        })
    return assets


def _release_from_html(tag: str) -> dict | None:
    for url in (
        f"https://github.com/{LLAMA_REPO}/releases/expanded_assets/{tag}",
        f"https://github.com/{LLAMA_REPO}/releases/tag/{tag}",
    ):
        try:
            html = _http_get(url, timeout=30).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            continue
        assets = _assets_from_html(html)
        if assets:
            return {"tag_name": tag, "assets": assets}
    return None


def _release_has_binaries(release: dict | None) -> bool:
    if not isinstance(release, dict):
        return False
    return any(str(a.get("name") or "").endswith((".zip", ".tar.gz")) for a in (release.get("assets") or []))


def _binary_releases(say=print) -> list[dict]:
    """Recent llama.cpp releases that actually contain binaries.

    GitHub's /releases/latest is the stable v1.x tag and often only ships
    nightly-tag.txt, so it is never used as the binary source.
    """
    releases: list[dict] = []
    try:
        data = _github_json(f"{GITHUB_API}/repos/{LLAMA_REPO}/releases?per_page=30")
        if isinstance(data, list):
            releases = [item for item in data if isinstance(item, dict)]
    except Exception as exc:  # noqa: BLE001
        say(f"  GitHub API unavailable ({exc}); trying the releases page instead.")
    if not releases:
        try:
            html = _http_get(f"https://github.com/{LLAMA_REPO}/releases", timeout=30).decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001
            say(f"  Could not read the llama.cpp releases page: {exc}")
            return []
        tags: list[str] = []
        for tag in re.findall(r"/releases/tag/(b\d{3,6})", html, re.I):
            if tag not in tags:
                tags.append(tag)
        for tag in tags[:8]:
            rel = _release_from_html(tag)
            if rel:
                releases.append(rel)
    return [rel for rel in releases if _release_has_binaries(rel)]


def _fallback_backends(backend: str) -> list[str]:
    primary = (backend or "cpu").lower()
    backends = [primary]
    if primary in {"cuda", "cuda12"}:
        for name in ("vulkan", "cpu"):
            if name not in backends:
                backends.append(name)
    return backends


def _select_release(build: str, backend: str, say=print) -> tuple[dict, str, dict]:
    """Pick the master's exact llama.cpp tag. Same tag only: CUDA, then Vulkan, then CPU.

    A different nightly is never installed in place of a known master build — that
    breaks the RPC handshake. If the exact tag cannot be used, this raises a clear error.
    When the master did not report a build, a current nightly may be used.
    """
    backends = _fallback_backends(backend)
    requested = _valid_build_tag(build)

    def _pick(rel: dict) -> tuple[str, dict] | None:
        assets = rel.get("assets") or []
        for name in backends:
            asset = pick_asset(assets, name)
            if asset:
                return name, asset
        return None

    def _use(rel: dict, tag: str) -> tuple[dict, str, dict]:
        found = _pick(rel)
        if not found:
            raise RuntimeError(
                f"llama.cpp {tag} has no {'/'.join(backends)} build for {platform.system()} {_arch_token()}. "
                "The worker must use the same build as the master."
            )
        chosen, asset = found
        if chosen != backends[0]:
            say(f"  No {backends[0]} build in {tag}; using {chosen} from the same tag ({asset['name']}).")
        return rel, chosen, asset

    if build and not requested:
        raise RuntimeError(
            f"The master reported llama.cpp build '{build}', which is not a real nightly tag "
            "(expected e.g. b12774). The worker must use the same build as the master; "
            "fix the reported master build, then re-run setup."
        )

    if requested:
        rel = None
        try:
            rel = _github_json(f"{GITHUB_API}/repos/{LLAMA_REPO}/releases/tags/{requested}")
        except Exception as exc:  # noqa: BLE001
            say(f"  Build {requested} was not found via the GitHub API ({exc}); checking the releases page …")
            rel = _release_from_html(requested)
        if not _release_has_binaries(rel if isinstance(rel, dict) else None):
            raise RuntimeError(
                f"llama.cpp {requested} has no downloadable binaries (or the tag does not exist). "
                "The worker must use the same build as the master. "
                "Update llama.cpp on the master, or place that exact build under llama/<tag> on this PC."
            )
        return _use(rel, requested)

    for rel in _binary_releases(say):
        found = _pick(rel)
        if not found:
            continue
        tag = str(rel.get("tag_name") or "unknown")
        chosen, asset = found
        say(f"  Using llama.cpp {tag} (master did not report a build).")
        if chosen != backends[0]:
            say(f"  No {backends[0]} build in {tag}; using {chosen} ({asset['name']}).")
        return rel, chosen, asset
    raise RuntimeError(
        f"llama.cpp has no {'/'.join(backends)} build for {platform.system()} {_arch_token()} "
        "(looked at recent nightly releases, not GitHub 'latest')"
    )


def _safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                target = (dest / member.filename).resolve()
                if not str(target).startswith(str(dest)):
                    raise RuntimeError(f"unsafe path in archive: {member.filename}")
                zf.extract(member, dest)
                mode = (member.external_attr >> 16) & 0o777
                if mode:
                    try:
                        os.chmod(target, mode)
                    except OSError:
                        pass
    else:
        with tarfile.open(archive) as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(dest, filter="data")
            else:
                safe = []
                for member in tf.getmembers():
                    target = (dest / member.name).resolve()
                    if not str(target).startswith(str(dest)):
                        raise RuntimeError(f"unsafe path in archive: {member.name}")
                    if member.issym() or member.islnk():
                        base = target.parent if member.issym() else dest
                        if not str((base / member.linkname).resolve()).startswith(str(dest)):
                            raise RuntimeError(f"unsafe link in archive: {member.name}")
                    if member.isdev():
                        continue
                    safe.append(member)
                tf.extractall(dest, members=safe)  # noqa: S202 (members checked above)
    for path in dest.rglob("*"):
        if path.is_file() and (path.name.lower() in {n.lower() for n in RPC_SERVER_NAMES} | {"llama-server", "llama-server.exe", "llama-cli", "llama-cli.exe"} or path.suffix == ".so" or ".so." in path.name):
            try:
                path.chmod(path.stat().st_mode | 0o755)
            except OSError:
                pass


def llama_build_from_path(path: Path, cfg: dict | None = None) -> str:
    """Build tag from a binary under ``<data or home>/llama/<tag>/...``, else empty."""
    for root in llama_roots(cfg):
        try:
            rel = path.resolve().relative_to(root.resolve())
        except (ValueError, OSError):
            continue
        if not rel.parts:
            continue
        return _valid_build_tag(rel.parts[0]) or rel.parts[0]
    return ""


def remember_rpc_server(cfg: dict, path: Path | None, *, backend: str | None = None) -> dict:
    """Write rpc_server and llama_build into the worker config after a successful find/download."""
    if path is None:
        return cfg
    cfg["rpc_server"] = str(path)
    tag = llama_build_from_path(path, cfg)
    if tag:
        cfg["llama_build"] = tag
    if backend:
        cfg["backend"] = backend
    save_config(cfg)
    return cfg


def download_llama(build: str = "", backend: str = "cpu", say=print, cfg: dict | None = None) -> Path:
    """Download a llama.cpp release (same build as the master when it exists) and return rpc-server."""
    release, backend, asset = _select_release(build, backend, say)
    tag = str(release.get("tag_name") or _valid_build_tag(build) or "nightly")
    dest = llama_root(cfg) / tag
    dest.mkdir(parents=True, exist_ok=True)

    def _fetch(item: dict) -> None:
        say(f"  Downloading {item['name']} …")
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / item["name"]
            request = urllib.request.Request(item["browser_download_url"], headers={"User-Agent": "anvil-worker"})
            with urllib.request.urlopen(request, timeout=600) as response, open(archive, "wb") as out:  # noqa: S310
                shutil.copyfileobj(response, out, 1024 * 1024)
            _safe_extract(archive, dest)

    _fetch(asset)
    if backend in {"cuda", "cuda12"}:
        cudart = pick_cudart_asset(release.get("assets") or [])
        if cudart:
            _fetch(cudart)
        else:
            say("  No matching CUDA runtime (cudart) zip was found; rpc-server may fail to start without it.")
    found = _rpc_servers_under(dest)
    if not found:
        raise RuntimeError(f"{asset['name']} does not contain rpc-server or ggml-rpc-server")
    _colocate_windows_dlls(dest, found[0])
    return found[0]


def _colocate_windows_dlls(dest: Path, binary: Path) -> None:
    """Copy CUDA runtime DLLs next to rpc-server.exe so Windows can load them."""
    if binary.suffix.lower() != ".exe":
        return
    target_dir = binary.parent
    for path in dest.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".dll" or path.parent == target_dir:
            continue
        dest_path = target_dir / path.name
        if dest_path.exists():
            continue
        try:
            shutil.copy2(path, dest_path)
        except OSError:
            pass


def port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    return port_connect_state(host, port, timeout) == "open"


def port_connect_state(host: str, port: int, timeout: float = 1.0) -> str:
    """Return 'open', 'refused', 'reset', or 'timeout' for a TCP connect."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return "open"
    except socket.timeout:
        return "timeout"
    except ConnectionRefusedError:
        return "refused"
    except OSError as exc:
        errno = getattr(exc, "errno", None)
        winerr = getattr(exc, "winerror", None)
        text = str(exc).lower()
        if errno in {104, 54} or winerr in {10054} or "reset" in text:
            return "reset"
        if errno in {111, 61} or winerr in {10061} or "refused" in text:
            return "refused"
        if "timed out" in text or "time" in text:
            return "timeout"
        return "refused"


def data_dir(cfg: dict | None = None) -> Path:
    """Folder for the worker's big files (downloaded llama.cpp builds, default RPC cache).

    Defaults to the home folder, so config.json and the agent script never move.
    """
    value = (cfg or {}).get("data_dir")
    if value:
        return Path(str(value)).expanduser()
    return home_dir()


def llama_root(cfg: dict | None = None) -> Path:
    return data_dir(cfg) / "llama"


def llama_roots(cfg: dict | None = None) -> list[Path]:
    """llama.cpp download folders to search: the data drive first, then the home folder."""
    roots = [llama_root(cfg)]
    home_llama = home_dir() / "llama"
    if not _same_path(roots[0], home_llama):
        roots.append(home_llama)
    return roots


def _same_path(a: Path, b: Path) -> bool:
    try:
        return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))
    except (OSError, ValueError):
        return False


def _path_within(child: Path, parent: Path) -> bool:
    try:
        c = os.path.normcase(os.path.abspath(str(child)))
        p = os.path.normcase(os.path.abspath(str(parent)))
        return os.path.commonpath([c, p]) == p
    except (OSError, ValueError):
        return False


def rpc_cache_dir(cfg: dict | None = None) -> Path:
    """Local tensor cache for rpc-server (``-c`` / ``LLAMA_CACHE``)."""
    override = (cfg or {}).get("rpc_cache_dir") or os.environ.get("ANVIL_RPC_CACHE")
    if override:
        return Path(str(override)).expanduser()
    return data_dir(cfg) / "rpc-cache"


def cache_enabled(cfg: dict | None) -> bool:
    value = (cfg or {}).get("rpc_cache")
    if value is False or str(value).strip().lower() in {"0", "false", "no", "off"}:
        return False
    return True


def dir_size(path: Path) -> int:
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def format_bytes(value: int) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "–"
    if number < 1024:
        return f"{int(number)} B"
    for unit, size in (("GB", 1024 ** 3), ("MB", 1024 ** 2), ("KB", 1024)):
        if number >= size:
            return f"{number / size:.1f} {unit}"
    return f"{int(number)} B"


def _pid_socket_inodes(pid: int) -> set[str]:
    inodes: set[str] = set()
    try:
        for entry in Path(f"/proc/{pid}/fd").iterdir():
            try:
                target = os.readlink(entry)
            except OSError:
                continue
            if target.startswith("socket:[") and target.endswith("]"):
                inodes.add(target[8:-1])
    except OSError:
        pass
    return inodes


def _parse_proc_net(path: Path, inodes: set[str], port: int, ipv6: bool = False) -> list[str]:
    peers: list[str] = []
    try:
        lines = path.read_text().splitlines()[1:]
    except OSError:
        return peers
    for line in lines:
        parts = line.split()
        if len(parts) < 10:
            continue
        local, remote, state, inode = parts[1], parts[2], parts[3], parts[9]
        if state != "01" or inode not in inodes:
            continue
        try:
            local_port = int(local.rsplit(":", 1)[1], 16)
        except ValueError:
            continue
        if local_port != port:
            continue
        try:
            host_hex = remote.rsplit(":", 1)[0]
            if ipv6:
                chunks = [host_hex[i:i + 8] for i in range(0, 32, 8)]
                packed = b"".join(bytes.fromhex(chunk)[::-1] for chunk in chunks)
                host = socket.inet_ntop(socket.AF_INET6, packed)
            else:
                host = socket.inet_ntoa(struct.pack("<I", int(host_hex, 16)))
        except (ValueError, OSError):
            continue
        if host and host not in peers:
            peers.append(host)
    return peers


def _rpc_peers_linux(pid: int, port: int) -> list[str]:
    inodes = _pid_socket_inodes(pid)
    if not inodes:
        return []
    peers = _parse_proc_net(Path("/proc/net/tcp"), inodes, port, False)
    for host in _parse_proc_net(Path("/proc/net/tcp6"), inodes, port, True):
        if host not in peers:
            peers.append(host)
    return peers


def _rpc_peers_windows(pid: int, port: int) -> list[str]:
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        raw = subprocess.check_output(
            ["netstat", "-ano"], timeout=2, text=True, errors="replace", creationflags=flags
        )
    except (OSError, subprocess.SubprocessError):
        return []
    peers: list[str] = []
    suffix = f":{port}"
    spid = str(int(pid))
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        if parts[-1] != spid or parts[-2].upper() != "ESTABLISHED":
            continue
        local, remote = parts[1], parts[2]
        if not (local.endswith(suffix) or local.endswith(f"]:{port}")):
            continue
        host = remote.rsplit(":", 1)[0].strip("[]")
        if host and host not in peers:
            peers.append(host)
    return peers


def rpc_established_peers(pid: int | None, port: int) -> list[str]:
    """Remote addresses with an ESTABLISHED TCP connection to this rpc-server."""
    if not pid or not port:
        return []
    if is_windows():
        return _rpc_peers_windows(int(pid), int(port))
    return _rpc_peers_linux(int(pid), int(port))


def _stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if is_windows():
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass


class RpcSupervisor:
    """Keeps llama.cpp rpc-server running; restarts it with backoff when it exits."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.proc: subprocess.Popen | None = None
        self.restarts = 0
        self.error = ""
        self.started_at = 0.0
        self.binary: Path | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._paused = threading.Event()  # v1.5.10i: set while the RPC cache is being cleared

    @property
    def port(self) -> int:
        return int(self.cfg.get("rpc_port") or DEFAULT_RPC_PORT)

    def command(self, binary: Path) -> list[str]:
        cmd = [str(binary), "-H", str(self.cfg.get("rpc_bind") or "0.0.0.0"), "-p", str(self.port)]
        if cache_enabled(self.cfg):
            cmd.append("-c")
        if int(self.cfg.get("rpc_threads") or 0) > 0:
            cmd += ["-t", str(int(self.cfg["rpc_threads"]))]
        if self.cfg.get("rpc_device"):
            cmd += ["-d", str(self.cfg["rpc_device"])]
        return cmd

    def _reload_rpc_config(self) -> None:
        try:
            disk = load_config()
        except Exception:  # noqa: BLE001
            return
        for key in ("rpc_server", "llama_build", "rpc_port", "rpc_bind", "rpc_cache", "rpc_threads", "rpc_device", "rpc_cache_dir", "data_dir"):
            if disk.get(key) not in (None, ""):
                self.cfg[key] = disk[key]

    def _spawn(self) -> None:
        self._reload_rpc_config()
        binary = find_rpc_server(self.cfg)
        self.binary = binary
        if binary is None:
            self.error = "rpc-server not found; run 'anvil-worker setup' to download llama.cpp"
            return
        log_path = home_dir() / "logs" / "rpc-server.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = open(log_path, "ab")
        except OSError:
            log = subprocess.DEVNULL
        env = dict(os.environ)
        libdir = str(binary.parent)
        if is_windows():
            env["PATH"] = libdir + os.pathsep + env.get("PATH", "")
        else:
            env["LD_LIBRARY_PATH"] = libdir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        if cache_enabled(self.cfg):
            cache = rpc_cache_dir(self.cfg)
            try:
                cache.mkdir(parents=True, exist_ok=True)
                (cache / "rpc").mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            env["LLAMA_CACHE"] = str(cache)
        try:
            self.proc = subprocess.Popen(self.command(binary), stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            self.started_at = time.time()
            self.error = ""
        except OSError as exc:
            self.error = f"could not start rpc-server: {exc}"
            self.proc = None
        finally:
            if log is not subprocess.DEVNULL:
                log.close()

    def _loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            with self._lock:
                if self._paused.is_set():
                    wait = 0.5
                elif self.proc is None or self.proc.poll() is not None:
                    if self.proc is not None:
                        code = self.proc.returncode
                        self.error = f"rpc-server exited (code {code}); restarting"
                        self.restarts += 1
                        self.proc = None
                        if time.time() - self.started_at > 60:
                            backoff = 1.0
                    self._spawn()
                    wait = 5.0 if self.binary is None else backoff
                    backoff = min(30.0, backoff * 2)
                else:
                    wait = 1.0
            self._stop.wait(wait)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="rpc-supervisor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            _stop_process(proc)
        if self._thread:
            self._thread.join(timeout=5)

    def pause(self) -> bool:
        """v1.5.10i: stop rpc-server without ending the supervisor; it stays down until resume().

        Returns True if an rpc-server process was running and has now exited.
        """
        self._paused.set()
        with self._lock:
            proc, self.proc = self.proc, None
        was_running = bool(proc and proc.poll() is None)
        if was_running:
            _stop_process(proc)
        return was_running

    def resume(self) -> None:
        self._paused.clear()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def state(self) -> dict:
        running = bool(self.proc and self.proc.poll() is None)
        pid = self.proc.pid if running and self.proc else None
        peers = rpc_established_peers(pid, self.port) if running else []
        # v1.6.2f (agent 1.3.2): while a client holds the RPC connection, skip the local
        # connect-and-close probe. rpc-server logs every such probe ("Accepted client
        # connection" / "recv returned 0") and it is pointless while a peer is connected.
        if running and peers:
            connect = "in_use"
        else:
            connect = port_connect_state("127.0.0.1", self.port, 0.5) if running else "refused"
        listening = connect == "open"
        in_use = False
        if running and not listening:
            aged = (time.time() - self.started_at) >= 8 if self.started_at else False
            if peers or (aged and connect in {"refused", "reset", "timeout"}):
                in_use = True
        healthy = bool(running and (listening or in_use))
        if in_use:
            label = "in use"
            if peers:
                label = f"in use (connected to {peers[0]})"
            error = ""
            state = "in_use"
        elif listening:
            label, error, state = "running", "", "running"
        elif running:
            label, error, state = "starting", (self.error or "starting"), "starting"
        else:
            label, error, state = "down", (self.error or "not running"), "down"
        cache = rpc_cache_dir(self.cfg) if cache_enabled(self.cfg) else None
        cache_bytes = dir_size(cache) if cache is not None else 0
        return {
            "running": healthy,
            "process": running,
            "listening": listening,
            "in_use": in_use,
            "state": state,
            "label": label,
            "peer": peers[0] if peers else "",
            "peers": peers,
            "pid": pid,
            "port": self.port,
            "restarts": self.restarts,
            "error": error,
            "binary": str(self.binary or ""),
            "build": str(self.cfg.get("llama_build") or ""),
            "cache_enabled": cache is not None,
            "cache_dir": str(cache) if cache is not None else "",
            "cache_bytes": cache_bytes,
        }


# ---------------------------------------------------------------------------------------
# local llama-server: configure, supervise, advertise to the master
# ---------------------------------------------------------------------------------------
def normalize_model_path(value: str) -> Path:
    """Accept a pasted Windows/Unix path, with or without wrapping quotes."""
    text = str(value or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    return Path(text).expanduser()


_SPLIT_GGUF_RE = re.compile(r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def _missing_split_parts_message(path: Path) -> str | None:
    """Self-contained split-GGUF check so workers do not import the backend package."""
    match = _SPLIT_GGUF_RE.fullmatch(path.name)
    if not match:
        return None
    prefix, total = match.group("prefix"), int(match.group("total"))
    if total < 2:
        return None
    missing = []
    for index in range(1, total + 1):
        candidate = path.parent / f"{prefix}-{index:05d}-of-{total:05d}.gguf"
        if not candidate.is_file():
            missing.append(index)
    if not missing:
        return None
    if len(missing) == 1:
        which = f"part {missing[0]} of {total}"
    else:
        which = "parts " + ", ".join(str(i) for i in missing) + f" of {total}"
    first = f"{prefix}-00001-of-{total:05d}.gguf"
    return (
        f"This model is incomplete ({which}). "
        f"Put every part in the same folder as {first} before starting a server."
    )


def validate_gguf(path: Path) -> Path:
    if not str(path):
        raise ValueError("A model file path is required")
    if not path.exists():
        raise ValueError(f"Model file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    if path.suffix.lower() != ".gguf":
        raise ValueError("The model must be a .gguf file")
    missing = _missing_split_parts_message(path)
    if missing:
        raise ValueError(missing)
    try:
        return path.resolve()
    except OSError:
        return path


def local_server_settings(cfg: dict | None) -> dict:
    raw = (cfg or {}).get("local_server")
    return dict(raw) if isinstance(raw, dict) else {}


def ensure_local_api_key(settings: dict) -> str:
    key = str(settings.get("api_key") or "").strip()
    if not key:
        key = "anvl_" + secrets.token_urlsafe(24)
        settings["api_key"] = key
    return key


def probe_llama_health(port: int, api_key: str = "", timeout: float = 2.0) -> bool:
    url = f"http://127.0.0.1:{int(port)}/health"
    attempts: list[dict[str, str]] = [{}]
    if api_key:
        attempts.insert(0, {"Authorization": f"Bearer {api_key}"})
    for headers in attempts:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310
                if 200 <= int(response.status) < 300:
                    return True
        except Exception:  # noqa: BLE001
            continue
    return False


def local_endpoints(cfg: dict, state: dict | None = None) -> list[dict]:
    """Advertise the local llama-server only while it is healthy."""
    settings = local_server_settings(cfg)
    if not settings.get("enabled"):
        return []
    if not (state or {}).get("healthy"):
        return []
    host = str(cfg.get("host") or "").strip()
    port = int(settings.get("port") or DEFAULT_SERVER_PORT)
    name = str(settings.get("name") or Path(str(settings.get("model") or "")).stem or "local")
    if not host or not name:
        return []
    return [{"model": name, "url": f"http://{host}:{port}", "api_key": str(settings.get("api_key") or "")}]


def _binary_supports(binary: Path, token: str) -> bool:
    try:
        proc = subprocess.run([str(binary), "-h"], capture_output=True, text=True, timeout=8, check=False)
        text = (proc.stdout or "") + (proc.stderr or "")
        return token in text
    except Exception:  # noqa: BLE001
        return True


def _elevate_windows_script(script: str, stem: str) -> bool:
    tmp = Path(tempfile.gettempdir()) / f"{stem}.ps1"
    try:
        tmp.write_text(script, encoding="utf-8")
    except OSError:
        return False
    quoted = str(tmp).replace("'", "''")
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                f"Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -PassThru "
                f"-ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','{quoted}'",
            ],
            check=False,
            timeout=180,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def ensure_windows_firewall_port(port: int, remove: bool = False, say=print) -> None:
    if not is_windows() or not port:
        return
    name = FIREWALL_SERVER_RULE.replace("'", "")
    if remove:
        script = (
            "$ErrorActionPreference = 'SilentlyContinue'\n"
            f"netsh advfirewall firewall delete rule name='{name}' | Out-Null\n"
        )
        _elevate_windows_script(script, "anvil-worker-firewall-server-remove")
        return
    say(f"Windows Firewall needs an inbound rule for TCP {port} (local llama-server).")
    say("A Windows elevation prompt will appear. Please accept it so the rule can be added.")
    script = (
        "$ErrorActionPreference = 'SilentlyContinue'\n"
        f"netsh advfirewall firewall delete rule name='{name}' | Out-Null\n"
        f"netsh advfirewall firewall add rule name='{name}' dir=in action=allow "
        f"protocol=TCP localport={int(port)} profile=any | Out-Null\n"
        "if ($LASTEXITCODE -ne 0) { exit 1 }\n"
    )
    if _elevate_windows_script(script, "anvil-worker-firewall-server"):
        say(f"  Firewall rule added for port {port}.")
    else:
        say(f"  The firewall rule was not added. Add inbound TCP {port} yourself, or the master will not reach this llama-server.")


class LocalServerSupervisor:
    """Keeps a local llama-server running when config.local_server.enabled is set."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.proc: subprocess.Popen | None = None
        self.restarts = 0
        self.error = ""
        self.started_at = 0.0
        self.binary: Path | None = None
        self.healthy = False
        self._fingerprint = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _reload(self) -> None:
        try:
            disk = load_config()
        except Exception:  # noqa: BLE001
            return
        if "local_server" in disk:
            self.cfg["local_server"] = disk["local_server"]
        elif "local_server" in self.cfg:
            self.cfg.pop("local_server", None)
        for key in ("host", "llama_build", "llama_server"):
            if disk.get(key) not in (None, ""):
                self.cfg[key] = disk[key]

    def settings(self) -> dict:
        return local_server_settings(self.cfg)

    def enabled(self) -> bool:
        return bool(self.settings().get("enabled"))

    @property
    def port(self) -> int:
        return int(self.settings().get("port") or DEFAULT_SERVER_PORT)

    def fingerprint(self) -> tuple:
        s = self.settings()
        return (
            bool(s.get("enabled")),
            str(s.get("model") or ""),
            str(s.get("name") or ""),
            int(s.get("ngl") or DEFAULT_SERVER_NGL),
            int(s.get("ctx") or DEFAULT_SERVER_CTX),
            int(s.get("port") or DEFAULT_SERVER_PORT),
            bool(s.get("flash_attn")),
            str(s.get("api_key") or ""),
        )

    def command(self, binary: Path, settings: dict) -> list[str]:
        model = str(settings.get("model") or "")
        cmd = [
            str(binary),
            "-m",
            model,
            "--host",
            "0.0.0.0",
            "--port",
            str(int(settings.get("port") or DEFAULT_SERVER_PORT)),
            "--ctx-size",
            str(int(settings.get("ctx") or DEFAULT_SERVER_CTX)),
            "--gpu-layers",
            str(int(settings.get("ngl") or DEFAULT_SERVER_NGL)),
            "--api-key",
            str(settings.get("api_key") or ""),
        ]
        alias = str(settings.get("name") or Path(model).stem or "")
        if alias and _binary_supports(binary, "--alias"):
            cmd += ["--alias", alias]
        if settings.get("flash_attn"):
            if _binary_supports(binary, "--flash-attn"):
                cmd += ["--flash-attn", "auto"]
            elif _binary_supports(binary, "-fa"):
                cmd += ["-fa", "auto"]
        return cmd

    def _kill(self) -> None:
        with self._lock:
            proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            _stop_process(proc)
        self.healthy = False

    def _spawn(self) -> None:
        settings = self.settings()
        binary = find_llama_server(self.cfg)
        self.binary = binary
        if binary is None:
            self.error = "llama-server not found; run 'anvil-worker setup' to download llama.cpp"
            return
        model = Path(str(settings.get("model") or ""))
        try:
            validate_gguf(model)
        except ValueError as exc:
            self.error = str(exc)
            return
        if not settings.get("api_key"):
            ensure_local_api_key(settings)
            self.cfg["local_server"] = settings
        log_path = home_dir() / "logs" / "llama-server.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = open(log_path, "ab")
        except OSError:
            log = subprocess.DEVNULL
        env = dict(os.environ)
        libdir = str(binary.parent)
        if is_windows():
            env["PATH"] = libdir + os.pathsep + env.get("PATH", "")
        else:
            env["LD_LIBRARY_PATH"] = libdir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        try:
            self.proc = subprocess.Popen(self.command(binary, settings), stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            self.started_at = time.time()
            self.error = ""
            self.healthy = False
            self._fingerprint = self.fingerprint()
        except OSError as exc:
            self.error = f"could not start llama-server: {exc}"
            self.proc = None
        finally:
            if log is not subprocess.DEVNULL:
                log.close()

    def _loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            self._reload()
            if not self.enabled():
                if self.proc is not None:
                    self._kill()
                self.error = "disabled" if self.settings() else "not configured"
                self._fingerprint = self.fingerprint()
                self._stop.wait(2.0)
                continue
            if self._fingerprint is not None and self._fingerprint != self.fingerprint():
                self._kill()
                backoff = 1.0
            with self._lock:
                if self.proc is None or self.proc.poll() is not None:
                    if self.proc is not None:
                        code = self.proc.returncode
                        self.error = f"llama-server exited (code {code}); restarting"
                        self.restarts += 1
                        self.proc = None
                        self.healthy = False
                        if time.time() - self.started_at > 60:
                            backoff = 1.0
                    self._spawn()
                    wait = 5.0 if self.binary is None or self.proc is None else backoff
                    backoff = min(30.0, backoff * 2)
                else:
                    settings = self.settings()
                    self.healthy = probe_llama_health(self.port, str(settings.get("api_key") or ""))
                    if not self.healthy and not self.error:
                        self.error = "starting" if time.time() - self.started_at < 60 else "llama-server is not healthy"
                    elif self.healthy:
                        self.error = ""
                    wait = 2.0
            self._stop.wait(wait)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="llama-server-supervisor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._kill()
        if self._thread:
            self._thread.join(timeout=8)

    def state(self) -> dict:
        settings = self.settings()
        running = bool(self.proc and self.proc.poll() is None)
        listening = running and port_open("127.0.0.1", self.port, 0.5)
        healthy = bool(running and listening and self.healthy)
        name = str(settings.get("name") or Path(str(settings.get("model") or "")).stem or "")
        return {
            "enabled": bool(settings.get("enabled")),
            "configured": bool(settings),
            "running": running,
            "listening": listening,
            "healthy": healthy,
            "pid": self.proc.pid if running and self.proc else None,
            "port": self.port,
            "model": str(settings.get("model") or ""),
            "name": name,
            "ngl": int(settings.get("ngl") or DEFAULT_SERVER_NGL) if settings else None,
            "ctx": int(settings.get("ctx") or DEFAULT_SERVER_CTX) if settings else None,
            "flash_attn": bool(settings.get("flash_attn")) if settings else False,
            "restarts": self.restarts,
            "error": "" if healthy else (self.error or ("disabled" if not settings.get("enabled") else "not running")),
            "binary": str(self.binary or ""),
            "url": f"http://{self.cfg.get('host') or '127.0.0.1'}:{self.port}" if settings.get("enabled") else "",
        }


# ---------------------------------------------------------------------------------------
# v1.5.10i: clear the RPC tensor cache (master command, `anvil-worker cache-clear`, menu 8)
# ---------------------------------------------------------------------------------------
CACHE_CLEAR_REQUEST_FILE = "cache-clear.request"
CACHE_CLEAR_RESULT_FILE = "cache-clear.result.json"
_PROTECTED_CACHE_NAMES = {"config.json", "anvil_worker.py", "llama", "logs", "run-anvil-worker.cmd"}
_PROTECTED_CACHE_PREFIXES = ("anvil-worker",)


def _is_root_path(path: Path) -> bool:
    resolved = Path(os.path.abspath(str(path)))
    return resolved.parent == resolved


def _is_reparse_point(path: Path) -> bool:
    """Symlink, or a Windows junction / directory symlink."""
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
        if is_windows():
            attrs = getattr(os.lstat(path), "st_file_attributes", 0)
            return bool(attrs & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
    except OSError:
        return False
    return False


def _looks_like_llama_build(path: Path) -> bool:
    try:
        for name in (*RPC_SERVER_NAMES, *LLAMA_SERVER_NAMES):
            if (path / name).exists():
                return True
    except OSError:
        return False
    return False


def cache_clear_problem(cfg: dict, cache: Path) -> str:
    """Why the cache folder must not be emptied ('' when it is safe)."""
    if not cache_enabled(cfg):
        return "The RPC cache is turned off for this worker (rpc_cache = false), so there is nothing to clear."
    if _is_root_path(cache):
        return f"Refusing to clear {cache}: it is a drive root."
    try:
        if cache.exists() and not cache.is_dir():
            return f"Refusing to clear {cache}: it is not a folder."
    except OSError as exc:
        return f"Cannot read {cache}: {exc}"
    for label, other in (
        ("the worker's home folder", home_dir()),
        ("the folder with config.json", config_path().parent),
        ("the user's home folder", Path.home()),
        ("the downloaded llama.cpp folder", llama_root(cfg)),
    ):
        try:
            if _same_path(cache, other) or _path_within(other, cache):
                return f"Refusing to clear {cache}: it is {label} or contains it. Move the RPC cache to its own folder first (anvil-worker cache-dir)."
        except (OSError, RuntimeError):
            continue
    if _looks_like_llama_build(cache):
        return f"Refusing to clear {cache}: it contains llama.cpp programs. Move the RPC cache to its own folder first (anvil-worker cache-dir)."
    return ""


def _remove_tree_no_links(path: Path, errors: list[str]) -> int:
    """Delete a folder tree without ever following symlinks/junctions. Returns bytes removed."""
    freed = 0
    try:
        entries = list(os.scandir(path))
    except OSError as exc:
        errors.append(f"{path}: {exc}")
        return 0
    for entry in entries:
        child = Path(entry.path)
        try:
            if entry.is_symlink() or _is_reparse_point(child):
                try:
                    size = entry.stat(follow_symlinks=False).st_size
                except OSError:
                    size = 0
                if entry.is_dir(follow_symlinks=False) and is_windows():
                    os.rmdir(child)  # Windows directory symlink / junction
                else:
                    os.unlink(child)
                freed += size
            elif entry.is_dir(follow_symlinks=False):
                freed += _remove_tree_no_links(child, errors)
            else:
                size = entry.stat(follow_symlinks=False).st_size
                os.unlink(child)
                freed += size
        except OSError as exc:
            errors.append(f"{child.name}: {exc}")
    try:
        os.rmdir(path)
    except OSError as exc:
        errors.append(f"{path.name}: {exc}")
    return freed


def clear_cache_contents(cfg: dict) -> dict:
    """Empty the RPC cache folder (not the folder itself). Only touches things inside it."""
    cache = rpc_cache_dir(cfg)
    problem = cache_clear_problem(cfg, cache)
    if problem:
        return {"ok": False, "freed_bytes": 0, "error": problem, "cache_dir": str(cache)}
    if not cache.is_dir():
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return {"ok": True, "freed_bytes": 0, "error": "", "cache_dir": str(cache)}
    root = Path(os.path.realpath(str(cache)))
    errors: list[str] = []
    skipped: list[str] = []
    freed = 0
    try:
        entries = list(os.scandir(root))
    except OSError as exc:
        return {"ok": False, "freed_bytes": 0, "error": f"Cannot read {cache}: {exc}", "cache_dir": str(cache)}
    for entry in entries:
        child = Path(entry.path)
        name = entry.name.lower()
        if name in _PROTECTED_CACHE_NAMES or name.startswith(_PROTECTED_CACHE_PREFIXES) or _looks_like_llama_build(child):
            skipped.append(entry.name)
            continue
        try:
            if entry.is_symlink() or _is_reparse_point(child):
                if entry.is_dir(follow_symlinks=False) and is_windows():
                    os.rmdir(child)
                else:
                    os.unlink(child)
                continue
            if not _path_within(child, root) or _same_path(child, root):
                skipped.append(entry.name)
                continue
            if entry.is_dir(follow_symlinks=False):
                freed += _remove_tree_no_links(child, errors)
            else:
                size = entry.stat(follow_symlinks=False).st_size
                os.unlink(child)
                freed += size
        except OSError as exc:
            errors.append(f"{entry.name}: {exc}")
    try:
        (root / "rpc").mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    error = "; ".join(errors[:3])
    if skipped:
        note = "kept " + ", ".join(skipped[:5])
        error = f"{error}; {note}" if error else ""
    return {"ok": not errors, "freed_bytes": freed, "error": error, "cache_dir": str(cache)}


def cache_clear_request_path() -> Path:
    return home_dir() / CACHE_CLEAR_REQUEST_FILE


def cache_clear_result_path() -> Path:
    return home_dir() / CACHE_CLEAR_RESULT_FILE


# ---------------------------------------------------------------------------------------
# daemon: heartbeats + local status page
# ---------------------------------------------------------------------------------------
class Agent:

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.rpc = RpcSupervisor(cfg)
        self.local = LocalServerSupervisor(cfg)
        self.master_state = "starting"
        self.master_error = ""
        self.last_ok = 0.0
        self.interval = float(cfg.get("heartbeat_interval") or 2)
        self.removed = False
        self.disabled = False
        self.last_telemetry: dict = {}
        self._info_sent = False
        self._stop = threading.Event()
        self.httpd: ThreadingHTTPServer | None = None
        # v1.5.10i: RPC cache clear
        self._cache_lock = threading.Lock()
        self._cache_thread: threading.Thread | None = None
        self._cache_status: dict = {}
        self._cache_done_ids: list[str] = []
        self._cache_sent_done = ""
        # v1.6.1: rpc-server auto-update and master → worker model copies
        self._update_lock = threading.Lock()
        self._update_thread: threading.Thread | None = None
        self._update_status: dict = {}
        self._update_failed: dict[str, float] = {}
        self._copy_lock = threading.Lock()
        self._copy_thread: threading.Thread | None = None
        self._copy_status: dict = {}
        self._copy_cancel = threading.Event()
        self._copy_done_ids: list[str] = []

    def payload(self) -> dict:
        self.last_telemetry = telemetry()
        return {
            "telemetry": self.last_telemetry,
            "rpc": self.rpc.state(),
            "local_server": self.local.state(),
            "endpoints": local_endpoints(self.cfg, self.local.state()),
            "host": self.cfg.get("host") or "",
            "rpc_port": self.rpc.port,
            "agent_version": AGENT_VERSION,
            **({"cache_clear": dict(self._cache_status)} if self._cache_status else {}),
            **({"rpc_update": dict(self._update_status)} if self._update_status else {}),
            **({"model_copy": dict(self._copy_status)} if self._copy_status else {}),
            **({} if self._info_sent else {"info": host_info()}),
        }

    def heartbeat_once(self) -> bool:
        try:
            reply = master_request(self.cfg, "POST", "/api/cluster/heartbeat", self.payload())
        except MasterError as exc:
            if exc.status == 404:
                self.removed = True
                self.master_state = "removed"
                self.master_error = "Removed, run setup again."
                self.rpc.stop()
                self.local.stop()
                stop_rpc_listeners(int(self.cfg.get("rpc_port") or DEFAULT_RPC_PORT))
                return False
            self.master_state = "unreachable" if exc.status == 0 else "error"
            self.master_error = str(exc)
            return False
        self.master_state = "connected"
        self._info_sent = True
        self.master_error = ""
        self.last_ok = time.time()
        self.disabled = not reply.get("enabled", True)
        self.interval = max(1.0, min(300.0, float(reply.get("heartbeat_interval") or self.interval)))
        build = str(reply.get("llama_build") or "")
        if build and build != self.cfg.get("master_llama_build"):
            self.cfg["master_llama_build"] = build
        if build:
            self.maybe_update_rpc(build)
        commands = reply.get("commands")
        if isinstance(commands, list):
            for command in commands[:8]:
                if isinstance(command, dict) and command.get("type") == "clear_cache":
                    self.request_cache_clear(str(command.get("id") or ""), source="master")
                elif isinstance(command, dict) and command.get("type") == "copy_model":
                    self.request_model_copy(command)
                elif isinstance(command, dict) and command.get("type") == "cancel_copy":
                    if str(command.get("id") or "") == str(self._copy_status.get("id") or ""):
                        self._copy_cancel.set()
        return True

    # ---- v1.6.1: rpc-server follows the master's llama.cpp build ---------------------------
    def maybe_update_rpc(self, master_build: str) -> None:
        """Download the master's llama.cpp build and restart rpc-server on it when they differ.

        Skipped when auto-update is off (``rpc_auto_update: false`` in the worker config), while
        rpc-server is in use by a running model, or for an hour after a failed attempt.
        """
        want = _valid_build_tag(master_build)
        have = _valid_build_tag(str(self.cfg.get("llama_build") or ""))
        if not want or want == have:
            return
        value = self.cfg.get("rpc_auto_update", True)
        if value is False or str(value).strip().lower() in {"0", "false", "no", "off"}:
            return
        if time.time() - self._update_failed.get(want, 0.0) < 3600:
            return
        with self._update_lock:
            if self._update_thread and self._update_thread.is_alive():
                return
            try:
                if self.rpc.state().get("in_use"):
                    self._update_status = {"state": "waiting", "build": want, "from": have, "message": "waiting until rpc-server is not in use", "ts": time.time()}
                    return
            except Exception:  # noqa: BLE001
                pass
            self._update_status = {"state": "updating", "build": want, "from": have, "message": "", "ts": time.time()}
            self._update_thread = threading.Thread(target=self._run_rpc_update, args=(want,), name="rpc-update", daemon=True)
            self._update_thread.start()

    def _run_rpc_update(self, build: str) -> None:
        print(f"master llama.cpp build is {build}; updating rpc-server …", flush=True)
        try:
            backend = str(self.cfg.get("backend") or default_backend())
            path = download_llama(build, backend, lambda msg: print(msg, flush=True), self.cfg)
            self.rpc.pause()
            time.sleep(0.5)
            remember_rpc_server(self.cfg, path, backend=backend)
            self.rpc.resume()
            got = _valid_build_tag(str(self.cfg.get("llama_build") or ""))
            if got != build:
                # No binaries for that exact tag: keep the nearest release, do not loop on it.
                self._update_failed[build] = time.time() + 10 * 365 * 86400
            self._update_status = {"state": "done", "build": got or build, "message": f"rpc-server updated to {got or build}", "ts": time.time()}
            print(f"rpc-server updated to {build}", flush=True)
        except Exception as exc:  # noqa: BLE001
            self.rpc.resume()
            self._update_failed[build] = time.time()
            self._update_status = {"state": "failed", "build": build, "message": str(exc)[:300], "ts": time.time()}
            print(f"rpc-server update to {build} failed: {exc}", flush=True)

    # ---- v1.6.1: copy a model file from the master ----------------------------------------
    def models_dir(self) -> Path:
        custom = str(self.cfg.get("models_dir") or "").strip()
        return Path(custom).expanduser() if custom else data_dir(self.cfg) / "models"

    def request_model_copy(self, command: dict) -> None:
        copy_id = re.sub(r"[^A-Za-z0-9_.\-]", "", str(command.get("id") or ""))[:64]
        files = command.get("files") if isinstance(command.get("files"), list) else []
        if not copy_id or not files or copy_id in self._copy_done_ids:
            return
        with self._copy_lock:
            if self._copy_thread and self._copy_thread.is_alive():
                return
            self._copy_cancel.clear()
            self._copy_status = {"id": copy_id, "state": "copying", "bytes": 0, "total": 0, "path": "", "error": "", "ts": time.time()}
            self._copy_thread = threading.Thread(target=self._run_model_copy, args=(copy_id, files[:64]), name="model-copy", daemon=True)
            self._copy_thread.start()

    def _run_model_copy(self, copy_id: str, files: list) -> None:
        dest_dir = self.models_dir()
        status = self._copy_status
        try:
            clean = []
            for index, item in enumerate(files):
                name = Path(str((item or {}).get("name") or "")).name
                size = int((item or {}).get("size") or 0)
                if not name or name.startswith(".") or not name.lower().endswith(".gguf"):
                    raise RuntimeError(f"refused file name {name!r}")
                clean.append((index, name, max(0, size)))
            total = sum(size for _, _, size in clean)
            status["total"] = total
            dest_dir.mkdir(parents=True, exist_ok=True)
            free = free_space(dest_dir)
            need = sum(size for _, name, size in clean if not ((dest_dir / name).is_file() and (dest_dir / name).stat().st_size == size))
            if free is not None and need > free:
                raise RuntimeError(f"not enough free space in {dest_dir}: need {format_bytes(need)}, have {format_bytes(free)}")
            done_bytes = 0
            for index, name, size in clean:
                target = dest_dir / name
                if target.is_file() and target.stat().st_size == size:
                    done_bytes += size
                    status["bytes"] = done_bytes
                    continue
                part = dest_dir / f".{name}.anvil-part"
                offset = part.stat().st_size if part.is_file() else 0
                if offset > size:
                    part.unlink()
                    offset = 0
                url = str(self.cfg.get("master") or "").rstrip("/") + f"/api/cluster/model-copy/{copy_id}/{index}"
                headers = {
                    "User-Agent": f"anvil-worker/{AGENT_VERSION}",
                    "X-Anvil-Worker": str(self.cfg.get("worker_id") or ""),
                    "Authorization": f"Bearer {self.cfg.get('secret') or ''}",
                }
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                request = urllib.request.Request(url, headers=headers)
                kwargs = {"timeout": 60}
                opener = None
                if url.startswith("https://"):
                    ctx = _ssl_context(self.cfg)
                    kwargs["context"] = ctx
                    if self.cfg.get("fingerprint"):
                        opener = urllib.request.build_opener(_PinnedHTTPSHandler(str(self.cfg.get("fingerprint") or ""), ctx))
                if opener is not None:
                    kwargs.pop("context", None)
                    opened = opener.open(request, timeout=60)
                else:
                    opened = urllib.request.urlopen(request, **kwargs)  # noqa: S310 (the master's URL)
                with opened as response:
                    if offset and getattr(response, "status", 200) != 206:
                        offset = 0
                    with open(part, "ab" if offset else "wb") as out:
                        written = offset
                        while True:
                            if self._copy_cancel.is_set():
                                raise RuntimeError("cancelled")
                            chunk = response.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            written += len(chunk)
                            status["bytes"] = done_bytes + written
                if part.stat().st_size != size:
                    raise RuntimeError(f"{name}: got {format_bytes(part.stat().st_size)} of {format_bytes(size)}")
                os.replace(part, target)
                done_bytes += size
                status["bytes"] = done_bytes
            status.update(state="done", path=str(dest_dir / clean[0][1]), ts=time.time())
            print(f"model copied from the master: {dest_dir / clean[0][1]}", flush=True)
        except Exception as exc:  # noqa: BLE001
            cancelled = self._copy_cancel.is_set()
            status.update(state="cancelled" if cancelled else "failed", error="" if cancelled else str(exc)[:300], ts=time.time())
            print(f"model copy {copy_id} {'cancelled' if cancelled else 'failed'}: {exc}", flush=True)
        finally:
            self._copy_done_ids.append(copy_id)
            del self._copy_done_ids[:-20]

    # ---- v1.5.10i: RPC cache clear --------------------------------------------------------
    def request_cache_clear(self, command_id: str, source: str = "master") -> None:
        command_id = re.sub(r"[^A-Za-z0-9_.\-]", "", str(command_id or ""))[:64] or f"local-{int(time.time())}"
        with self._cache_lock:
            if command_id in self._cache_done_ids:
                return
            if self._cache_thread and self._cache_thread.is_alive():
                return  # one clear at a time; the master keeps the command queued
            self._cache_status = {"id": command_id, "state": "clearing", "freed_bytes": 0, "error": "", "source": source, "ts": time.time()}
            self._cache_thread = threading.Thread(target=self._run_cache_clear, args=(command_id, source), name="cache-clear", daemon=True)
            self._cache_thread.start()

    def _run_cache_clear(self, command_id: str, source: str = "master") -> None:
        print(f"clearing the RPC cache (request {command_id}) …", flush=True)
        result: dict = {"ok": False, "freed_bytes": 0, "error": "cache clear did not run"}
        try:
            self.rpc.pause()
            time.sleep(0.5)
            result = clear_cache_contents(self.cfg)
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "freed_bytes": 0, "error": str(exc)}
        finally:
            self.rpc.resume()
        state = "done" if result.get("ok") else "failed"
        status = {
            "id": command_id,
            "state": state,
            "freed_bytes": int(result.get("freed_bytes") or 0),
            "error": str(result.get("error") or "")[:300],
            "cache_dir": str(result.get("cache_dir") or rpc_cache_dir(self.cfg)),
            "source": source,
            "ts": time.time(),
        }
        with self._cache_lock:
            self._cache_status = status
            self._cache_done_ids.append(command_id)
            del self._cache_done_ids[:-20]
        try:
            tmp = cache_clear_result_path().with_suffix(".tmp")
            tmp.write_text(json.dumps(status))
            os.replace(tmp, cache_clear_result_path())
        except OSError:
            pass
        if state == "done":
            print(f"RPC cache cleared: freed {format_bytes(status['freed_bytes'])} in {status['cache_dir']}. rpc-server is starting again.", flush=True)
        else:
            print(f"RPC cache clear failed: {status['error']}", flush=True)

    def check_local_cache_clear(self) -> None:
        """`anvil-worker cache-clear` drops a request file when the worker runs in the background."""
        path = cache_clear_request_path()
        try:
            if not path.exists():
                return
            text = path.read_text(errors="replace").strip()
            path.unlink()
        except OSError:
            return
        self.request_cache_clear(text or f"local-{int(time.time())}", source="local")

    def serve_status(self) -> None:
        agent = self
        port = int(self.cfg.get("agent_port") or DEFAULT_AGENT_PORT)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):  # quiet
                return

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                status = agent.status()
                if self.path.startswith("/status"):
                    self._send(200, json.dumps(status).encode(), "application/json")
                elif self.path in {"/", "/index.html"}:
                    self._send(200, render_status_page(status).encode(), "text/html; charset=utf-8")
                else:
                    self._send(404, b"not found", "text/plain")

        try:
            self.httpd = ThreadingHTTPServer((str(self.cfg.get("agent_bind") or "0.0.0.0"), port), Handler)
        except OSError as exc:
            print(
                f"Status page port {port} is already in use ({exc}). "
                "An older Anvil worker may still be running. Stop it (sudo systemctl stop anvil-worker) instead of starting a second copy.",
                file=sys.stderr,
            )
            return
        threading.Thread(target=self.httpd.serve_forever, name="status-page", daemon=True).start()

    def status(self) -> dict:
        return {
            "agent_version": AGENT_VERSION,
            "name": self.cfg.get("name") or socket.gethostname(),
            "worker_id": self.cfg.get("worker_id") or "",
            "master": self.cfg.get("master") or "",
            "master_state": self.master_state,
            "master_error": self.master_error,
            "last_heartbeat": self.last_ok,
            "disabled_on_master": self.disabled,
            "rpc": self.rpc.state(),
            "local_server": self.local.state(),
            "llama_build": self.cfg.get("llama_build") or "",
            "master_llama_build": self.cfg.get("master_llama_build") or "",
            "telemetry": self.last_telemetry or telemetry(),
            "endpoints": [{"model": e.get("model"), "url": e.get("url")} for e in local_endpoints(self.cfg, self.local.state())],
        }

    def run(self) -> None:
        _write_worker_pid()
        signal.signal(signal.SIGTERM, lambda *_: self._stop.set())
        signal.signal(signal.SIGINT, lambda *_: self._stop.set())
        cpu_percent()
        self.serve_status()
        if joined(self.cfg):
            self.rpc.start()
            self.local.start()
        failures = 0
        while not self._stop.is_set():
            self.check_local_cache_clear()
            if self.removed:
                self.rpc.stop()
                self.local.stop()
                self._stop.wait(5)
                continue
            if not joined(self.cfg):
                self._stop.wait(5)
                continue
            ok = self.heartbeat_once()
            failures = 0 if ok else failures + 1
            # Back off gently while the master is unreachable; rpc-server keeps running.
            wait = self.interval if ok else min(60.0, self.interval * (1 + min(failures, 5)))
            self._stop.wait(wait)
        self.rpc.stop()
        self.local.stop()
        if self.httpd:
            self.httpd.shutdown()
        _clear_worker_pid()


def render_status_page(status: dict) -> str:
    esc = lambda v: html.escape(str(v if v is not None else ""))  # noqa: E731
    tele = status.get("telemetry") or {}
    rpc = status.get("rpc") or {}
    local = status.get("local_server") or {}

    def gb(value) -> str:
        try:
            return f"{float(value) / 1024 ** 3:.1f} GB"
        except (TypeError, ValueError):
            return "–"

    gpus = "".join(
        f"<tr><td>{esc(g.get('name'))}</td><td>{esc(g.get('util'))}%</td><td>{gb(g.get('vram_used'))} / {gb(g.get('vram_total'))}</td><td>{esc(g.get('temp'))}°C</td></tr>"
        for g in tele.get("gpus") or []
    ) or "<tr><td colspan=4>No NVIDIA GPU detected</td></tr>"
    good = status.get("master_state") == "connected"
    rpc_ok = bool(rpc.get("running") or rpc.get("in_use"))
    rpc_label = rpc.get("label") or ("in use" if rpc.get("in_use") else ("running" if rpc.get("running") else "down"))
    cache_line = ""
    if rpc.get("cache_enabled") and rpc.get("cache_dir"):
        cache_line = f"<br><b>cache:</b> {esc(rpc.get('cache_dir'))} · {esc(format_bytes(int(rpc.get('cache_bytes') or 0)))}"
    ago = f"{time.time() - status['last_heartbeat']:.0f}s ago" if status.get("last_heartbeat") else "never"
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>anvil-worker · {esc(status.get('name'))}</title>
<style>body{{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:2rem;max-width:56rem}}
.card{{background:#1c1c1c;border:1px solid #333;border-radius:10px;padding:1rem 1.25rem;margin:0 0 1rem}}
.ok{{color:#5fd38d}}.bad{{color:#ff7b72}}td,th{{padding:.25rem .75rem .25rem 0;text-align:left}}h1{{font-size:1.4rem}}</style></head><body>
<h1>Anvil-LLM worker · {esc(status.get('name'))}</h1>
<div class="card"><b>Master:</b> {esc(status.get('master') or 'not joined')} —
<span class="{'ok' if good else 'bad'}">{esc(status.get('master_state'))}</span> (last heartbeat {esc(ago)})
{('<br><span class="bad">' + esc(status.get('master_error')) + '</span>') if status.get('master_error') else ''}
{('<br><span class="bad">Removed, run setup again.</span>') if status.get('master_state') == 'removed' else ''}
{('<br><span class="bad">Disabled on the master.</span>') if status.get('disabled_on_master') else ''}</div>
<div class="card"><b>rpc-server:</b> <span class="{'ok' if rpc_ok else 'bad'}">{esc(rpc_label)}</span>
on port {esc(rpc.get('port'))} · build {esc(status.get('llama_build') or '?')} (master {esc(status.get('master_llama_build') or '?')})
· restarts {esc(rpc.get('restarts'))}{(' · ' + esc(rpc.get('error'))) if rpc.get('error') else ''}{cache_line}</div>
<div class="card"><b>local llama-server:</b> <span class="{'ok' if local.get('healthy') else 'bad'}">{'healthy' if local.get('healthy') else ('running' if local.get('running') else ('disabled' if not local.get('enabled') else 'down'))}</span>
{(' · ' + esc(local.get('name'))) if local.get('name') else ''}{(' · ' + esc(local.get('url'))) if local.get('url') else ''}
on port {esc(local.get('port') or DEFAULT_SERVER_PORT)} · restarts {esc(local.get('restarts') or 0)}
{(' · ' + esc(local.get('error'))) if local.get('error') else ''}</div>
<div class="card"><b>CPU</b> {esc(tele.get('cpu_percent'))}% · <b>RAM</b> {gb(tele.get('ram_used'))} / {gb(tele.get('ram_total'))}
· <b>Load</b> {esc(', '.join(f'{x:.2f}' for x in tele.get('load') or []))}
<table><tr><th>GPU</th><th>Use</th><th>VRAM</th><th>Temp</th></tr>{gpus}</table></div>
<p style="color:#888">anvil-worker {esc(status.get('agent_version'))} · JSON at <a style="color:#8ab4f8" href="/status">/status</a></p>
</body></html>"""


# ---------------------------------------------------------------------------------------
# install / join / leave / uninstall
# ---------------------------------------------------------------------------------------
def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        value = input(f"{prompt}{suffix}: ").strip()
    except EOFError:
        value = ""
    return value or default


def install_deps(backend: str, say=print) -> None:
    if os.environ.get("ANVIL_WORKER_SKIP_DEPS") == "1" or not is_root() or not shutil.which("apt-get"):
        return
    packages = ["ca-certificates", "libgomp1", "libcurl4"]
    if backend == "vulkan":
        packages += ["libvulkan1", "mesa-vulkan-drivers"]
    say("  Installing libraries: " + " ".join(packages))
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    subprocess.run(["apt-get", "update", "-qq"], check=False, env=env)
    result = subprocess.run(["apt-get", "install", "-y", "-qq", *packages], check=False, env=env)
    if result.returncode != 0:
        # libcurl4 was renamed libcurl4t64 on Ubuntu 24.04+.
        alt = [p if p != "libcurl4" else "libcurl4t64" for p in packages]
        subprocess.run(["apt-get", "install", "-y", "-qq", *alt], check=False, env=env)


def default_backend() -> str:
    if is_windows():
        return "cuda" if nvidia_smi() else "cpu"
    if nvidia_smi() or (Path("/dev/dri/renderD128").exists() and shutil.which("vulkaninfo")):
        return "vulkan"
    return "cpu"


def _copy_agent_into_home() -> Path:
    home = home_dir()
    home.mkdir(parents=True, exist_ok=True)
    target = home / "anvil_worker.py"
    if Path(__file__).resolve() != target.resolve():
        shutil.copy2(__file__, target)
    try:
        target.chmod(0o755)
    except OSError:
        pass
    return target


# ---------------------------------------------------------------------------------------
# autostart (optional) + background worker for this session
# ---------------------------------------------------------------------------------------
WORKER_PID_FILE = "anvil-worker.pid"


def _no_systemd_env() -> bool:
    return os.environ.get("ANVIL_WORKER_NO_SYSTEMD") == "1"


def worker_pid_path() -> Path:
    return home_dir() / WORKER_PID_FILE


def _write_worker_pid() -> None:
    try:
        path = worker_pid_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(os.getpid()))
    except OSError:
        pass


def _clear_worker_pid() -> None:
    try:
        path = worker_pid_path()
        if path.read_text().strip() == str(os.getpid()):
            path.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def _windows_pid_alive(pid: int) -> bool:
    # os.kill(pid, 0) calls TerminateProcess on Windows, so use OpenProcess instead.
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return kernel32.GetLastError() == 5  # ERROR_ACCESS_DENIED: exists, owned by someone else
        try:
            code = wintypes.DWORD()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == 259  # STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        return False


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if is_windows():
        return _windows_pid_alive(pid)
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        if stat.rsplit(")", 1)[-1].split()[0] == "Z":
            return False
    except (OSError, IndexError):
        pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_worker_pid() -> int:
    try:
        return int(worker_pid_path().read_text().strip())
    except (OSError, ValueError):
        return 0


def _find_worker_pids_fallback() -> list[int]:
    """Find `anvil-worker run` processes started before pid files existed."""
    me = os.getpid()
    found: list[int] = []
    if is_windows():
        script = (
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='pythonw.exe'\" | "
            "Where-Object { $_.CommandLine -match 'anvil[_-]worker(\\.py)?\"?\\s+run(\\s|$)' } | "
            "ForEach-Object { $_.ProcessId }"
        )
        try:
            result = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return []
        for line in (result.stdout or "").splitlines():
            if line.strip().isdigit() and int(line.strip()) != me:
                found.append(int(line.strip()))
        return found
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            argv = entry.joinpath("cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        parts = [p.decode(errors="replace") for p in argv if p]
        if len(parts) < 3 or "run" not in parts[1:]:
            continue
        script_name = Path(parts[1]).name if len(parts) > 1 else ""
        if script_name in {"anvil_worker.py", "anvil-worker", "agent.py"} and "run" in parts[2:]:
            found.append(int(entry.name))
    return found


def worker_process_pids() -> list[int]:
    pid = _read_worker_pid()
    if pid and pid != os.getpid() and process_alive(pid):
        return [pid]
    return [p for p in _find_worker_pids_fallback() if process_alive(p)]


def _agent_script_path() -> Path:
    target = home_dir() / "anvil_worker.py"
    if target.exists():
        return target
    return _copy_agent_into_home()


def start_background_worker(say=print) -> bool:
    """Start `anvil-worker run` detached, so it keeps running after setup (or its window) closes."""
    existing = worker_process_pids()
    if existing:
        say(f"  The worker is already running (pid {', '.join(map(str, existing))}).")
        return True
    target = _agent_script_path()
    log_path = home_dir() / "logs" / "anvil-worker.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "ab")
    except OSError:
        log = subprocess.DEVNULL
    kwargs: dict = {"stdin": subprocess.DEVNULL, "stdout": log, "stderr": subprocess.STDOUT, "cwd": str(home_dir())}
    if is_windows():
        # CREATE_NO_WINDOW (hidden console, inherited by rpc-server and helpers) | CREATE_NEW_PROCESS_GROUP.
        # DETACHED_PROCESS left the worker without a console, so each child opened a visible cmd window.
        detached = 0x08000000 | 0x00000200
        breakaway = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB
        kwargs["creationflags"] = detached | breakaway
    else:
        kwargs["start_new_session"] = True
    cmd = [sys.executable, str(target), "run"]
    try:
        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except OSError:
            if not is_windows():
                raise
            kwargs["creationflags"] = detached  # job does not allow breakaway
            proc = subprocess.Popen(cmd, **kwargs)
    except OSError as exc:
        say(f"  Could not start the worker in the background ({exc}). Start it with: anvil-worker run")
        return False
    finally:
        if log is not subprocess.DEVNULL:
            log.close()
    try:
        worker_pid_path().write_text(str(proc.pid))
    except OSError:
        pass
    time.sleep(1.0)
    if proc.poll() is not None:
        say(f"  The worker stopped straight away (exit {proc.returncode}). See {log_path}, or run: anvil-worker run")
        return False
    say(f"  Worker started in the background for this session (pid {proc.pid}). Log: {log_path}")
    if not autostart_state()[0]:
        say("  It will not start by itself after a reboot or log-out. To start it again later, run: anvil-worker run")
    return True


def stop_worker_processes(say=print) -> bool:
    pids = worker_process_pids()
    if not pids:
        return False
    for pid in pids:
        if is_windows():
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            continue
    deadline = time.time() + 10
    while time.time() < deadline and any(process_alive(p) for p in pids):
        time.sleep(0.2)
    for pid in pids:
        if process_alive(pid) and not is_windows():
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    try:
        worker_pid_path().unlink(missing_ok=True)
    except OSError:
        pass
    return True


# ----- Windows scheduled task helpers -----
def _schtasks(*args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["schtasks", *args], capture_output=True, text=True, check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(["schtasks", *args], 1, "", str(exc))


def _access_denied(result: subprocess.CompletedProcess) -> bool:
    text = f"{result.stdout or ''} {result.stderr or ''}".lower()
    return "access is denied" in text or "access denied" in text or "0x80070005" in text


def windows_task_exists() -> bool:
    if not is_windows() or not shutil.which("schtasks"):
        return False
    return _schtasks("/Query", "/TN", TASK_NAME).returncode == 0


def _windows_user() -> str:
    user = os.environ.get("USERNAME") or ""
    domain = os.environ.get("USERDOMAIN") or ""
    return f"{domain}\\{user}" if domain and user else user


def windows_startup_launcher() -> Path | None:
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / f"{TASK_NAME}.cmd"


def _task_launcher() -> Path:
    target = _copy_agent_into_home()
    launcher = home_dir() / "run-anvil-worker.cmd"
    # set ANVIL_WORKER_HOME so the worker uses this folder even if it is started from elsewhere.
    cmd = '@echo off\r\nset "ANVIL_WORKER_HOME={home}"\r\ncd /d "{home}"\r\n"{python}" "{target}" run\r\n'.format(
        home=home_dir(), python=sys.executable, target=target
    )
    launcher.write_text(cmd, encoding="utf-8")
    return launcher


def install_scheduled_task(say=print, start_now: bool = True) -> bool:
    """Start the worker at logon via a per-user scheduled task (not a Windows service).

    The task is registered for the current user only (/RU <user> /IT), so that user can
    remove it later without an administrator terminal. If that fails, fall back to a
    launcher in the user's Startup folder, which is also removable without admin.
    """
    if _no_systemd_env():
        say("  (Skipping the logon task; run 'anvil-worker run' yourself to keep the worker online.)")
        return False
    problems: list[str] = []
    if shutil.which("schtasks"):
        launcher = _task_launcher()
        tr = f'"{launcher}"' if " " in str(launcher) else str(launcher)
        base = ["schtasks", "/Create", "/TN", TASK_NAME, "/TR", tr, "/SC", "ONLOGON", "/RL", "LIMITED", "/F"]
        user = _windows_user()
        attempts = [base + ["/RU", user, "/IT"]] if user else [base]
        for create in attempts:
            try:
                result = subprocess.run(create, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=60)
            except subprocess.TimeoutExpired:
                problems.append("schtasks timed out")
                continue
            except OSError as exc:
                problems.append(str(exc))
                continue
            if result.returncode == 0 and windows_task_exists():
                if start_now:
                    _schtasks("/Run", "/TN", TASK_NAME)
                say(f"  Scheduled task '{TASK_NAME}' will start the worker when you log in.")
                return True
            problems.append((result.stderr or result.stdout or "").strip() or f"exit {result.returncode}")
    else:
        problems.append("schtasks not found")
    startup = windows_startup_launcher()
    if startup is not None:
        try:
            launcher = _task_launcher()
            startup.parent.mkdir(parents=True, exist_ok=True)
            startup.write_text(f'@echo off\r\nstart "" /min "{launcher}"\r\n', encoding="utf-8")
            say(f"  Could not create the scheduled task ({'; '.join(problems)}).")
            say(f"  Added a Startup-folder launcher instead: {startup}")
            return True
        except OSError as exc:
            problems.append(f"Startup folder: {exc}")
    say(f"  Could not set up autostart ({'; '.join(problems)}).")
    return False


def remove_windows_autostart(say=print) -> bool:
    """Remove the logon task and Startup-folder launcher. True if nothing is left."""
    clean = True
    startup = windows_startup_launcher()
    if startup is not None and startup.exists():
        try:
            startup.unlink()
            say("  Removed the Startup-folder launcher.")
        except OSError as exc:
            clean = False
            say(f"  Could not remove {startup} ({exc}). Delete that file yourself.")
    if windows_task_exists():
        result = _schtasks("/Delete", "/TN", TASK_NAME, "/F")
        if result.returncode == 0 and not windows_task_exists():
            say(f"  Removed the logon scheduled task '{TASK_NAME}'.")
        else:
            clean = False
            detail = (result.stderr or result.stdout or "").strip() or f"exit {result.returncode}"
            if _access_denied(result):
                say(f"  Could not remove the scheduled task '{TASK_NAME}': Access is denied (it was probably created by an administrator).")
            else:
                say(f"  Could not remove the scheduled task '{TASK_NAME}' ({detail}).")
            say("  Open Command Prompt or PowerShell as administrator and run:")
            say(f"    schtasks /Delete /TN {TASK_NAME} /F")
    return clean


# ----- Linux systemd helpers -----
def _systemctl(*args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["systemctl", *args], capture_output=True, text=True, check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(["systemctl", *args], 1, "", str(exc))


def linux_service_installed() -> bool:
    if is_windows() or not shutil.which("systemctl") or _no_systemd_env():
        return False
    return Path(f"/etc/systemd/system/{SERVICE_NAME}.service").exists()


def linux_service_enabled() -> bool:
    if not linux_service_installed():
        return False
    return _systemctl("is-enabled", SERVICE_NAME).stdout.strip() in {"enabled", "enabled-runtime", "alias", "static"}


def linux_service_active() -> bool:
    if not linux_service_installed():
        return False
    return _systemctl("is-active", SERVICE_NAME).stdout.strip() == "active"


def autostart_state() -> tuple[bool, str]:
    """(enabled, description)"""
    if is_windows():
        parts = []
        if windows_task_exists():
            parts.append(f"scheduled task '{TASK_NAME}'")
        startup = windows_startup_launcher()
        if startup is not None and startup.exists():
            parts.append("Startup-folder launcher")
        return (bool(parts), " and ".join(parts) if parts else "no logon task")
    if linux_service_enabled():
        return (True, f"systemd service '{SERVICE_NAME}'")
    if linux_service_installed():
        return (False, f"systemd service '{SERVICE_NAME}' is installed but disabled")
    return (False, "no systemd service")


def install_service(say=print, start_now: bool = True) -> bool:
    """Install autostart: systemd on Linux (root), a logon scheduled task on Windows."""
    if is_windows():
        return install_scheduled_task(say, start_now=start_now)
    if not is_root() or not shutil.which("systemctl") or _no_systemd_env():
        say("  (No systemd/root: run 'anvil-worker run' yourself to keep the worker online.)")
        return False
    home = home_dir()
    home.mkdir(parents=True, exist_ok=True)
    target = home / "anvil_worker.py"
    if Path(__file__).resolve() != target.resolve():
        shutil.copy2(__file__, target)
    target.chmod(0o755)
    wrapper = Path("/usr/local/bin/anvil-worker")
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {target} \"$@\"\n")
    wrapper.chmod(0o755)
    if shutil.which("useradd") and subprocess.run(["id", SERVICE_USER], capture_output=True).returncode != 0:
        subprocess.run(["useradd", "--system", "--no-create-home", "--shell", "/usr/sbin/nologin", SERVICE_USER], check=False)
    for group in ("video", "render"):
        subprocess.run(["usermod", "-aG", group, SERVICE_USER], capture_output=True, check=False)
    subprocess.run(["chown", "-R", f"{SERVICE_USER}:{SERVICE_USER}", str(home)], check=False)
    _chown_service_user(config_path())
    unit = f"""[Unit]
Description=Anvil-LLM cluster worker (rpc-server + telemetry)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User={SERVICE_USER}
Environment=PYTHONUNBUFFERED=1
ExecStart={sys.executable} {target} run
Restart=always
RestartSec=3
KillMode=control-group

[Install]
WantedBy=multi-user.target
"""
    Path(f"/etc/systemd/system/{SERVICE_NAME}.service").write_text(unit)
    _systemctl("daemon-reload")
    _systemctl("enable", SERVICE_NAME)
    if start_now:
        _systemctl("restart", SERVICE_NAME)
    say(f"  systemd service '{SERVICE_NAME}' will start the worker at boot.")
    return linux_service_enabled()


def remove_autostart(say=print) -> bool:
    """Turn autostart off without stopping a worker that is running now."""
    if is_windows():
        return remove_windows_autostart(say)
    if linux_service_installed():
        result = _systemctl("disable", SERVICE_NAME)
        if linux_service_enabled():
            detail = (result.stderr or result.stdout or "").strip() or f"exit {result.returncode}"
            say(f"  Could not disable the systemd service '{SERVICE_NAME}' ({detail}).")
            say(f"  Run: sudo systemctl disable {SERVICE_NAME}")
            return False
        say(f"  systemd service '{SERVICE_NAME}' will no longer start at boot.")
    return True


def _worker_running_now(cfg: dict) -> bool:
    if linux_service_active() or worker_process_pids():
        return True
    port = int(cfg.get("agent_port") or DEFAULT_AGENT_PORT)
    return port_open("127.0.0.1", port, timeout=0.5)


def ensure_worker_running(say=print) -> bool:
    """Make sure a worker runs for this session, without relying on autostart."""
    if linux_service_active():
        return True
    if not is_windows() and linux_service_enabled() and is_root():
        _systemctl("start", SERVICE_NAME)
        if linux_service_active():
            say(f"  Started service '{SERVICE_NAME}'.")
            return True
    if worker_process_pids():
        return True
    if is_windows() and windows_task_exists() and _schtasks("/Run", "/TN", TASK_NAME).returncode == 0:
        time.sleep(1.5)
        say(f"  Started the worker through the logon task '{TASK_NAME}'.")
        return True
    cfg = load_config()
    port = int(cfg.get("agent_port") or DEFAULT_AGENT_PORT)
    if port_open("127.0.0.1", port, timeout=0.5):
        return True  # a worker started earlier (for example by the logon task) with no pid file
    return start_background_worker(say)


def restart_autostart(say=print) -> None:
    """Restart a running worker so it picks up a rpc-server that was just installed."""
    if not is_windows() and linux_service_active():
        result = _systemctl("restart", SERVICE_NAME)
        if result.returncode == 0:
            say(f"  Restarted service '{SERVICE_NAME}' so it uses the rpc-server just installed.")
        else:
            say(f"  Could not restart service '{SERVICE_NAME}'. Run: sudo systemctl restart {SERVICE_NAME}")
        return
    if worker_process_pids():
        stop_worker_processes(say)
        time.sleep(0.4)
        if start_background_worker(say):
            say("  Restarted the background worker so it uses the rpc-server just installed.")
        return
    if is_windows() and windows_task_exists():
        _schtasks("/End", "/TN", TASK_NAME)
        time.sleep(0.4)
        if _schtasks("/Run", "/TN", TASK_NAME).returncode == 0:
            say(f"  Restarted scheduled task '{TASK_NAME}' so it uses the rpc-server just installed.")
            return
    cfg = load_config()
    port = int(cfg.get("agent_port") or DEFAULT_AGENT_PORT)
    if port_open("127.0.0.1", port, timeout=0.5):
        say("  The worker is running but setup cannot find its process. Restart it yourself so it uses the rpc-server just installed:")
        say("    stop the running 'anvil-worker run', then run: anvil-worker run")
        return
    start_background_worker(say)


def remove_scheduled_task(say=print) -> bool:
    if not is_windows():
        return True
    return remove_windows_autostart(say)


def _stdin_is_tty() -> bool:
    try:
        return bool(sys.stdin) and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def decide_autostart(args, say=print) -> bool | None:
    """True/False from flags, else ask (default No). None means conflicting flags."""
    yes = bool(getattr(args, "autostart", False))
    no = bool(getattr(args, "no_autostart", False) or getattr(args, "no_service", False))
    if yes and no:
        say("Use either --autostart or --no-autostart, not both.")
        return None
    if yes:
        return True
    if no:
        return False
    if not _stdin_is_tty():
        return False
    enabled, _detail = autostart_state()
    if enabled:
        say("  Autostart is currently on for this worker.")
    try:
        answer = input("Start the worker automatically when you log in? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    return answer.startswith("y")


def _startup_exists() -> bool:
    startup = windows_startup_launcher() if is_windows() else None
    return bool(startup and startup.exists())


def apply_autostart_choice(want: bool, say=print) -> None:
    if want:
        if not install_service(say, start_now=False):
            say("  Autostart is not set up.")
        ensure_worker_running(say)
        return
    enabled, _detail = autostart_state()
    if enabled or _startup_exists():
        remove_autostart(say)
    else:
        say("  Autostart is off. The worker will not start by itself when you log in.")
    ensure_worker_running(say)


def cmd_autostart(args, say=print) -> int:
    action = (getattr(args, "autostart_action", "") or "status").lower()
    if action == "status":
        enabled, detail = autostart_state()
        say(f"Autostart: {'on' if enabled else 'off'} ({detail})")
        pids = worker_process_pids()
        if linux_service_active():
            say(f"Worker:    running (systemd service '{SERVICE_NAME}')")
        elif pids:
            say(f"Worker:    running (pid {', '.join(map(str, pids))})")
        else:
            cfg = load_config()
            port = int(cfg.get("agent_port") or DEFAULT_AGENT_PORT)
            say("Worker:    running" if port_open("127.0.0.1", port, timeout=0.5) else "Worker:    not running")
        return 0
    if action == "on":
        if install_service(say, start_now=False):
            ensure_worker_running(say)
            return 0
        return 1
    if action == "off":
        ok = remove_autostart(say)
        enabled, _detail = autostart_state()
        if ok and not enabled:
            say("Autostart is off. A worker that is running now keeps running until you stop it or log out.")
        return 0 if ok else 1
    say("Use: anvil-worker autostart on|off|status")
    return 2


def autostart_menu(args) -> None:
    enabled, detail = autostart_state()
    print(f"\nAutostart is {'on' if enabled else 'off'} ({detail}).")
    print("  1) Turn autostart on (start the worker when you log in)")
    print("  2) Turn autostart off")
    print("  0) Back")
    choice = ask("Choose", "0")
    parser = build_parser()
    if choice == "1":
        cmd_autostart(parser.parse_args(["autostart", "on"]))
    elif choice == "2":
        cmd_autostart(parser.parse_args(["autostart", "off"]))

def cmd_join(args, say=print) -> int:
    if getattr(args, "autostart", False) and (getattr(args, "no_autostart", False) or getattr(args, "no_service", False)):
        say("Use either --autostart or --no-autostart, not both.")
        return 2
    cfg = load_config()
    interactive = not (args.master and args.token)
    master = normalize_master(args.master or (ask("Master address (e.g. https://192.168.1.143)", cfg.get("master", "")) if interactive else ""))
    token = args.token or (ask("Join token (Cluster tab on the master)") if interactive else "")
    if not master or not token:
        say("A master address and join token are both needed.")
        return 2
    fingerprint = str(getattr(args, "fingerprint", "") or cfg.get("fingerprint") or "").strip()
    already_joined = bool(cfg.get("worker_id") and cfg.get("secret"))
    insecure = bool((args.insecure or cfg.get("insecure")) and already_joined and not fingerprint)
    if master.startswith("https://") and not fingerprint and not (args.ca_file or cfg.get("ca_file")) and interactive and not insecure:
        typed = ask("Master certificate SHA-256 fingerprint (Cluster tab, blank for a publicly trusted certificate)", "").strip()
        if typed:
            fingerprint = typed
    name = args.name or (ask("Name for this worker", cfg.get("name") or socket.gethostname()) if interactive else cfg.get("name") or socket.gethostname())
    rpc_port = int(args.rpc_port or cfg.get("rpc_port") or DEFAULT_RPC_PORT)
    agent_port = int(args.agent_port or cfg.get("agent_port") or DEFAULT_AGENT_PORT)
    backend = (args.backend or cfg.get("backend") or default_backend()).lower()
    blocked = stop_stale_workers({"agent_port": agent_port, "rpc_port": rpc_port}, say)
    if blocked:
        say(blocked[0])
        return 1
    running_before = _worker_running_now(cfg)
    cfg.update({"master": master, "insecure": insecure, "name": name, "rpc_port": rpc_port, "agent_port": agent_port, "backend": backend})
    if fingerprint:
        cfg["fingerprint"] = fingerprint
        cfg["insecure"] = False
    if args.ca_file:
        cfg["ca_file"] = args.ca_file
    host = args.host or cfg.get("host") or local_ip_towards(master)
    cfg["host"] = host
    say(f"Joining {master} as '{name}' ({host}, rpc port {rpc_port}) …")
    try:
        reply = master_request(cfg, "POST", "/api/cluster/join", {
            "token": token, "name": name, "host": host, "rpc_port": rpc_port, "agent_port": agent_port,
            "machine_id": machine_id(), "info": host_info(),
        }, auth=False)
    except MasterError as exc:
        say(f"Join failed: {exc}")
        return 1
    cfg.update({
        "worker_id": reply["worker_id"], "secret": reply["secret"], "name": reply.get("name") or name,
        "host": reply.get("host") or host, "heartbeat_interval": reply.get("heartbeat_interval") or 2,
        "master_llama_build": reply.get("llama_build") or "",
    })
    save_config(cfg)
    say(f"  Joined. Worker id {cfg['worker_id']}.")
    setup_cache_dir(args, cfg, say)
    disk = load_config()  # setup_cache_dir may have saved rpc_cache_dir / data_dir
    for key in ("rpc_cache_dir", "data_dir"):
        if disk.get(key):
            cfg[key] = disk[key]
        else:
            cfg.pop(key, None)
    # rpc-server must be the same llama.cpp build as the master when that tag exists.
    llama_ok = False
    if not args.skip_llama:
        install_deps(backend, say)
        build = str(reply.get("llama_build") or cfg.get("master_llama_build") or "")
        say(f"  Installing llama.cpp rpc-server (master build {build or 'unknown'}, backend {backend}) …")
        existing = find_rpc_server(cfg)
        have_build = _valid_build_tag(str(cfg.get("llama_build") or ""))
        if existing:
            have_build = _valid_build_tag(llama_build_from_path(existing, cfg) or "") or have_build
        want_build = _valid_build_tag(build)
        if existing and (not want_build or want_build == have_build):
            say(f"  Using rpc-server at {existing}")
            remember_rpc_server(cfg, existing, backend=backend)
            llama_ok = True
        else:
            try:
                path = download_llama(build, backend, say, cfg)
                remember_rpc_server(cfg, path, backend=backend)
                say(f"  rpc-server ready: {path}")
                llama_ok = True
            except Exception as exc:  # noqa: BLE001
                say("")
                say("=" * 72)
                say("FAILED to install llama.cpp rpc-server.")
                say(f"  {exc}")
                say("This PC has joined the master, but rpc-server is not running,")
                say("so it cannot take a share of a model yet.")
                say("After fixing the error, run setup again on this machine.")
                if is_windows():
                    say('  In Command Prompt:  go to the folder with anvil-worker.bat and run:  anvil-worker.bat')
                    say("  then choose 1 and enter the master address and join token.")
                else:
                    say("  sudo anvil-worker setup --master … --token …")
                say("=" * 72)
                say("")
    else:
        llama_ok = bool(find_rpc_server(cfg))
    want_autostart = decide_autostart(args, say)
    if want_autostart is None:
        return 2
    apply_autostart_choice(want_autostart, say)
    if llama_ok and running_before:
        restart_autostart(say)
    if llama_ok:
        say(f"Done. Status page: http://{cfg['host']}:{agent_port}/  — it will show on the master's Cluster tab within a few seconds.")
    else:
        say(f"Joined, but rpc-server is missing. Status page: http://{cfg['host']}:{agent_port}/")
        return 1
    say("Note: rpc-server has no password. Keep the worker on your LAN/Tailscale only.")
    if is_windows():
        say(f"Note: Windows Firewall must allow inbound TCP {rpc_port} (RPC) and {agent_port} (status page). The installer asks to add those rules.")
        say("Note: splitting a model over a 1 Gbit LAN is often slow because RPC moves tensors between machines.")
    return 0


def cmd_leave(args, say=print) -> int:
    cfg = load_config()
    if not joined(cfg):
        say("This worker is not joined to a master.")
        return 0
    try:
        master_request(cfg, "POST", "/api/cluster/leave", {})
        say(f"Removed from {cfg.get('master')}.")
    except MasterError as exc:
        if exc.status not in (401, 404) and not getattr(args, "force", False):
            say(f"Could not tell the master ({exc}). Use --force to forget it anyway.")
            return 1
        say(f"Master said: {exc}. Forgetting it locally.")
    for key in ("worker_id", "secret"):
        cfg.pop(key, None)
    save_config(cfg)
    if is_windows():
        # Stay installed locally; just stop using the master. The logon task keeps the agent ready to rejoin.
        pass
    elif is_root() and shutil.which("systemctl") and os.environ.get("ANVIL_WORKER_NO_SYSTEMD") != "1":
        subprocess.run(["systemctl", "disable", "--now", SERVICE_NAME], check=False, capture_output=True)
    return 0


WINDOWS_WORKER_FILES = (
    "config.json",
    "config.tmp",
    "anvil_worker.py",
    "run-anvil-worker.cmd",
    "anvil-worker.pid",
    "cache-clear.request",
    "cache-clear.result.json",
)
WINDOWS_WORKER_DIRS = ("python", "logs")


def remove_windows_worker_files(cfg: dict, say=print) -> None:
    """Delete the worker's own files in its folder, leaving anything else (and the folder) alone."""
    home = home_dir()
    for name in WINDOWS_WORKER_FILES:
        try:
            (home / name).unlink(missing_ok=True)
        except OSError:
            pass
    for name in WINDOWS_WORKER_DIRS:
        shutil.rmtree(home / name, ignore_errors=True)
    # Downloaded llama.cpp builds and the default RPC cache live in the worker folder too,
    # unless the user moved them to another drive (those are reported, not deleted).
    for folder in (home / "llama", home / "rpc-cache"):
        if folder.is_dir() and not _is_root_path(folder):
            shutil.rmtree(folder, ignore_errors=True)
    data = data_dir(cfg)
    if _path_within(data, home) and not _same_path(data, home) and data.is_dir():
        shutil.rmtree(data, ignore_errors=True)


def cmd_uninstall(args, say=print) -> int:
    cfg = load_config()
    if joined(cfg):
        args.force = True
        cmd_leave(args, say)
    if is_windows():
        port = int(local_server_settings(cfg).get("port") or 0)
        if port:
            ensure_windows_firewall_port(port, remove=True, say=say)
        remove_scheduled_task(say)
    elif is_root() and shutil.which("systemctl") and os.environ.get("ANVIL_WORKER_NO_SYSTEMD") != "1":
        subprocess.run(["systemctl", "disable", "--now", SERVICE_NAME], check=False, capture_output=True)
        Path(f"/etc/systemd/system/{SERVICE_NAME}.service").unlink(missing_ok=True)
        subprocess.run(["systemctl", "daemon-reload"], check=False)
        Path("/usr/local/bin/anvil-worker").unlink(missing_ok=True)
        if shutil.which("userdel"):
            subprocess.run(["userdel", SERVICE_USER], check=False, capture_output=True)
    stop_worker_processes(say)
    if is_windows():
        # v1.6.1c: the worker folder is the folder anvil-worker.bat was run from, which may hold
        # the user's own files. Remove only the worker's own files and folders.
        remove_windows_worker_files(cfg, say)
    else:
        shutil.rmtree(home_dir(), ignore_errors=True)
        path = config_path()
        path.unlink(missing_ok=True)
        try:
            path.parent.rmdir()
        except OSError:
            pass
    say("anvil-worker removed (llama.cpp download, config and service).")
    leftovers = []
    for folder in (rpc_cache_dir(cfg), llama_root(cfg)):
        if folder.is_dir() and not _path_within(folder, home_dir()) and folder not in leftovers:
            leftovers.append(folder)
    for folder in leftovers:
        say(f"  Left on the other drive (delete it yourself if you want the space back): {folder} ({format_bytes(dir_size(folder))})")
    return 0


def cmd_status(_args, say=print) -> int:
    cfg = load_config()
    if not cfg:
        say("Not set up yet. Run 'anvil-worker' and choose 1.")
        return 0
    port = int(cfg.get("agent_port") or DEFAULT_AGENT_PORT)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=3) as response:  # noqa: S310
            status = json.loads(response.read().decode())
    except Exception:  # noqa: BLE001
        status = None
    say(f"Name:    {cfg.get('name')}")
    say(f"Master:  {cfg.get('master') or '-'} ({'joined' if joined(cfg) else 'not joined'})")
    say(f"Address: {cfg.get('host')}  rpc {cfg.get('rpc_port') or DEFAULT_RPC_PORT}  status page {port}")
    if status:
        rpc = status.get("rpc") or {}
        local = status.get("local_server") or {}
        rpc_label = rpc.get("label") or ("in use" if rpc.get("in_use") else ("up" if rpc.get("running") else "down"))
        say(f"Service: running · master {status.get('master_state')} · rpc-server {rpc_label} {rpc.get('error') or ''}")
        if rpc.get("cache_dir"):
            say(f"RPC cache: {rpc.get('cache_dir')} ({format_bytes(int(rpc.get('cache_bytes') or 0))})")
        if local.get("enabled") or local.get("configured"):
            label = "healthy" if local.get("healthy") else ("running" if local.get("running") else "down")
            say(f"Local llama-server: {label} · {local.get('name') or '-'} {local.get('url') or ''} {local.get('error') or ''}")
        else:
            say("Local llama-server: not configured (menu 5 or 'anvil-worker server')")
    else:
        say("Service: not running")
        cache = rpc_cache_dir(cfg)
        say(f"RPC cache: {cache} ({format_bytes(dir_size(cache) if cache.is_dir() else 0)})")
        local = local_server_settings(cfg)
        if local:
            say(f"Local llama-server: configured but the agent is not running ({local.get('name') or local.get('model')})")
    return 0



def _parse_positive_int(value, default: int, lo: int, hi: int, label: str) -> int:
    if value in (None, "", -1):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number") from exc
    if number < lo or number > hi:
        raise ValueError(f"{label} must be between {lo} and {hi}")
    return number


def apply_local_server_config(cfg: dict, *, model: str, name: str = "", ngl=None, ctx=None, port=None, flash_attn: bool = False, enabled: bool = True) -> dict:
    path = validate_gguf(normalize_model_path(model))
    current = local_server_settings(cfg)
    settings = dict(current)
    settings["model"] = str(path)
    settings["name"] = (name or settings.get("name") or path.stem).strip() or path.stem
    settings["ngl"] = _parse_positive_int(ngl, int(current.get("ngl") or DEFAULT_SERVER_NGL), 0, 999, "GPU layers")
    settings["ctx"] = _parse_positive_int(ctx, int(current.get("ctx") or DEFAULT_SERVER_CTX), 256, 1048576, "Context size")
    settings["port"] = _parse_positive_int(port, int(current.get("port") or DEFAULT_SERVER_PORT), 1, 65535, "Port")
    settings["flash_attn"] = bool(flash_attn)
    settings["enabled"] = bool(enabled)
    ensure_local_api_key(settings)
    cfg["local_server"] = settings
    if not enabled:
        cfg["endpoints"] = []
    save_config(cfg)
    return settings


def _cli_wants_server_action(args) -> bool:
    return bool(
        getattr(args, "model", "")
        or getattr(args, "disable", False)
        or getattr(args, "remove_server", False)
        or getattr(args, "enable", False)
    )


def cmd_server(args, say=print) -> int:
    """Configure, enable, disable or remove the worker's own llama-server."""
    cfg = load_config()
    if not cfg:
        say("Not set up yet. Run 'anvil-worker' and choose 1 first.")
        return 1
    current = local_server_settings(cfg)
    if getattr(args, "remove_server", False):
        cfg.pop("local_server", None)
        cfg["endpoints"] = []
        save_config(cfg)
        ensure_windows_firewall_port(int(current.get("port") or DEFAULT_SERVER_PORT), remove=True, say=say)
        say("Local llama-server config removed. The running agent will stop it shortly.")
        return 0
    if getattr(args, "disable", False):
        if not current:
            say("No local llama-server is configured.")
            return 0
        current["enabled"] = False
        cfg["local_server"] = current
        cfg["endpoints"] = []
        save_config(cfg)
        ensure_windows_firewall_port(int(current.get("port") or DEFAULT_SERVER_PORT), remove=True, say=say)
        say("Local llama-server disabled. The running agent will stop it shortly.")
        return 0
    if not _cli_wants_server_action(args):
        if current:
            say(
                f"Current: {'enabled' if current.get('enabled') else 'disabled'} · "
                f"{current.get('name') or '-'} · {current.get('model')} · "
                f"port {current.get('port') or DEFAULT_SERVER_PORT} · "
                f"ngl {current.get('ngl') or DEFAULT_SERVER_NGL} · "
                f"ctx {current.get('ctx') or DEFAULT_SERVER_CTX}"
                + (" · flash-attn auto" if current.get("flash_attn") else "")
            )
        else:
            say("No local llama-server is configured yet.")
        say("Warning: running the local llama-server and an RPC split on the same GPU at once will compete for VRAM.")
        print("  1) Configure / enable")
        print("  2) Disable")
        print("  3) Remove")
        print("  0) Back")
        choice = ask("Choose", "1" if not current else "1")
        if choice == "2":
            args.disable = True
            return cmd_server(args, say=say)
        if choice == "3":
            args.remove_server = True
            return cmd_server(args, say=say)
        if choice in {"0", "q", "exit"}:
            return 0
        # fall through to configure
    try:
        model = str(getattr(args, "model", "") or "") or ask("Model file (.gguf)", str(current.get("model") or ""))
        path = validate_gguf(normalize_model_path(model))
        default_name = str(current.get("name") or path.stem)
        name = str(getattr(args, "model_name", "") or "")
        if not name:
            name = default_name if getattr(args, "model", "") else ask("Display / model name", default_name)
        ngl_in = getattr(args, "ngl", None)
        if ngl_in in (None, -1) and not getattr(args, "model", ""):
            ngl_in = ask("GPU layers (-ngl)", str(current.get("ngl") or DEFAULT_SERVER_NGL))
        ctx_in = getattr(args, "ctx", None)
        if not ctx_in and not getattr(args, "model", ""):
            ctx_in = ask("Context size", str(current.get("ctx") or DEFAULT_SERVER_CTX))
        port_in = getattr(args, "port", None)
        if not port_in and not getattr(args, "model", ""):
            port_in = ask("Port", str(current.get("port") or DEFAULT_SERVER_PORT))
        flash = bool(getattr(args, "flash_attn", False))
        if not getattr(args, "model", "") and not getattr(args, "flash_attn", False):
            flash = ask("Enable --flash-attn auto? (y/n)", "y" if current.get("flash_attn") else "n").lower().startswith("y")
        settings = apply_local_server_config(
            cfg,
            model=str(path),
            name=name,
            ngl=ngl_in,
            ctx=ctx_in,
            port=port_in,
            flash_attn=flash,
            enabled=True,
        )
    except ValueError as exc:
        say(str(exc))
        return 1
    say("Warning: running the local llama-server and an RPC split on the same GPU at once will compete for VRAM.")
    ensure_windows_firewall_port(int(settings["port"]), say=say)
    binary = find_llama_server(cfg)
    if binary is None:
        say("Note: llama-server was not found yet. Re-run 'anvil-worker' and choose 1 so llama.cpp is downloaded.")
    else:
        say(f"Using {binary}")
    say(
        f"Local llama-server enabled: {settings['name']}  {settings['model']}  "
        f"port {settings['port']}  ngl {settings['ngl']}  ctx {settings['ctx']}"
        + ("  flash-attn auto" if settings.get("flash_attn") else "")
    )
    say(f"When healthy it is advertised to the master as {settings['name']} at http://{cfg.get('host') or '<this-pc>'}:{settings['port']}")
    say("The running agent picks this up on its next loop — no extra restart is needed if the worker service is already up.")
    return 0


# ---------------------------------------------------------------------------------------
# cache / data drive (where the RPC tensor cache and llama.cpp downloads live)
# ---------------------------------------------------------------------------------------
LOW_SPACE_BYTES = 20 * 1024 ** 3


def free_space(path: Path) -> int | None:
    """Free bytes on the drive that holds ``path`` (walks up to an existing parent)."""
    probe = Path(path)
    for _ in range(64):
        if probe.exists():
            break
        if probe.parent == probe:
            return None
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def windows_fixed_drives() -> list[tuple[str, int]]:
    """[(``C:``, free_bytes), ...] for fixed (non-removable, non-network) drives on Windows."""
    if not is_windows():
        return []
    import ctypes

    drives: list[tuple[str, int]] = []
    try:
        kernel32 = ctypes.windll.kernel32
        mask = int(kernel32.GetLogicalDrives())
    except Exception:  # noqa: BLE001
        return []
    for index in range(26):
        if not mask & (1 << index):
            continue
        root = f"{chr(ord('A') + index)}:\\"
        try:
            if int(kernel32.GetDriveTypeW(ctypes.c_wchar_p(root))) != 3:  # DRIVE_FIXED
                continue
            free = ctypes.c_ulonglong(0)
            total = ctypes.c_ulonglong(0)
            total_free = ctypes.c_ulonglong(0)
            if not kernel32.GetDiskFreeSpaceExW(ctypes.c_wchar_p(root), ctypes.byref(free), ctypes.byref(total), ctypes.byref(total_free)):
                continue
        except Exception:  # noqa: BLE001
            continue
        drives.append((root[:2], int(free.value)))
    return drives


def suggested_cache_dir(drives: list[tuple[str, int]]) -> str:
    if not drives:
        return ""
    best = max(drives, key=lambda item: item[1])
    return f"{best[0]}\\Anvil-Worker\\rpc-cache"


def normalize_cache_input(text: str) -> str:
    """Strip quotes; on Windows a bare drive (``D``, ``D:``, ``D:\\``) means ``D:\\Anvil-Worker\\rpc-cache``."""
    value = str(text or "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    if is_windows():
        if re.fullmatch(r"[A-Za-z]", value):
            return f"{value.upper()}:\\Anvil-Worker\\rpc-cache"
        if re.fullmatch(r"[A-Za-z]:[\\/]?", value):
            return f"{value[0].upper()}:\\Anvil-Worker\\rpc-cache"
    return value


def data_dir_for_cache(cache: Path) -> Path:
    """Big-file folder that goes with a cache folder: the folder that contains it (llama.cpp goes next to the cache)."""
    parent = cache.parent
    if _same_path(parent, cache):
        return cache
    return parent


def validate_storage_dir(path: Path, say=print) -> bool:
    """Create the folder, check it is writable, warn when the drive has under ~20 GB free."""
    try:
        if path.exists() and not path.is_dir():
            say(f"  {path} is a file, not a folder.")
            return False
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".anvil-write-test-{os.getpid()}"
        probe.write_text("ok")
        probe.unlink()
    except OSError as exc:
        say(f"  Cannot use {path}: {exc}")
        return False
    free = free_space(path)
    if free is not None and free < LOW_SPACE_BYTES:
        say(f"  Warning: only {format_bytes(free)} free on that drive. About 20 GB is recommended for the RPC cache.")
    return True


def _grant_service_user(path: Path) -> None:
    """Linux system install: the systemd service runs as 'anvil-worker', so give it the new folder."""
    if is_windows() or not is_root() or not linux_service_installed():
        return
    try:
        import pwd

        entry = pwd.getpwnam(SERVICE_USER)
    except (KeyError, ImportError):
        return
    for target in [path, *path.rglob("*")]:
        try:
            os.chown(target, entry.pw_uid, entry.pw_gid)
        except OSError:
            pass


def describe_cache(cfg: dict) -> list[str]:
    cache = rpc_cache_dir(cfg)
    free = free_space(cache)
    size = dir_size(cache) if cache.is_dir() else 0
    lines = [f"RPC cache: {cache} ({format_bytes(size)})" + (f" · {format_bytes(free)} free on that drive" if free is not None else "")]
    if not cache_enabled(cfg):
        lines.append("  (The RPC cache is turned off in config.json: rpc_cache = false.)")
    llama = llama_root(cfg)
    llama_size = dir_size(llama) if llama.is_dir() else 0
    lines.append(f"llama.cpp downloads: {llama} ({format_bytes(llama_size)})")
    home_llama = home_dir() / "llama"
    if not _same_path(llama, home_llama) and home_llama.is_dir():
        lines.append(f"  older llama.cpp folder still in the home folder: {home_llama} ({format_bytes(dir_size(home_llama))})")
    lines.append(f"Config and agent script: {home_dir()}")
    return lines


def _ask_yes(prompt: str, default_yes: bool = False) -> bool:
    suffix = " [Y/n] " if default_yes else " [y/N] "
    try:
        answer = input(prompt + suffix).strip().lower()
    except EOFError:
        return False
    if not answer:
        return default_yes
    return answer.startswith("y")


def prompt_cache_dir(cfg: dict, say=print) -> str:
    """Ask where to keep the RPC cache. Returns '' to keep the current location."""
    current = rpc_cache_dir(cfg)
    say("")
    say("Where should the RPC tensor cache be kept? (It can grow to many GB.)")
    drives = windows_fixed_drives()
    if drives:
        say("  Drives: " + ", ".join(f"{name} {format_bytes(free)} free" for name, free in drives))
        suggestion = suggested_cache_dir(drives)
        if suggestion and not _same_path(Path(suggestion), current):
            say(f"  Suggested: {suggestion}  (or type just the drive letter, e.g. {suggestion[:1]})")
    say("  Downloaded llama.cpp builds go on the same drive. Press Enter to keep the current location.")
    try:
        answer = input(f"RPC cache folder [{current}]: ").strip()
    except EOFError:
        return ""
    return normalize_cache_input(answer)


def _merge_move(src: Path, dst: Path, say=print) -> bool:
    """Move the contents of src into dst (works across drives). Returns True if src is gone."""
    if not src.is_dir():
        return True
    dst.mkdir(parents=True, exist_ok=True)
    problems = 0
    for item in list(src.iterdir()):
        target = dst / item.name
        try:
            if item.is_dir() and not item.is_symlink():
                if target.exists() and target.is_dir():
                    _merge_move(item, target, say)
                    continue
            if target.exists():
                say(f"  Skipped {item.name}: already exists in {dst}")
                problems += 1
                continue
            shutil.move(str(item), str(target))
        except (OSError, shutil.Error) as exc:
            say(f"  Could not move {item}: {exc}")
            problems += 1
    try:
        src.rmdir()
    except OSError:
        pass
    return problems == 0 and not src.exists()


def _rewrite_recorded_paths(cfg: dict, old_root: Path, new_root: Path) -> None:
    for key in ("rpc_server", "llama_server"):
        value = cfg.get(key)
        if not value:
            continue
        path = Path(str(value))
        if _path_within(path, old_root) and not _same_path(path, old_root):
            try:
                rel = Path(os.path.abspath(str(path))).relative_to(os.path.abspath(str(old_root)))
            except ValueError:
                continue
            cfg[key] = str(new_root / rel)


def change_cache_dir(new_value: str, *, move: bool | None = None, move_llama: bool | None = None, say=print) -> int:
    """Point the RPC cache (and new llama.cpp downloads) at ``new_value``.

    move: True = move the old cache without asking, False = leave it, None = ask when there is a terminal.
    """
    cfg = load_config()
    old_cache = rpc_cache_dir(cfg)
    text = normalize_cache_input(new_value)
    if not text:
        return 2
    new_cache = Path(text).expanduser()
    if not new_cache.is_absolute():
        new_cache = Path.cwd() / new_cache
    if _same_path(new_cache, old_cache):
        say(f"The RPC cache is already at {old_cache}.")
        return 0
    if _path_within(new_cache, old_cache) or _path_within(old_cache, new_cache):
        say(f"  {new_cache} is inside the current cache ({old_cache}) or the other way round. Choose a separate folder.")
        return 1
    if not validate_storage_dir(new_cache, say):
        return 1

    old_data = data_dir(cfg)
    new_data = data_dir_for_cache(new_cache)
    old_llama = old_data / "llama"
    new_llama = new_data / "llama"
    home_llama = home_dir() / "llama"
    llama_sources = [old_llama]
    if not _same_path(home_llama, old_llama):
        llama_sources.append(home_llama)
    llama_sources = [p for p in llama_sources if p.is_dir() and not _same_path(p, new_llama) and not _path_within(new_llama, p)]

    old_size = dir_size(old_cache) if old_cache.is_dir() else 0
    was_running = _worker_running_now(cfg)

    # Save first so a worker restarted from here uses the new folder.
    cfg["rpc_cache_dir"] = str(new_cache)
    if _same_path(new_data, home_dir()):
        cfg.pop("data_dir", None)
    else:
        cfg["data_dir"] = str(new_data)
    save_config(cfg)
    say(f"RPC cache folder is now {new_cache}.")
    say(f"New llama.cpp downloads will go to {new_llama}.")

    want_move_cache = False
    if old_size > 0:
        if move is None:
            if _stdin_is_tty():
                want_move_cache = _ask_yes(f"Move the existing cache ({format_bytes(old_size)}) from {old_cache} to {new_cache}?")
            else:
                say("  The old cache was left where it is. Add --move to move it.")
        else:
            want_move_cache = bool(move)

    want_move_llama = False
    llama_size = sum(dir_size(p) for p in llama_sources)
    if llama_sources and llama_size > 0:
        names = ", ".join(str(p) for p in llama_sources)
        if move_llama is None:
            if _stdin_is_tty():
                want_move_llama = _ask_yes(f"Also move the downloaded llama.cpp files ({format_bytes(llama_size)}) from {names} to {new_llama}?")
        else:
            want_move_llama = bool(move_llama)

    if was_running and (want_move_cache or want_move_llama):
        say("  Stopping the worker so the cache files are not in use while they move …")
        _stop_running_worker(say)

    if want_move_cache:
        say(f"  Moving {format_bytes(old_size)} from {old_cache} …")
        if _merge_move(old_cache, new_cache, say):
            say(f"  Moved the cache to {new_cache}.")
        else:
            say(f"  Some files were left in {old_cache}. You can delete that folder once you have checked {new_cache}.")
    elif old_size > 0:
        say(f"  The old cache ({format_bytes(old_size)}) is still in {old_cache}. Delete it yourself if you want the space back.")

    if want_move_llama:
        for src in llama_sources:
            say(f"  Moving {src} …")
            ok = _merge_move(src, new_llama, say)
            _rewrite_recorded_paths(cfg, src, new_llama)
            if ok:
                say(f"  Moved llama.cpp files to {new_llama}.")
            else:
                say(f"  Some files were left in {src}.")
        save_config(cfg)
    _grant_service_user(new_cache)
    if not _same_path(new_llama, new_cache):
        _grant_service_user(new_llama)

    if was_running:
        say("  Restarting the worker so rpc-server uses the new cache folder …")
        say("  If a model is loaded across the cluster right now, it will stop; start it again afterwards.")
        _restart_running_worker(say)
    else:
        say("  The worker is not running. It will use the new folder when you start it (anvil-worker run).")
    return 0


def _stop_running_worker(say=print) -> None:
    if not is_windows() and linux_service_active():
        _systemctl("stop", SERVICE_NAME)
        return
    if worker_process_pids():
        stop_worker_processes(say)
        return
    if is_windows() and windows_task_exists():
        _schtasks("/End", "/TN", TASK_NAME)
        time.sleep(0.5)


def _restart_running_worker(say=print) -> None:
    """Stop and start the worker (any start method) so rpc-server re-reads LLAMA_CACHE."""
    if not is_windows() and linux_service_installed():
        if linux_service_active() or linux_service_enabled():
            result = _systemctl("restart", SERVICE_NAME)
            if result.returncode == 0:
                say(f"  Restarted service '{SERVICE_NAME}'.")
                return
    if worker_process_pids():
        stop_worker_processes(say)
        time.sleep(0.4)
    cfg = load_config()
    port = int(cfg.get("agent_port") or DEFAULT_AGENT_PORT)
    if port_open("127.0.0.1", port, timeout=0.5):
        say("  The worker is still running but its process could not be found, so it was not restarted.")
        say("  Restart it yourself so rpc-server uses the new cache folder: stop the running 'anvil-worker run', then run: anvil-worker run")
        return
    start_background_worker(say)


def cmd_cache_dir(args, say=print) -> int:
    cfg = load_config()
    path = normalize_cache_input(getattr(args, "extra", "") or getattr(args, "cache_dir", "") or "")
    move = True if getattr(args, "move", False) else None
    if not path:
        for line in describe_cache(cfg):
            say(line)
        if getattr(args, "ask", False):
            chosen = prompt_cache_dir(cfg, say)
            if chosen:
                return change_cache_dir(chosen, move=move, say=say)
            return 0
        say("To change it: anvil-worker cache-dir PATH [--move]   (menu option 7 asks step by step)")
        return 0
    return change_cache_dir(path, move=move, say=say)


def cache_dir_menu(args, say=print) -> None:
    for line in describe_cache(load_config()):
        say(line)
    chosen = prompt_cache_dir(load_config(), say)
    if chosen:
        change_cache_dir(chosen, say=say)


def setup_cache_dir(args, cfg: dict, say=print) -> None:
    """Setup step: --cache-dir PATH, else ask when there is a terminal, else keep the current folder."""
    flag = normalize_cache_input(getattr(args, "cache_dir", "") or "")
    if flag:
        change_cache_dir(flag, move=True if getattr(args, "move", False) else False, say=say)
        return
    if not _stdin_is_tty():
        return
    chosen = prompt_cache_dir(cfg, say)
    if chosen and not _same_path(Path(chosen).expanduser(), rpc_cache_dir(cfg)):
        change_cache_dir(chosen, say=say)


def cmd_cache_clear(args, say=print) -> int:
    """v1.5.10i: empty the RPC tensor cache locally (same as the Cluster page's Clear cache button)."""
    cfg = load_config()
    cache = rpc_cache_dir(cfg)
    size = dir_size(cache) if cache.is_dir() else 0
    problem = cache_clear_problem(cfg, cache)
    if problem:
        say(problem)
        return 1
    say(f"RPC cache: {cache} ({format_bytes(size)})")
    if not getattr(args, "yes", False):
        say("Any model that uses this worker will stop, and the next load will re-upload the whole model to it.")
        if not _stdin_is_tty():
            say("Add --yes to clear it without asking.")
            return 1
        if not _ask_yes("Clear the RPC cache now?"):
            say("Not cleared.")
            return 0
    if _worker_running_now(cfg):
        request_id = f"local-{int(time.time())}-{secrets.token_hex(3)}"
        try:
            cache_clear_result_path().unlink()
        except OSError:
            pass
        try:
            cache_clear_request_path().write_text(request_id)
        except OSError as exc:
            say(f"Could not ask the running worker to clear the cache: {exc}")
            return 1
        say("Asked the running worker to clear the cache. It stops rpc-server, empties the folder and starts rpc-server again …")
        deadline = time.time() + 180
        while time.time() < deadline:
            try:
                result = json.loads(cache_clear_result_path().read_text())
            except (OSError, ValueError):
                result = {}
            if isinstance(result, dict) and result.get("id") == request_id and result.get("state") in {"done", "failed"}:
                if result.get("state") == "done":
                    say(f"Done. Freed {format_bytes(int(result.get('freed_bytes') or 0))}.")
                    return 0
                say(f"Failed: {result.get('error') or 'unknown error'}")
                return 1
            time.sleep(1.0)
        say("The worker has not reported back yet. Check its log, or the Cluster page on the master.")
        return 1
    port = int(cfg.get("rpc_port") or DEFAULT_RPC_PORT)
    if port_open("127.0.0.1", port, timeout=0.5):
        say(f"Something is listening on the rpc-server port {port}, but the worker process was not found. Stop it first, then try again.")
        return 1
    result = clear_cache_contents(cfg)
    if result.get("ok"):
        say(f"Done. Freed {format_bytes(int(result.get('freed_bytes') or 0))}. The worker is not running; it will start with an empty cache.")
        return 0
    say(f"Failed: {result.get('error') or 'unknown error'}")
    return 1


def menu(args) -> int:

    while True:
        cfg = load_config()
        state = f"joined to {cfg.get('master')}" if joined(cfg) else "not joined"
        print(f"\nAnvil-LLM worker — {cfg.get('name') or socket.gethostname()} ({state})")
        print("  1) Add this worker to a master")
        print("  2) Remove this worker from its master")
        print("  3) Uninstall anvil-worker")
        print("  4) Show status")
        print("  5) Configure a local llama-server")
        print("  6) Autostart at logon (on / off)")
        print("  7) Change cache/data drive")
        print("  8) Clear the RPC cache")
        print("  0) Exit")
        choice = ask("Choose", "4" if joined(cfg) else "1")
        if choice == "1":
            cmd_join(args)
        elif choice == "2":
            cmd_leave(args)
        elif choice == "3":
            if ask("Really uninstall? (y/n)", "n").lower().startswith("y"):
                return cmd_uninstall(args)
        elif choice == "4":
            cmd_status(args)
        elif choice == "5":
            cmd_server(args)
        elif choice == "6":
            autostart_menu(args)
        elif choice == "7":
            cache_dir_menu(args)
        elif choice == "8":
            cmd_cache_clear(args)
        elif choice in {"0", "q", "exit"}:
            return 0


def _proc_cmdline(pid: int) -> str:
    if is_windows():
        return ""
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def listening_pids(port: int) -> list[int]:
    """PIDs with a TCP listen socket on ``port`` (Linux /proc). Empty when it cannot be read."""
    if is_windows() or port <= 0:
        return []
    hexport = f"{int(port):04X}"
    inodes: set[str] = set()
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(name).read_text(encoding="utf-8", errors="replace").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 10 or parts[3] != "0A":
                continue
            if parts[1].rsplit(":", 1)[-1].upper() != hexport:
                continue
            inodes.add(parts[9])
    if not inodes:
        return []
    found: list[int] = []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            fds = list((entry / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target.startswith("socket:[") and target[8:-1] in inodes:
                found.append(int(entry.name))
                break
    return found


def _probe_status_page(port: int) -> str:
    """Short identity if something on ``port`` speaks the worker status JSON."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}/status", timeout=0.8) as response:  # noqa: S310
            payload = json.loads(response.read().decode() or "{}")
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    if not (payload.get("agent_version") or payload.get("worker_id") or payload.get("rpc")):
        return ""
    name = payload.get("name") or "Anvil worker"
    version = payload.get("agent_version") or "?"
    return f"{name}, agent {version}"


def stop_stale_workers(cfg: dict, say=print) -> tuple[str, int] | None:
    """Stop an older Anvil worker that is still running. Warn if a port is held by something else."""
    agent_port = int(cfg.get("agent_port") or DEFAULT_AGENT_PORT)
    rpc_port = int(cfg.get("rpc_port") or DEFAULT_RPC_PORT)
    me = os.getpid()
    pids = [pid for pid in worker_process_pids() if pid != me]
    ident = _probe_status_page(agent_port) if port_open("127.0.0.1", agent_port, 0.4) else ""
    if ident and not pids:
        pids = [pid for pid in listening_pids(agent_port) if pid != me]
    if pids or ident:
        say(f"Stopping the Anvil worker that is already running{(' (pid ' + ', '.join(map(str, pids)) + ')') if pids else ''}.")
        for pid in pids:
            if is_windows():
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
                continue
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        deadline = time.time() + 8
        while time.time() < deadline and any(process_alive(pid) for pid in pids):
            time.sleep(0.2)
        for pid in pids:
            if process_alive(pid) and not is_windows():
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        stop_rpc_listeners(rpc_port)
    agent_busy = port_open("127.0.0.1", agent_port, 0.4)
    rpc_busy = port_open("127.0.0.1", rpc_port, 0.4)
    rpc_owners = [cmd for pid in listening_pids(rpc_port) if (cmd := _proc_cmdline(pid))]
    rpc_is_ours = any("rpc-server" in cmd.lower() or "ggml-rpc" in cmd.lower() for cmd in rpc_owners)
    if rpc_busy and rpc_is_ours:
        stop_rpc_listeners(rpc_port)
        rpc_busy = port_open("127.0.0.1", rpc_port, 0.4)
    bits = []
    if agent_busy:
        bits.append(f"Port {agent_port} is busy with something else.")
    if rpc_busy:
        bits.append(f"Port {rpc_port} is busy with something else.")
    if bits:
        return " ".join(bits) + " Stop that program, then run setup again.", 1
    return None


def existing_agent_conflict(cfg: dict) -> tuple[str, int] | None:
    """A clear message when an old worker already holds 50070 / 50052. None when the ports are free.

    Exit 0 when that process is an Anvil worker (starting again is not a failure).
    Exit 1 when the port is taken by something else.
    """
    agent_port = int(cfg.get("agent_port") or DEFAULT_AGENT_PORT)
    rpc_port = int(cfg.get("rpc_port") or DEFAULT_RPC_PORT)
    me = os.getpid()
    pids = [pid for pid in worker_process_pids() if pid != me]
    ident = _probe_status_page(agent_port) if port_open("127.0.0.1", agent_port, 0.4) else ""
    rpc_busy = port_open("127.0.0.1", rpc_port, 0.4)
    rpc_owners = [cmd for pid in listening_pids(rpc_port) if (cmd := _proc_cmdline(pid))]
    rpc_is_ours = any("rpc-server" in cmd.lower() or "ggml-rpc" in cmd.lower() for cmd in rpc_owners)
    if not pids and not ident and not rpc_busy:
        return None
    bits: list[str] = []
    if pids:
        bits.append(f"An Anvil worker is already running (pid {', '.join(map(str, pids))}).")
    if ident:
        bits.append(f"Port {agent_port} is already its status page ({ident}).")
    elif port_open("127.0.0.1", agent_port, 0.3):
        bits.append(f"Port {agent_port} is already in use.")
    if rpc_busy and (rpc_is_ours or pids or ident):
        bits.append(f"Port {rpc_port} is already used by rpc-server from that worker.")
    elif rpc_busy:
        bits.append(f"Port {rpc_port} is already in use.")
    if not bits:
        return None
    ours = bool(pids or ident or rpc_is_ours)
    bits.append("Stop it before starting another copy (sudo systemctl stop anvil-worker, or end that process). This is not an ambiguous startup failure.")
    return " ".join(bits), (0 if ours else 1)


def stop_rpc_listeners(port: int) -> None:
    """Stop rpc-server processes still listening on ``port`` after the worker is removed."""
    for pid in listening_pids(port):
        cmd = _proc_cmdline(pid).lower()
        if "rpc-server" not in cmd and "ggml-rpc" not in cmd:
            continue
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            continue


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anvil-worker", description="Anvil-LLM cluster worker agent")
    parser.add_argument("command", nargs="?", default="menu", choices=["menu", "setup", "join", "leave", "uninstall", "status", "run", "server", "autostart", "cache-dir", "cache-clear"])
    parser.add_argument("extra", nargs="?", default="",
                        help="for 'autostart': on, off or status; for 'cache-dir': the new folder")
    parser.add_argument("--cache-dir", dest="cache_dir", default="", help="folder for the RPC tensor cache, e.g. D:\\Anvil-Worker\\rpc-cache")
    parser.add_argument("--yes", "-y", action="store_true", help="cache-clear: do not ask for confirmation")
    parser.add_argument("--move", action="store_true", help="cache-dir: move the existing cache to the new folder without asking")
    parser.add_argument("--ask", action="store_true", help="cache-dir: show the current folder, then ask for a new one (used by menu option 7)")
    parser.add_argument("--master", default="")
    parser.add_argument("--token", default="")
    parser.add_argument("--name", default="")
    parser.add_argument("--host", default="", help="address the master should use to reach this worker")
    parser.add_argument("--rpc-port", type=int, default=0)
    parser.add_argument("--agent-port", type=int, default=0)
    parser.add_argument("--backend", default="", choices=["", "cpu", "vulkan", "cuda"])
    parser.add_argument("--insecure", action="store_true", help="legacy: refused for HTTPS joins; use --fingerprint")
    parser.add_argument("--fingerprint", default="", help="SHA-256 fingerprint of the master's TLS certificate")
    parser.add_argument("--ca-file", default="")
    parser.add_argument("--skip-llama", action="store_true", help="do not download llama.cpp")
    parser.add_argument("--autostart", action="store_true", help="setup: start the worker automatically at logon (scheduled task on Windows, systemd on Linux)")
    parser.add_argument("--no-autostart", dest="no_autostart", action="store_true", help="setup: do not start the worker automatically at logon (the default)")
    parser.add_argument("--no-service", action="store_true", help="same as --no-autostart (kept for older scripts)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--model", default="", help="GGUF model file for the local llama-server")
    parser.add_argument("--model-name", default="", dest="model_name", help="display name advertised to the master (default: file name)")
    parser.add_argument("--ngl", type=int, default=-1, help="GPU layers for the local llama-server (default 99)")
    parser.add_argument("--ctx", type=int, default=0, help="context size for the local llama-server (default 8192)")
    parser.add_argument("--port", type=int, default=0, help="local llama-server port (default 8081)")
    parser.add_argument("--flash-attn", dest="flash_attn", action="store_true", help="pass --flash-attn auto to llama-server")
    parser.add_argument("--enable", action="store_true", help="enable the local llama-server")
    parser.add_argument("--disable", action="store_true", help="stop and disable the local llama-server")
    parser.add_argument("--remove", dest="remove_server", action="store_true", help="remove the local llama-server config")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        cfg = load_config()
        if not cfg:
            print("Not set up yet. Run 'anvil-worker setup --master … --token …'.", file=sys.stderr)
            return 2
        blocked = stop_stale_workers(cfg)
        if blocked:
            message, code = blocked
            print(message, file=sys.stderr)
            return code
        Agent(cfg).run()
        return 0
    if args.command == "server":
        return cmd_server(args)
    if args.command != "status" and str(config_path()).startswith("/etc/") and not is_root():
        print("Please run this with sudo (anvil-worker is installed system-wide).", file=sys.stderr)
        return 1
    if args.command in {"setup", "join"}:
        return cmd_join(args)
    if args.command == "leave":
        return cmd_leave(args)
    if args.command == "uninstall":
        return cmd_uninstall(args)
    if args.command == "autostart":
        args.autostart_action = args.extra or "status"
        return cmd_autostart(args)
    if args.command == "cache-dir":
        return cmd_cache_dir(args)
    if args.command == "cache-clear":
        return cmd_cache_clear(args)
    if args.command == "status":
        return cmd_status(args)
    return menu(args)


if __name__ == "__main__":
    sys.exit(main())
