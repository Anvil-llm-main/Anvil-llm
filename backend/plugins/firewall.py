"""Plugin ports and the host firewall (v1.6.1, LDP-113c).

Plugins with the ``listen`` permission open their own port (for example the Ollama API plugin on
11434). On a fresh Ubuntu install ufw often allows only SSH/80/443, so other machines on the LAN
are silently blocked. A plugin can't use sudo, so the core does it:

* ``plugin_ports(rec)`` works out which TCP/UDP ports a plugin uses: its live listeners, the ports
  declared in ``plugin.json`` (``"ports": [{"setting": "port", "default": 11434, "protocol": "tcp"}]``
  or ``{"port": 10300}``), and, for older plugins, a setting called ``port`` when it has ``listen``.
* ``local_subnet()`` finds the LAN this host is on (the default route's interface), generically.
* ``check(rec)`` reports per port: ``no_firewall`` / ``local_only`` / ``allowed`` / ``opened`` /
  ``blocked`` / ``unknown``, plus the exact command to run by hand.
* ``open_ports(rec)`` adds ``ufw allow from <subnet> to any port <p> proto <tcp|udp>`` (never from
  Anywhere) when Anvil runs as root or has passwordless sudo for ufw. ``deploy/anvil-plugin-port.sh``
  is the same step for the installer or a manual ``sudo`` run.

Nothing here is machine specific: no subnet, address or path is assumed.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any

UFW_CONF = Path("/etc/ufw/ufw.conf")
COMMENT = "Anvil-LLM plugin"
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


# ------------------------------------------------------------------ which ports
def _declared(manifest: dict, settings: dict) -> list[dict]:
    out: list[dict] = []
    for item in manifest.get("ports") or []:
        if not isinstance(item, dict):
            continue
        proto = "udp" if str(item.get("protocol") or "tcp").lower() == "udp" else "tcp"
        port = None
        if item.get("setting"):
            port = settings.get(str(item["setting"]))
        if port in (None, "") and item.get("port") is not None:
            port = item.get("port")
        if port in (None, "") and item.get("default") is not None:
            port = item.get("default")
        host = settings.get(str(item.get("host_setting") or "bind_host"))
        try:
            port = int(port)
        except (TypeError, ValueError):
            continue
        if 1 <= port <= 65535:
            out.append({"port": port, "protocol": proto, "host": str(host or ""), "label": str(item.get("label") or "")[:60]})
    perms = manifest.get("permissions") or []
    if not out and "listen" in perms:
        for key in ("port", "listen_port"):
            try:
                port = int(settings.get(key))
            except (TypeError, ValueError):
                continue
            if 1 <= port <= 65535:
                out.append({"port": port, "protocol": "tcp", "host": str(settings.get("bind_host") or settings.get("host") or ""), "label": ""})
                break
    return out


def plugin_ports(rec: Any) -> list[dict]:
    """Ports this plugin listens on (live listeners first, then declared ones)."""
    from backend.plugins.manager import get_manager

    manifest = rec.manifest or {}
    if "listen" not in (manifest.get("permissions") or []) and not manifest.get("ports"):
        return []
    try:
        settings = get_manager().settings_for(rec.id, include_secrets=False)
    except Exception:  # noqa: BLE001
        settings = {}
    seen: dict[tuple[int, str], dict] = {}
    ctx = getattr(rec, "ctx", None)
    if ctx is not None:
        try:
            for item in ctx.listeners():
                port = int(item.get("port") or 0)
                if port:
                    proto = "udp" if item.get("kind") == "udp" else "tcp"
                    seen[(port, proto)] = {"port": port, "protocol": proto, "host": str(item.get("host") or ""), "label": "", "live": True}
        except Exception:  # noqa: BLE001
            pass
    for item in _declared(manifest, settings if isinstance(settings, dict) else {}):
        seen.setdefault((item["port"], item["protocol"]), {**item, "live": False})
    return list(seen.values())


# ------------------------------------------------------------------ subnet
def _default_iface() -> str | None:
    try:
        text = Path("/proc/net/route").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) > 2 and parts[1] == "00000000":
            return parts[0]
    return None


def _primary_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # TEST-NET; no packet is sent for UDP connect
            return s.getsockname()[0]
    except OSError:
        return None


def local_subnet() -> str | None:
    """The IPv4 network of the default-route interface, e.g. '10.0.0.0/24'. Never 0.0.0.0/0."""
    try:
        import psutil
    except ImportError:  # pragma: no cover
        return None
    iface = _default_iface()
    primary = _primary_ip()
    candidates = []
    for name, addrs in psutil.net_if_addrs().items():
        for a in addrs:
            if a.family != socket.AF_INET or not a.netmask:
                continue
            try:
                net = ipaddress.ip_network(f"{a.address}/{a.netmask}", strict=False)
            except ValueError:
                continue
            if net.is_loopback or net.prefixlen < 8:
                continue
            score = (name == iface) * 2 + (a.address == primary) * 4 + net.is_private
            candidates.append((score, str(net)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


# ------------------------------------------------------------------ ufw
def ufw_active() -> bool | None:
    """True/False from /etc/ufw/ufw.conf (world-readable); None when ufw isn't installed."""
    if not shutil.which("ufw") and not UFW_CONF.exists():
        return None
    try:
        text = UFW_CONF.read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"^\s*ENABLED\s*=\s*(\w+)", text, re.M)
    return bool(m and m.group(1).lower() == "yes")


def _root_prefix() -> list[str] | None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return []
    sudo = shutil.which("sudo")
    return [sudo, "-n"] if sudo else None


def _ufw_bin() -> str:
    return shutil.which("ufw") or "/usr/sbin/ufw"


def _run(argv: list[str], timeout: float = 15.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, str(exc)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _ufw_status() -> str | None:
    prefix = _root_prefix()
    if prefix is None:
        return None
    code, out = _run([*prefix, _ufw_bin(), "status"])
    return out if code == 0 else None


def _rule_allows(status: str, port: int, proto: str) -> bool:
    for line in status.splitlines():
        if "ALLOW" not in line or "(v6)" in line:
            continue
        target = line.split("ALLOW", 1)[0].strip()
        for token in re.split(r"[\s,]+", target):
            m = re.fullmatch(r"(\d+)(?::(\d+))?(?:/(tcp|udp))?", token)
            if not m:
                continue
            lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
            if lo <= port <= hi and (m.group(3) in (None, proto)):
                return True
    return False


def manual_command(port: int, proto: str = "tcp", subnet: str | None = None) -> str:
    subnet = subnet or local_subnet() or "YOUR_LAN_SUBNET"
    return f'sudo ufw allow from {subnet} to any port {int(port)} proto {proto} comment "{COMMENT}"'


def _is_local_only(host: str) -> bool:
    return (host or "").strip().lower() in _LOCAL_HOSTS


def check(rec: Any) -> dict:
    ports = plugin_ports(rec)
    if not ports:
        return {"ports": [], "firewall": None}
    active = ufw_active()
    subnet = local_subnet()
    status = _ufw_status() if active else None
    out = []
    for p in ports:
        item = dict(p, command=manual_command(p["port"], p["protocol"], subnet))
        if _is_local_only(p.get("host", "")):
            item["state"] = "local_only"
        elif not active:
            item["state"] = "no_firewall"
        elif status is None:
            item["state"] = "unknown"
        else:
            item["state"] = "allowed" if _rule_allows(status, p["port"], p["protocol"]) else "blocked"
        out.append(item)
    return {"ports": out, "firewall": "ufw" if active else None, "subnet": subnet}


def open_ports(rec: Any) -> dict:
    """Open each non-local plugin port to the local subnet only. Never from Anywhere."""
    report = check(rec)
    subnet = report.get("subnet")
    prefix = _root_prefix()
    for item in report["ports"]:
        if item["state"] not in {"blocked", "unknown"}:
            continue
        if not subnet or prefix is None:
            item["error"] = "Anvil can't change the firewall by itself here."
            continue
        net = ipaddress.ip_network(subnet, strict=False)
        if net.prefixlen < 8:
            item["error"] = "refusing a subnet that wide"
            continue
        code, out = _run([*prefix, _ufw_bin(), "allow", "from", str(net), "to", "any", "port", str(int(item["port"])),
                          "proto", item["protocol"], "comment", COMMENT])
        if code == 0:
            item["state"] = "opened"
        else:
            item["error"] = "needs root (no passwordless sudo for ufw)" if "password" in out.lower() else out.strip()[-200:]
    return report
