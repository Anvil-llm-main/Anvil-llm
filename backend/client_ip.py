"""Client address behind a reverse proxy.

X-Forwarded-For is only trusted when the TCP peer is loopback or a configured
trusted proxy. The client's own value is the left-most entry when nginx uses
``$proxy_add_x_forwarded_for``, so this walks from the trusted end.
"""

from __future__ import annotations

import ipaddress
from typing import Any, Mapping


def _parse_ip(value: str):
    try:
        return ipaddress.ip_address(str(value or "").strip())
    except ValueError:
        return None


def is_loopback(ip: str) -> bool:
    addr = _parse_ip(ip)
    if addr is not None:
        return addr.is_loopback
    return ip in {"localhost", "local", "testclient"}


def trusted_proxy_networks() -> list:
    from backend.config import get_setting

    raw = (get_setting("trusted_proxies", "") or "").strip()
    nets = []
    for part in raw.replace(";", ",").split(","):
        text = part.strip()
        if not text:
            continue
        try:
            nets.append(ipaddress.ip_network(text, strict=False))
        except ValueError:
            continue
    return nets


def proxy_is_trusted(ip: str) -> bool:
    if is_loopback(ip):
        return True
    addr = _parse_ip(ip)
    if addr is None:
        return False
    return any(addr in net for net in trusted_proxy_networks())


def _header(headers: Any, name: str) -> str:
    if headers is None:
        return ""
    if isinstance(headers, Mapping):
        return str(headers.get(name) or headers.get(name.lower()) or "")
    getter = getattr(headers, "get", None)
    if callable(getter):
        return str(getter(name) or getter(name.lower()) or "")
    return ""


def client_ip(peer: str, headers: Any = None) -> str:
    """Real client IP. Untrusted peers cannot choose it with a spoofed header."""
    peer = (peer or "").strip() or "local"
    if not proxy_is_trusted(peer):
        return peer
    forwarded = [part.strip() for part in _header(headers, "x-forwarded-for").split(",") if part.strip()]
    if forwarded:
        for candidate in reversed(forwarded):
            if _parse_ip(candidate) is None:
                continue
            if proxy_is_trusted(candidate):
                continue
            return candidate
        if _parse_ip(forwarded[-1]) is not None:
            return forwarded[-1]
        return peer
    real_ip = _header(headers, "x-real-ip").strip()
    if _parse_ip(real_ip) is not None:
        return real_ip
    return peer


def client_ip_from_request(request: Any) -> str:
    peer = ""
    client = getattr(request, "client", None)
    if client is not None:
        peer = getattr(client, "host", "") or ""
    return client_ip(peer or "local", getattr(request, "headers", None))
