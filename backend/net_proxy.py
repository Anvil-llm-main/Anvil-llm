"""Optional download proxy (v1.6.1, LDP-107).

Settings -> Image Generation -> LoRAs -> "Download proxy" (HTTP or SOCKS5). Used ONLY for
marketplace downloads and LoRA / Civitai downloads, never for anything else. The URL (which may
hold a username and password) is stored server-side and is never sent back to the browser or
written to logs: the API only reports whether a proxy is set and its scheme.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

SETTING = "download_proxy_url"
_SCHEMES = {"http", "https", "socks5", "socks5h"}


def _get() -> str:
    from backend.config import get_setting

    return str(get_setting(SETTING, "") or "").strip()


def validate(url: str) -> str:
    text = str(url or "").strip()
    if not text:
        return ""
    parts = urlsplit(text)
    if parts.scheme.lower() not in _SCHEMES or not parts.hostname:
        raise ValueError("The proxy must look like http://host:port or socks5://host:port (a user:password@ part is allowed).")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError("The proxy URL must not have a path.")
    if parts.port is None:
        raise ValueError("The proxy URL needs a port, for example :8080 or :1080.")
    return text


def set_proxy(url: str | None) -> None:
    from backend.config import set_setting

    set_setting(SETTING, validate(url or ""))


def proxy_url() -> str | None:
    return _get() or None


def public_state() -> dict:
    url = _get()
    if not url:
        return {"set": False, "scheme": None}
    return {"set": True, "scheme": urlsplit(url).scheme.lower(), "has_credentials": bool(urlsplit(url).username)}


def redact(text: str) -> str:
    """Remove proxy credentials from an error message before it is shown or logged."""
    url = _get()
    out = str(text or "")
    if url:
        out = out.replace(url, "<proxy>")
        parts = urlsplit(url)
        for secret in (parts.username, parts.password):
            if secret:
                out = out.replace(secret, "***")
    return re.sub(r"(socks5h?|https?)://[^@\s/]+@", r"\1://***@", out)


def client_kwargs() -> dict:
    """Extra keyword arguments for httpx.AsyncClient / httpx.Client (empty when no proxy)."""
    url = _get()
    if not url:
        return {}
    if url.lower().startswith("socks"):
        try:
            import socksio  # noqa: F401
        except ImportError:
            raise RuntimeError("A SOCKS5 proxy needs the 'socksio' Python package (pip install socksio), "
                               "which the next update installs. Use an HTTP proxy until then.") from None
    return {"proxy": url}
