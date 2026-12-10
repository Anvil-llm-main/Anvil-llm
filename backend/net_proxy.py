"""Optional download proxy (v1.6.1, LDP-107).

Settings -> Image Generation -> LoRAs -> "Download proxy" (HTTP or SOCKS5). Used ONLY for
marketplace downloads and LoRA / Civitai downloads, never for anything else. The URL (which may
hold a username and password) is stored server-side and is never sent back to the browser or
written to logs: the API only reports whether a proxy is set and its scheme.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from urllib.parse import urlsplit

SETTING = "download_proxy_url"
FOUND_SETTING = "download_proxy_found"  # v1.6.2: last "Find working proxies" result (no credentials)
FAILED_SETTING = "download_proxy_failed"  # v1.6.2: {"at": ts, "error": "..."} when the proxy failed a download
_SCHEMES = {"http", "https", "socks5", "socks5h"}
PROXY_LIST_URL = ("https://api.proxyscrape.com/v4/free-proxy-list/get?request=display_proxies&country={cc}"
                  "&protocol=http,socks5&proxy_format=protocolipport&format=text")
PROXY_TEST_URL = "https://civitai.com/api/v1/models?limit=1"
PROXY_TEST_TIMEOUT = 8.0
PROXY_TEST_CONCURRENCY = 64
PROXY_MAX_CANDIDATES = 300
PROXY_KEEP = 25
FALLBACK_TRIES = 3  # v1.6.2b: total tries (the saved proxy plus up to two others) for a Civitai search / download
# v1.6.2b: Civitai moved mature content to civitai.red in April 2026 (same account, same /api/v1).
CIVITAI_HOST_RE = re.compile(r"^(?:[a-z0-9-]+\.)?civitai\.(?:com|red|green)$", re.I)


def is_civitai_host(host: str | None) -> bool:
    return bool(host and CIVITAI_HOST_RE.match(str(host).strip().lower()))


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
    clear_failed()


def proxy_url() -> str | None:
    return _get() or None


def public_state() -> dict:
    url = _get()
    found = found_proxies()
    base = {"found": found, "failed": failed_state()}
    if not url:
        return {"set": False, "scheme": None, "listed": None, **base}
    # The URL itself is only echoed back when it is one of the found free proxies (no credentials).
    listed = url if any(item.get("url") == url for item in found) and not urlsplit(url).username else None
    return {"set": True, "scheme": urlsplit(url).scheme.lower(), "has_credentials": bool(urlsplit(url).username),
            "listed": listed, **base}


# ------------------------------------------------------------------ v1.6.2: found list + failure flag
def _json_setting(key: str, default):
    from backend.config import get_setting

    try:
        value = json.loads(get_setting(key, "") or "null")
    except ValueError:
        return default
    return value if isinstance(value, type(default)) else default


def found_proxies() -> list[dict]:
    rows = _json_setting(FOUND_SETTING, [])
    return [{"url": str(r.get("url")), "ms": r.get("ms"), "country": r.get("country")}
            for r in rows if isinstance(r, dict) and r.get("url")][:PROXY_KEEP]


def failed_state() -> dict | None:
    value = _json_setting(FAILED_SETTING, {})
    return value or None


def mark_failed(error: str) -> None:
    from backend.config import set_setting

    if _get():
        set_setting(FAILED_SETTING, json.dumps({"at": time.time(), "error": redact(error)[:200]}))


def clear_failed() -> None:
    from backend.config import get_setting, set_setting

    if get_setting(FAILED_SETTING, ""):
        set_setting(FAILED_SETTING, "")


def looks_like_proxy_failure(exc: BaseException) -> bool:
    """True when a download error was most likely caused by the configured proxy."""
    if not _get():
        return False
    try:
        import httpx
    except ImportError:  # pragma: no cover
        return False
    return isinstance(exc, (httpx.ProxyError, httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout,
                            httpx.RemoteProtocolError)) or "socks" in str(exc).lower()


def parse_proxy_list(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line or "://" not in line:
            continue
        try:
            url = validate(line)
        except ValueError:
            continue
        scheme = urlsplit(url).scheme.lower()
        if scheme == "socks5":
            url = "socks5h" + url[len("socks5"):]  # resolve hostnames through the proxy
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


async def _test_proxy(url: str, sem: asyncio.Semaphore, timeout: float) -> dict | None:
    import httpx

    async with sem:
        started = time.perf_counter()
        try:
            # TLS verification stays ON: a proxy that tampers with the connection simply fails.
            async with httpx.AsyncClient(proxy=url, timeout=timeout, follow_redirects=False, verify=True) as client:
                resp = await asyncio.wait_for(client.get(PROXY_TEST_URL, headers={"User-Agent": "Anvil-LLM"}), timeout)
            if resp.status_code != 200 or not resp.content.lstrip().startswith(b"{"):
                return None
        except Exception:  # noqa: BLE001
            return None
        return {"url": url, "ms": int((time.perf_counter() - started) * 1000)}


async def find_working(country: str = "US") -> dict:
    """Fetch the free proxy list for ``country`` and keep the ones that reach Civitai, fastest first."""
    import httpx

    from backend.config import set_setting

    cc = re.sub(r"[^A-Za-z]", "", str(country or "US"))[:2].upper() or "US"
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        resp = await client.get(PROXY_LIST_URL.format(cc=cc), headers={"User-Agent": "Anvil-LLM"})
        resp.raise_for_status()
    candidates = parse_proxy_list(resp.text)[:PROXY_MAX_CANDIDATES]
    try:
        import socksio  # noqa: F401
    except ImportError:
        candidates = [c for c in candidates if not c.startswith("socks")]
    sem = asyncio.Semaphore(PROXY_TEST_CONCURRENCY)
    results = await asyncio.gather(*(_test_proxy(url, sem, PROXY_TEST_TIMEOUT) for url in candidates))
    working = sorted((r for r in results if r), key=lambda r: r["ms"])[:PROXY_KEEP]
    for row in working:
        row["country"] = cc
    set_setting(FOUND_SETTING, json.dumps(working))
    return {"country": cc, "tested": len(candidates), "working": len(working), "proxies": working}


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


def client_kwargs(url: str | None = None) -> dict:
    """Extra keyword arguments for httpx.AsyncClient / httpx.Client (empty when no proxy).

    ``url`` overrides the saved proxy for one call (used while trying the next proxy in a fallback).
    """
    url = url or _get()
    if not url:
        return {}
    if url.lower().startswith("socks"):
        try:
            import socksio  # noqa: F401
        except ImportError:
            raise RuntimeError("A SOCKS5 proxy needs the 'socksio' Python package (pip install socksio), "
                               "which the next update installs. Use an HTTP proxy until then.") from None
    return {"proxy": url}


# ------------------------------------------------------------------ v1.6.2b: automatic fallback
def host_port(url: str | None) -> str:
    """``host:port`` of a proxy URL for messages. Never includes the scheme, user name or password."""
    parts = urlsplit(str(url or ""))
    if not parts.hostname:
        return ""
    return f"{parts.hostname}:{parts.port}" if parts.port else parts.hostname


def _socks_ok() -> bool:
    try:
        import socksio  # noqa: F401
    except ImportError:
        return False
    return True


def next_candidate(tried: set[str]) -> str | None:
    """Next proxy from the last "Find working proxies" result that has not been tried yet."""
    socks = _socks_ok()
    tried_hosts = {host_port(t) for t in tried}
    for row in found_proxies():
        url = row["url"]
        if url in tried or host_port(url) in tried_hosts or (url.startswith("socks") and not socks):
            continue
        return url
    return None


async def run_with_fallback(call, tries: int = FALLBACK_TRIES) -> tuple[object, str]:
    """Await ``call(proxy_url_or_None)``. If it fails because the saved proxy dropped out, retry with
    the next found proxy (up to ``tries`` runs in all). The proxy that worked is saved as the active
    one. Returns ``(result, note)``; ``note`` is "" unless the proxy was switched.
    """
    saved = _get()
    tried: set[str] = {saved} if saved else set()
    current: str | None = None  # None = use the saved proxy
    for attempt in range(1, max(1, tries) + 1):
        try:
            result = await call(current)
        except Exception as exc:  # noqa: BLE001
            if not saved or not looks_like_proxy_failure(exc):
                raise
            mark_failed(f"{exc.__class__.__name__}: {exc}")
            nxt = next_candidate(tried) if attempt < tries else None
            if not nxt:
                raise
            tried.add(nxt)
            current = nxt
            continue
        if current:
            try:
                set_proxy(current)
            except ValueError:
                return result, ""
            return result, (f"The proxy dropped out, so Anvil switched to {host_port(current)} "
                            f"(try {attempt} of {tries}).")
        return result, ""
    raise RuntimeError("proxy fallback exhausted")  # pragma: no cover
