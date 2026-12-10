"""Plugin catalogue: the plugin repo's index.json (v1.6.0). See the plugin spec, section 15.

Only entries that are signed by a key Anvil trusts are listed. Downloads are checked against the
sha256 and size in index.json, and the zip's own plugin.sig is verified again before installing.
The plugin repo may be private: the GitHub token saved for Anvil updates (Settings -> Updates) is
used for it when present.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from backend.plugins import manifest as mf
from backend.plugins import signature

DEFAULT_REPO = "Benny254565/anvil_llm_plugins"
DEFAULT_BRANCH = "main"
CACHE_TTL = 600.0
_CACHE: dict[str, Any] = {"at": 0.0, "data": None, "error": None}
_REPO_RE = re.compile(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$")


def repo() -> str:
    from backend.config import get_setting

    value = (get_setting("plugin_catalog_repo", DEFAULT_REPO) or DEFAULT_REPO).strip()
    return value if _REPO_RE.match(value) else DEFAULT_REPO


def set_repo(value: str) -> str:
    from backend.config import set_setting

    value = (value or "").strip() or DEFAULT_REPO
    if not _REPO_RE.match(value):
        raise ValueError("The catalogue must be a GitHub repo in owner/name form.")
    set_setting("plugin_catalog_repo", value)
    _CACHE.update(at=0.0, data=None, error=None)
    return value


def _token() -> str:
    try:
        from backend.updater.anvil import github_token

        return github_token()
    except Exception:  # noqa: BLE001
        return ""


def _api_base() -> str:
    try:
        from backend.updater.core import github_base

        return github_base()
    except Exception:  # noqa: BLE001
        return "https://api.github.com"


def _headers(raw: bool = True) -> dict[str, str]:
    headers = {"User-Agent": "Anvil-LLM plugin browser"}
    if raw:
        headers["Accept"] = "application/vnd.github.raw"
    token = _token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _trusted_prefixes() -> set[str]:
    return {k[:16] for k in signature.trusted_public_keys()}


async def _fetch_file(client: httpx.AsyncClient, name: str) -> httpx.Response:
    url = f"{_api_base()}/repos/{repo()}/contents/{name}"
    return await client.get(url, params={"ref": DEFAULT_BRANCH}, headers=_headers())


async def fetch_index(force: bool = False) -> dict:
    now = time.monotonic()
    if not force and _CACHE["data"] is not None and now - _CACHE["at"] < CACHE_TTL:
        return _CACHE["data"]
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await _fetch_file(client, "index.json")
            if resp.status_code in {401, 403, 404} and not _token():
                raise RuntimeError("The plugin catalogue is private. Add a GitHub token in Settings > Updates so Anvil can read it.")
            if resp.status_code >= 400:
                raise RuntimeError(f"GitHub returned {resp.status_code} for the plugin catalogue.")
            data = resp.json()
    except RuntimeError as exc:
        _CACHE.update(error=str(exc))
        raise
    except (httpx.HTTPError, ValueError) as exc:
        _CACHE.update(error=f"Could not load the plugin catalogue: {exc}")
        raise RuntimeError(_CACHE["error"]) from None
    if not isinstance(data, dict) or not isinstance(data.get("plugins"), list):
        raise RuntimeError("The plugin catalogue's index.json is not in the expected format.")
    _CACHE.update(at=now, data=data, error=None)
    return data


def _clean_entry(item: Any) -> dict | None:
    if not isinstance(item, dict):
        return None
    pid = str(item.get("id") or "")
    tier = str(item.get("tier") or "")
    file = str(item.get("file") or "")
    if not mf.ID_RE.match(pid) or tier not in mf.TIERS or file != f"{pid}_{tier}.zip":
        return None
    if not item.get("signed") or str(item.get("signer") or "")[:16] not in _trusted_prefixes():
        return None  # the catalogue lists signed plugins only
    sha = str(item.get("sha256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        return None
    return {
        "id": pid, "name": str(item.get("name") or pid)[:80], "version": str(item.get("version") or ""),
        "description": str(item.get("description") or "")[:300], "author": str(item.get("author") or "")[:80],
        "tier": tier, "anvil_min": str(item.get("anvil_min") or ""), "anvil_max": item.get("anvil_max"),
        "permissions": [{"id": p, "label": mf.PERMISSIONS.get(p, p)} for p in (item.get("permissions") or []) if isinstance(p, str)],
        "requires": [r for r in (item.get("requires") or []) if isinstance(r, str)],
        "has_ui": bool(item.get("has_ui")), "file": file, "sha256": sha,
        "size_bytes": int(item.get("size_bytes") or 0), "signer": str(item.get("signer") or "")[:16],
    }


async def catalogue(force: bool = False) -> dict:
    from backend import __version__
    from backend.plugins.manager import get_manager

    data = await fetch_index(force)
    installed = {r.id: r for r in get_manager().records.values()}
    entries = []
    for raw in data.get("plugins") or []:
        entry = _clean_entry(raw)
        if entry is None:
            continue
        rec = installed.get(entry["id"])
        entry["installed_version"] = (rec.manifest or {}).get("version") if rec else None
        entry["installed_source"] = rec.source if rec else None
        entry["update_available"] = bool(rec and rec.manifest and mf.parse_version(entry["version"]) > mf.parse_version(rec.manifest["version"]))
        entry["compatible"] = mf.parse_version(entry["anvil_min"]) <= mf.parse_version(__version__)
        entries.append(entry)
    return {"repo": repo(), "generated": data.get("generated"), "plugins": entries}


async def download(plugin_id: str) -> tuple[Path, str]:
    data = await fetch_index(force=True)
    entry = None
    for raw in data.get("plugins") or []:
        clean = _clean_entry(raw)
        if clean and clean["id"] == plugin_id:
            entry = clean
            break
    if entry is None:
        raise RuntimeError("That plugin is not in the catalogue (or is not signed).")
    fd, name = tempfile.mkstemp(prefix="anvil-plugin-", suffix=".zip")
    os.close(fd)
    path = Path(name)
    digest = hashlib.sha256()
    size = 0
    try:
        async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
            url = f"{_api_base()}/repos/{repo()}/contents/{entry['file']}"
            async with client.stream("GET", url, params={"ref": DEFAULT_BRANCH}, headers=_headers()) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"GitHub returned {resp.status_code} for {entry['file']}.")
                with open(path, "wb") as out:
                    async for chunk in resp.aiter_bytes(1024 * 64):
                        size += len(chunk)
                        if size > 200 * 1024 * 1024:
                            raise RuntimeError("The plugin download is too large.")
                        digest.update(chunk)
                        out.write(chunk)
        if digest.hexdigest() != entry["sha256"] or (entry["size_bytes"] and size != entry["size_bytes"]):
            raise RuntimeError("The download does not match the catalogue (sha256/size). Nothing was installed.")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path, entry["file"]


def cache_state() -> dict:
    return {"error": _CACHE.get("error"), "repo": repo(), "has_token": bool(_token())}
