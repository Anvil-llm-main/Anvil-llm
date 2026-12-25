"""Plugin catalogue: the plugin repo's index.json (v1.6.0). See the plugin spec, section 15.

Only entries that are signed by a key Anvil trusts are listed. Downloads are checked against the
sha256 and size in index.json, and the zip's own plugin.sig is verified again before installing.
The plugin repo may be private: the GitHub token saved for Anvil updates (Settings -> Updates) is
used for it when present.

v1.8.1f: a beta Anvil (beta update channel, beta git checkout, or a letter-suffixed beta build)
also reads ``index.json`` from the plugins repo's ``beta`` branch and merges those entries into
the catalogue. Stable Anvil never fetches or lists beta plugins. If the beta index is missing
or unreachable, main plugins still load.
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
from urllib.parse import urlparse

import httpx

from backend.plugins import manifest as mf
from backend.plugins import signature

DEFAULT_REPO = "Benny254565/anvil_llm_plugins"
DEFAULT_BRANCH = "main"
BETA_BRANCH = "beta"
CACHE_TTL = 600.0
_CACHE: dict[str, Any] = {
    "at": 0.0, "data": None, "error": None, "beta_error": None, "include_beta": False,
}
_REPO_RE = re.compile(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$")
_BRANCH_RE = re.compile(r"[A-Za-z0-9_./-]{1,100}")
_GITHUB_HOSTS = {"github.com", "api.github.com", "raw.githubusercontent.com"}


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
    invalidate()
    return value


def invalidate() -> None:
    _CACHE.update(at=0.0, data=None, error=None, beta_error=None, include_beta=False)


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


def _beta_branch() -> str:
    try:
        from backend.updater.channels import beta_branch

        value = beta_branch()
    except Exception:  # noqa: BLE001
        value = BETA_BRANCH
    return value if _BRANCH_RE.fullmatch(value) else BETA_BRANCH


def _git_head_branch() -> str:
    """Current git branch of this install, or '' when this is not a git checkout."""
    try:
        from backend.updater.anvil import _git, _git_checkout

        if not _git_checkout():
            return ""
        proc = _git("rev-parse", "--abbrev-ref", "HEAD")
        if proc.returncode != 0:
            return ""
        name = (proc.stdout or "").strip()
        return name if name and name != "HEAD" and _BRANCH_RE.fullmatch(name) else ""
    except Exception:  # noqa: BLE001
        return ""


def _version_is_beta_build(version: str | None = None) -> bool:
    """Beta Anvil builds use a letter suffix (``1.8.1e``) or an explicit ``-beta`` tag."""
    if version is None:
        try:
            from backend import __version__ as version
        except Exception:  # noqa: BLE001
            return False
    raw = str(version or "").strip().lower()
    if not raw:
        return False
    if re.search(r"(?:^|[.\-])(?:beta|rc|pre)(?:[.\-]|$)", raw):
        return True
    return bool(re.search(r"\d[a-z]$", raw))


def running_beta() -> bool:
    """True when this Anvil should also load plugins from the plugins repo's beta branch.

    Anvil tracks beta in three places, and any one of them counts:
    * Settings → Update channels: ``anvil_update_channel`` is ``beta``
    * The running install is a beta build: git checkout of the beta branch, the updater
      branch override ``LLM_DASH_ANVIL_BRANCH``, or a letter-suffixed version such as ``1.8.1f``
    """
    beta = _beta_branch()
    try:
        from backend.updater.channels import anvil_channel

        if anvil_channel() == "beta":
            return True
    except Exception:  # noqa: BLE001
        pass
    env_branch = (os.environ.get("LLM_DASH_ANVIL_BRANCH") or "").strip()
    if env_branch and env_branch == beta:
        return True
    try:
        from backend.updater.anvil import branch as updater_branch

        if updater_branch() == beta:
            return True
    except Exception:  # noqa: BLE001
        pass
    if _git_head_branch() == beta:
        return True
    return _version_is_beta_build()


def _safe_branch(value: str | None) -> str:
    text = str(value or DEFAULT_BRANCH).strip() or DEFAULT_BRANCH
    return text if _BRANCH_RE.fullmatch(text) else DEFAULT_BRANCH


async def _fetch_file(client: httpx.AsyncClient, name: str, ref: str = DEFAULT_BRANCH) -> httpx.Response:
    url = f"{_api_base()}/repos/{repo()}/contents/{name}"
    return await client.get(url, params={"ref": _safe_branch(ref)}, headers=_headers())


def _index_error(resp: httpx.Response, ref: str) -> RuntimeError:
    if resp.status_code in {401, 403, 404} and not _token():
        return RuntimeError("The plugin catalogue is private. Add a GitHub token in Settings > Updates so Anvil can read it.")
    if resp.status_code == 404:
        return RuntimeError(f"GitHub returned 404 for the plugin catalogue on '{ref}'.")
    return RuntimeError(f"GitHub returned {resp.status_code} for the plugin catalogue.")


async def _read_index(client: httpx.AsyncClient, ref: str) -> dict:
    resp = await _fetch_file(client, "index.json", ref)
    if resp.status_code >= 400:
        raise _index_error(resp, ref)
    data = resp.json()
    if not isinstance(data, dict) or not isinstance(data.get("plugins"), list):
        raise RuntimeError("The plugin catalogue's index.json is not in the expected format.")
    return data


async def fetch_index(force: bool = False) -> dict:
    now = time.monotonic()
    include_beta = running_beta()
    if (
        not force
        and _CACHE["data"] is not None
        and now - _CACHE["at"] < CACHE_TTL
        and bool(_CACHE.get("include_beta")) == include_beta
    ):
        return _CACHE["data"]
    beta_error = None
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            data = await _read_index(client, DEFAULT_BRANCH)
            beta_plugins: list = []
            if include_beta:
                try:
                    beta_data = await _read_index(client, _beta_branch())
                    beta_plugins = list(beta_data.get("plugins") or [])
                except (RuntimeError, httpx.HTTPError, ValueError) as exc:
                    # Main plugins still load when the beta branch is missing or empty.
                    beta_error = str(exc) or "Could not load the beta plugin catalogue."
                    beta_plugins = []
    except RuntimeError as exc:
        _CACHE.update(error=str(exc), beta_error=None)
        raise
    except (httpx.HTTPError, ValueError) as exc:
        _CACHE.update(error=f"Could not load the plugin catalogue: {exc}", beta_error=None)
        raise RuntimeError(_CACHE["error"]) from None
    merged = {
        **data,
        "plugins": _merge_raw_plugins(data.get("plugins") or [], beta_plugins if include_beta else []),
        "beta": include_beta,
        "beta_error": beta_error,
        "beta_branch": _beta_branch() if include_beta else None,
    }
    _CACHE.update(at=now, data=merged, error=None, beta_error=beta_error, include_beta=include_beta)
    return merged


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
    download_url = str(item.get("download_url") or "").strip()
    branch = _safe_branch(item.get("branch") or item.get("_branch") or DEFAULT_BRANCH)
    beta = bool(item.get("beta") or branch == _beta_branch())
    return {
        "id": pid, "name": str(item.get("name") or pid)[:80], "version": str(item.get("version") or ""),
        "description": str(item.get("description") or "")[:300], "author": str(item.get("author") or "")[:80],
        "tier": tier, "anvil_min": str(item.get("anvil_min") or ""), "anvil_max": item.get("anvil_max"),
        "permissions": [{"id": p, "label": mf.PERMISSIONS.get(p, p)} for p in (item.get("permissions") or []) if isinstance(p, str)],
        "requires": [r for r in (item.get("requires") or []) if isinstance(r, str)],
        "has_ui": bool(item.get("has_ui")), "file": file, "sha256": sha,
        "size_bytes": int(item.get("size_bytes") or 0), "signer": str(item.get("signer") or "")[:16],
        "download_url": download_url, "branch": branch, "beta": beta,
        "beta_only": bool(item.get("beta_only")), "main_version": item.get("main_version"),
        "changelog": normalize_changelog(item.get("changelog") or item.get("changes"), version=str(item.get("version") or "")),
    }


def normalize_changelog(raw: Any, *, version: str = "") -> dict[str, Any]:
    """Turn index.json changelog / changes.json into {version, summary, changes}."""
    empty = {"version": version, "summary": "", "changes": [], "available": False}
    if raw in (None, "", [], {}):
        return empty
    if isinstance(raw, str):
        text = raw.strip()
        return {"version": version, "summary": text[:500], "changes": [], "available": bool(text)}
    if isinstance(raw, list):
        bullets = [str(item).strip()[:400] for item in raw if str(item).strip()]
        return {"version": version, "summary": "", "changes": bullets[:40], "available": bool(bullets)}
    if not isinstance(raw, dict):
        return empty
    if version and isinstance(raw.get(version), (dict, list, str)):
        return normalize_changelog(raw.get(version), version=version)
    latest = raw.get("latest") if isinstance(raw.get("latest"), (dict, list, str)) else None
    if latest is not None and not any(k in raw for k in ("summary", "changes", "notes", "items")):
        return normalize_changelog(latest, version=str(raw.get("version") or version))
    summary = str(raw.get("summary") or raw.get("notes") or raw.get("title") or "").strip()[:500]
    bullets_raw = raw.get("changes") or raw.get("items") or raw.get("bullets") or []
    if isinstance(bullets_raw, str):
        bullets = [line.strip(" -*\t") for line in bullets_raw.splitlines() if line.strip()]
    elif isinstance(bullets_raw, list):
        bullets = [str(item).strip()[:400] for item in bullets_raw if str(item).strip()]
    else:
        bullets = []
    ver = str(raw.get("version") or version or "")
    return {"version": ver, "summary": summary, "changes": bullets[:40], "available": bool(summary or bullets)}


async def plugin_changes(plugin_id: str) -> dict[str, Any]:
    """Latest release notes for a catalogue plugin. Missing notes are not an error."""
    data = await fetch_index(force=False)
    entry = _find_entry(data, plugin_id)
    version = str((entry or {}).get("version") or "")
    notes = normalize_changelog((entry or {}).get("changelog"), version=version)
    if notes.get("available"):
        return {"id": plugin_id, "name": (entry or {}).get("name") or plugin_id, **notes}
    branch = _safe_branch((entry or {}).get("branch") or DEFAULT_BRANCH)
    for path in (f"{plugin_id}/changes.json", f"plugins/{plugin_id}/changes.json", f"changes/{plugin_id}.json"):
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await _fetch_file(client, path, branch)
            if resp.status_code >= 400:
                continue
            notes = normalize_changelog(resp.json(), version=version)
            if notes.get("available"):
                return {"id": plugin_id, "name": (entry or {}).get("name") or plugin_id, **notes}
        except (httpx.HTTPError, ValueError, RuntimeError):
            continue
    try:
        from backend.plugins.manager import get_manager

        rec = get_manager().records.get(plugin_id)
        local = rec.folder / "changes.json" if rec is not None else None
        if local is not None and local.is_file():
            notes = normalize_changelog(json.loads(local.read_text(encoding="utf-8")), version=version)
    except (OSError, ValueError):
        pass
    return {"id": plugin_id, "name": (entry or {}).get("name") or plugin_id, **notes}


def _tag_raw(item: Any, branch: str, *, beta: bool) -> dict | None:
    if not isinstance(item, dict):
        return None
    tagged = dict(item)
    tagged["branch"] = branch
    tagged["_branch"] = branch
    tagged["beta"] = beta
    return tagged


def _merge_raw_plugins(main_plugins: list, beta_plugins: list) -> list:
    """Merge main + beta index rows. One catalogue row per plugin id.

    * id only on main → main entry
    * id only on beta → beta entry, labelled beta / beta_only
    * id on both, same version and sha256 → keep the main entry (identical build)
    * id on both, beta is newer or a different build of the same version → beta entry
    * id on both, main is newer → keep main
    """
    merged: dict[str, dict] = {}
    order: list[str] = []
    beta_ref = _beta_branch()
    for raw in main_plugins:
        tagged = _tag_raw(raw, DEFAULT_BRANCH, beta=False)
        if tagged is None:
            continue
        pid = str(tagged.get("id") or "")
        if not pid or pid in merged:
            continue
        tagged["beta_only"] = False
        merged[pid] = tagged
        order.append(pid)
    for raw in beta_plugins:
        tagged = _tag_raw(raw, beta_ref, beta=True)
        if tagged is None:
            continue
        pid = str(tagged.get("id") or "")
        if not pid:
            continue
        existing = merged.get(pid)
        if existing is None:
            tagged["beta_only"] = True
            merged[pid] = tagged
            order.append(pid)
            continue
        main_ver = str(existing.get("version") or "")
        beta_ver = str(tagged.get("version") or "")
        main_sha = str(existing.get("sha256") or "").lower()
        beta_sha = str(tagged.get("sha256") or "").lower()
        main_parsed = mf.parse_version(main_ver)
        beta_parsed = mf.parse_version(beta_ver)
        same_build = main_ver == beta_ver and main_sha == beta_sha
        if same_build:
            existing["also_on_beta"] = True
            existing["beta_version"] = beta_ver
            continue
        if beta_parsed > main_parsed or (beta_parsed == main_parsed and beta_sha != main_sha):
            tagged["beta_only"] = False
            tagged["main_version"] = main_ver
            tagged["also_on_main"] = True
            merged[pid] = tagged
        else:
            existing["also_on_beta"] = True
            existing["beta_version"] = beta_ver
    return [merged[pid] for pid in order]


def _allowed_download_url(url: str, filename: str, branch: str) -> bool:
    """Only follow a catalogue download_url that points at this repo's zip on GitHub."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme != "https" or parsed.hostname not in _GITHUB_HOSTS:
        return False
    path = parsed.path or ""
    slug = repo()
    name = Path(filename).name
    if parsed.hostname == "raw.githubusercontent.com":
        return path.rstrip("/").endswith(f"/{slug}/{branch}/{name}") or path.rstrip("/").endswith(f"/{slug}/refs/heads/{branch}/{name}")
    if parsed.hostname == "github.com":
        return f"/{slug}/raw/{branch}/{name}" in path or f"/{slug}/raw/refs/heads/{branch}/{name}" in path
    # api.github.com /repos/owner/name/contents/file
    return path.rstrip("/").endswith(f"/repos/{slug}/contents/{name}")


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
    return {
        "repo": repo(),
        "generated": data.get("generated"),
        "plugins": entries,
        "beta": bool(data.get("beta")),
        "beta_error": data.get("beta_error"),
        "beta_branch": data.get("beta_branch"),
    }


def _find_entry(data: dict, plugin_id: str) -> dict | None:
    for raw in data.get("plugins") or []:
        clean = _clean_entry(raw)
        if clean and clean["id"] == plugin_id:
            return clean
    return None


async def _stream_to_path(client: httpx.AsyncClient, url: str, path: Path, *, params: dict | None, headers: dict[str, str],
                          digest: hashlib._Hash, entry: dict) -> int:
    size = 0
    async with client.stream("GET", url, params=params, headers=headers) as resp:
        if resp.status_code >= 400:
            raise RuntimeError(f"GitHub returned {resp.status_code} for {entry['file']}.")
        with open(path, "wb") as out:
            async for chunk in resp.aiter_bytes(1024 * 64):
                size += len(chunk)
                if size > 200 * 1024 * 1024:
                    raise RuntimeError("The plugin download is too large.")
                digest.update(chunk)
                out.write(chunk)
    return size


async def download(plugin_id: str) -> tuple[Path, str]:
    data = await fetch_index(force=True)
    entry = _find_entry(data, plugin_id)
    if entry is None:
        raise RuntimeError("That plugin is not in the catalogue (or is not signed).")
    if entry.get("beta") and not running_beta():
        raise RuntimeError("That plugin is not in the catalogue (or is not signed).")
    branch = _safe_branch(entry.get("branch") or DEFAULT_BRANCH)
    fd, name = tempfile.mkstemp(prefix="anvil-plugin-", suffix=".zip")
    os.close(fd)
    path = Path(name)
    digest = hashlib.sha256()
    size = 0
    try:
        async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
            url = f"{_api_base()}/repos/{repo()}/contents/{entry['file']}"
            try:
                size = await _stream_to_path(
                    client, url, path, params={"ref": branch}, headers=_headers(), digest=digest, entry=entry,
                )
            except RuntimeError:
                download_url = str(entry.get("download_url") or "")
                if not download_url or not _allowed_download_url(download_url, entry["file"], branch):
                    raise
                digest = hashlib.sha256()
                size = await _stream_to_path(
                    client, download_url, path, params=None, headers=_headers(raw=True), digest=digest, entry=entry,
                )
        if digest.hexdigest() != entry["sha256"] or (entry["size_bytes"] and size != entry["size_bytes"]):
            raise RuntimeError("The download does not match the catalogue (sha256/size). Nothing was installed.")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path, entry["file"]


def cache_state() -> dict:
    return {
        "error": _CACHE.get("error"),
        "repo": repo(),
        "has_token": bool(_token()),
        "beta": running_beta(),
        "beta_error": _CACHE.get("beta_error"),
    }
