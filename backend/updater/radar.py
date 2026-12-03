"""v1.5.3d: GGUF-Radar updater for the built-in scanner (alongside llama.cpp and Anvil-LLM).

GGUF-Radar by @Root0ne (https://github.com/Root0ne/gguf-radar, MIT) is the upstream of the
built-in scanner's rules. Anvil-LLM ships a built-in port synced to a known upstream baseline
(currently v0.1.8). This module checks upstream releases for newer versions and, when the user
updates, installs the upstream release (source, ``rules/*.yar``, known template hashes,
CHANGELOG and LICENSE) into ``<data>/gguf-radar/current`` as an in-place update of the built-in
engine, with a pre-update backup (including a snapshot of the shipped baseline) so it can be
rolled back. Upstream Python is stored, never executed by Anvil-LLM.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

from backend import config
from backend.radar.engine import ATTRIBUTION, BASELINE_VERSION, ENGINE_NAME, ENGINE_VERSION
from backend.updater import core

router = core.router

UPSTREAM_REPO = "Root0ne/gguf-radar"
UPSTREAM_URL = "https://github.com/Root0ne/gguf-radar"
MAX_ARCHIVE = 50 * 1024 * 1024
KEEP_FILES = ("LICENSE", "LICENSE-ASSETS", "README.md", "CHANGELOG.md", "pyproject.toml", "CITATION.cff")
KEEP_DIRS = ("src", "rules", "scripts", "docs")
_TAG_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_lock = asyncio.Lock()


def radar_root() -> Path:
    path = config.DATA_DIR / "gguf-radar"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _state_path() -> Path:
    return radar_root() / "state.json"


def _meta_path(root: Path | None = None) -> Path:
    return (root or (radar_root() / "current")) / "anvil-meta.json"


def read_state() -> dict[str, Any]:
    try:
        data = json.loads(_state_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_state(data: dict[str, Any]) -> dict[str, Any]:
    _state_path().write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _headers() -> dict[str, str]:
    return {"User-Agent": core.USER_AGENT, "Accept": "application/vnd.github+json"}


def source_tarball_url(ref: str) -> str:
    """GitHub source tarball for ``ref`` — never a platform-specific release binary or wheel."""
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", str(ref or "")):
        raise ValueError("Invalid GGUF-Radar ref.")
    return f"{core.github_base()}/repos/{UPSTREAM_REPO}/tarball/{ref}"


def pick_radar_asset(assets: list[dict[str, object]]) -> dict[str, object] | None:
    """If a release lists mixed files, keep only a platform-independent source archive.

    GGUF-Radar is installed as a source tree (rules + Python package). Prebuilt
    Linux/Windows/ARM wheels and accelerator binaries are rejected so a CPU-only
    x86_64 host cannot be handed a CUDA or aarch64 build.
    """
    from backend.updater.platform import pick_source_asset

    return pick_source_asset(assets)  # type: ignore[arg-type]


def _builtin() -> dict[str, Any]:
    return {
        "name": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "baseline": BASELINE_VERSION,
        "attribution": ATTRIBUTION,
    }


def _normalize_version(text: str | None) -> tuple[int, ...]:
    parts = [int(part) for part in re.findall(r"\d+", str(text or ""))[:4]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def _version_tuple(text: str | None) -> tuple[int, ...]:
    return _normalize_version(text)


def version_greater(latest: str | None, installed: str | None) -> bool:
    """True only when ``latest`` is a strictly newer semver than ``installed``."""
    if not str(latest or "").strip():
        return False
    return _normalize_version(latest) > _normalize_version(installed)


def _is_baseline_snapshot(tree: Path) -> bool:
    if (tree / "BASELINE").is_file():
        return True
    try:
        data = json.loads(_meta_path(tree).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("source") == "built-in" and not (tree / "src" / "gguf_radar" / "__init__.py").is_file()


def overlay_present(root: Path | None = None) -> bool:
    current = root or (radar_root() / "current")
    if not current.is_dir() or _is_baseline_snapshot(current):
        return False
    return (current / "src" / "gguf_radar" / "__init__.py").is_file() or (current / "LICENSE").is_file()


def _read_meta(root: Path | None = None) -> dict[str, Any]:
    try:
        data = json.loads(_meta_path(root).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_meta(data: dict[str, Any], root: Path | None = None) -> None:
    path = _meta_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def baseline_installed() -> dict[str, Any]:
    return {
        "version": BASELINE_VERSION,
        "tag": f"v{BASELINE_VERSION}",
        "source": "built-in",
        "label": f"v{BASELINE_VERSION} (built-in)",
    }


def _active_installed(state: dict[str, Any] | None = None) -> dict[str, Any]:
    """The version of the built-in engine currently in use (shipped or updated in place)."""
    state = state if state is not None else read_state()
    current = radar_root() / "current"
    if overlay_present(current):
        inst = {**(state.get("installed") or {}), **_read_meta(current)}
        version = str(inst.get("version") or "").lstrip("vV") or BASELINE_VERSION
        inst["version"] = version
        inst["tag"] = inst.get("tag") or f"v{version}"
        inst["source"] = "updated"
        inst["label"] = f"v{version}"
        return inst
    return baseline_installed()


def _installed_version(state: dict[str, Any]) -> str | None:
    return _active_installed(state).get("version")


def status() -> dict[str, Any]:
    state = read_state()
    installed = _active_installed(state)
    latest = state.get("latest") or {}
    available = version_greater(latest.get("version"), installed.get("version"))
    current = radar_root() / "current"
    backups = sorted((radar_root() / "backups").glob("gguf-radar-*.tar.gz")) if (radar_root() / "backups").is_dir() else []
    if not latest:
        status_name = "not-checked"
    else:
        status_name = "update-available" if available else "up-to-date"
    return {
        "component": "GGUF-Radar",
        "repo": UPSTREAM_REPO,
        "url": UPSTREAM_URL,
        "builtin": _builtin(),
        "installed": installed,
        "latest": latest or None,
        "update_available": available,
        "checked_at": state.get("checked_at"),
        "status": state.get("status") or status_name,
        "message": state.get("message") or "",
        "upstream_present": overlay_present(current),
        "rules": sorted(p.name for p in (current / "rules").glob("*.yar")) if overlay_present(current) and (current / "rules").is_dir() else [],
        "backup_available": bool(backups),
        "license": "MIT · Copyright (c) 2026 @Root0ne",
    }


async def check(client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    state = read_state()
    base = core.github_base()
    owns = client is None
    client = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
    latest: dict[str, Any] = {}
    try:
        rel = await client.get(f"{base}/repos/{UPSTREAM_REPO}/releases/latest", headers=_headers())
        if rel.status_code == 200:
            data = rel.json() or {}
            tag = str(data.get("tag_name") or "")
            if _TAG_RE.match(tag):
                latest = {
                    "version": tag.lstrip("vV"),
                    "tag": tag,
                    "published_at": data.get("published_at"),
                    "notes": core.summarize_notes(data.get("body") or "", limit=3000),
                    "html_url": data.get("html_url") or f"{UPSTREAM_URL}/releases/tag/{tag}",
                    "from": "release",
                }
        commits = await client.get(f"{base}/repos/{UPSTREAM_REPO}/commits", params={"per_page": 5}, headers=_headers())
        if commits.status_code == 200:
            items = commits.json() or []
            if items:
                head = items[0] or {}
                latest.setdefault("from", "commit")
                latest["commit"] = str(head.get("sha") or "")[:40]
                latest["commit_date"] = ((head.get("commit") or {}).get("committer") or {}).get("date")
                latest["commits"] = [
                    f"{str((c or {}).get('sha') or '')[:7]} {str(((c or {}).get('commit') or {}).get('message') or '').splitlines()[0][:120]}"
                    for c in items if c
                ]
        if not latest:
            state.update(status="offline", message="GitHub did not return GGUF-Radar release data.", checked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        else:
            state.update(latest=latest, status=None, message="", checked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    except httpx.HTTPError as exc:
        state.update(status="offline", message=f"Could not reach GitHub: {exc.__class__.__name__}", checked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    finally:
        if owns:
            await client.aclose()
    _write_state(state)
    return status()


def _safe_extract(archive: bytes, dest: Path) -> Path:
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as handle:
        handle.extractall(dest, filter="data")
    tops = [item for item in dest.iterdir() if item.is_dir()]
    return tops[0] if len(tops) == 1 else dest


def validate_tree(tree: Path) -> str:
    """The archive must be GGUF-Radar: MIT LICENSE by Root0ne + the gguf_radar package."""
    licence = tree / "LICENSE"
    if not licence.is_file() or "MIT" not in licence.read_text(encoding="utf-8", errors="replace"):
        raise ValueError("Upstream archive has no MIT LICENSE.")
    if "Root0ne" not in licence.read_text(encoding="utf-8", errors="replace"):
        raise ValueError("Upstream LICENSE does not credit @Root0ne.")
    if not (tree / "src" / "gguf_radar" / "__init__.py").is_file():
        raise ValueError("Upstream archive does not contain the gguf_radar package.")
    match = re.search(r'^version\s*=\s*"([^"]+)"', (tree / "pyproject.toml").read_text(encoding="utf-8", errors="replace") if (tree / "pyproject.toml").is_file() else "", re.M)
    return match.group(1) if match else ""


def _write_baseline_snapshot(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "BASELINE").write_text(BASELINE_VERSION + "\n", encoding="utf-8")
    _write_meta({"version": BASELINE_VERSION, "tag": f"v{BASELINE_VERSION}", "source": "built-in"}, dest)
    licence = Path(__file__).resolve().parents[1] / "radar" / "LICENSE-gguf-radar"
    if licence.is_file():
        shutil.copy2(licence, dest / "LICENSE")


def _backup_current() -> str | None:
    current = radar_root() / "current"
    backups = radar_root() / "backups"
    backups.mkdir(parents=True, exist_ok=True)
    version = _installed_version(read_state()) or BASELINE_VERSION
    target = backups / f"gguf-radar-{re.sub(r'[^A-Za-z0-9._-]', '_', version)}-{time.strftime('%Y%m%d-%H%M%S')}.tar.gz"
    work = None
    if overlay_present(current):
        with tarfile.open(target, "w:gz") as handle:
            handle.add(current, arcname="current")
    else:
        work = radar_root() / "baseline-snap"
        shutil.rmtree(work, ignore_errors=True)
        snap = work / "current"
        _write_baseline_snapshot(snap)
        with tarfile.open(target, "w:gz") as handle:
            handle.add(snap, arcname="current")
        shutil.rmtree(work, ignore_errors=True)
    items = sorted(backups.glob("gguf-radar-*.tar.gz"), key=lambda p: p.stat().st_mtime)
    for old in items[:-5]:
        old.unlink(missing_ok=True)
    return str(target)


def _record_installed(state: dict[str, Any], *, version: str, tag: str | None = None, commit: str | None = None, rolled_back: bool = False) -> dict[str, Any]:
    installed = {
        "version": version,
        "tag": tag or f"v{version}",
        "commit": commit,
        "source": "updated",
        "label": f"v{version}",
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if rolled_back:
        installed["rolled_back"] = True
    current = radar_root() / "current"
    if current.is_dir():
        _write_meta({k: v for k, v in installed.items() if k != "commit" or v}, current)
    state.update(installed=installed, status=None, message=f"GGUF-Radar {version} updated in place.")
    _write_state(state)
    return installed


async def apply() -> dict[str, Any]:
    async with _lock:
        state = read_state()
        if not state.get("latest"):
            await check()
            state = read_state()
        latest = state.get("latest") or {}
        ref = latest.get("tag") or latest.get("commit")
        if not ref or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", str(ref)):
            raise HTTPException(status_code=502, detail="No GGUF-Radar release found upstream.")
        url = source_tarball_url(str(ref))
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=True) as client:
                resp = await client.get(url, headers=_headers())
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Could not download GGUF-Radar: {exc.__class__.__name__}") from exc
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"GitHub returned HTTP {resp.status_code} for the GGUF-Radar archive.")
        if len(resp.content) > MAX_ARCHIVE:
            raise HTTPException(status_code=502, detail="GGUF-Radar archive is unexpectedly large.")
        root = radar_root()
        work = root / "update"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            tree = await asyncio.to_thread(_safe_extract, resp.content, work)
            version = await asyncio.to_thread(validate_tree, tree)
        except (tarfile.TarError, ValueError, OSError) as exc:
            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(status_code=502, detail=f"Downloaded GGUF-Radar archive was rejected: {exc}") from exc
        version = version or str(latest.get("version") or "").lstrip("vV")
        backup = await asyncio.to_thread(_backup_current)
        staged = root / "current.new"
        shutil.rmtree(staged, ignore_errors=True)
        staged.mkdir()
        for name in KEEP_FILES:
            if (tree / name).is_file():
                shutil.copy2(tree / name, staged / name)
        for name in KEEP_DIRS:
            if (tree / name).is_dir():
                shutil.copytree(tree / name, staged / name, ignore=shutil.ignore_patterns("__pycache__", "*.gguf", "*.bin"))
        current = root / "current"
        old = root / "current.old"
        shutil.rmtree(old, ignore_errors=True)
        if current.exists():
            current.replace(old)
        staged.replace(current)
        shutil.rmtree(old, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
        installed = _record_installed(state, version=version, tag=latest.get("tag"), commit=latest.get("commit"))
        try:
            from backend.runner.manager import append_log

            append_log("INFO", "updater", "GGUF-Radar", f"GGUF-Radar {installed['version']} updated the built-in engine from {UPSTREAM_REPO} (backup: {Path(backup).name if backup else 'none'})")
        except Exception:  # noqa: BLE001
            pass
        return {**status(), "ok": True, "backup": backup}


async def rollback() -> dict[str, Any]:
    async with _lock:
        backups = sorted((radar_root() / "backups").glob("gguf-radar-*.tar.gz"), key=lambda p: p.stat().st_mtime)
        if not backups:
            raise HTTPException(status_code=400, detail="No GGUF-Radar backup to roll back to.")
        latest = backups[-1]
        work = radar_root() / "rollback"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        with tarfile.open(latest, "r:gz") as handle:
            handle.extractall(work, filter="data")
        restored = work / "current"
        current = radar_root() / "current"
        if _is_baseline_snapshot(restored):
            shutil.rmtree(current, ignore_errors=True)
            shutil.rmtree(work, ignore_errors=True)
            latest.unlink(missing_ok=True)
            state = read_state()
            state["installed"] = baseline_installed()
            state["message"] = f"GGUF-Radar rolled back to v{BASELINE_VERSION} (built-in)."
            state["status"] = None
            _write_state(state)
            return {**status(), "ok": True}
        version = validate_tree(restored)
        shutil.rmtree(current, ignore_errors=True)
        restored.replace(current)
        shutil.rmtree(work, ignore_errors=True)
        latest.unlink(missing_ok=True)
        state = read_state()
        _record_installed(state, version=version or BASELINE_VERSION, tag=f"v{version or BASELINE_VERSION}", rolled_back=True)
        return {**status(), "ok": True}


def notice() -> dict[str, Any] | None:
    info = status()
    if not info["update_available"]:
        return None
    latest = info["latest"] or {}
    installed = info["installed"] or {}
    return {
        "component": "GGUF-Radar",
        "key": f"radar:{latest.get('version') or (latest.get('commit') or '')[:7]}",
        "title": f"GGUF-Radar {latest.get('version')} available",
        "detail": f"Installed: {installed.get('label') or installed.get('version') or 'built-in'} · by @Root0ne (MIT)",
        "notes": latest.get("notes") or "\n".join(f"• {c}" for c in latest.get("commits") or []),
        "apply_url": "/api/updates/radar/apply",
    }


@router.get("/radar")
@router.get("/radar/status")
def radar_status_endpoint() -> dict[str, Any]:
    return status()


@router.post("/radar/check")
async def radar_check_endpoint() -> dict[str, Any]:
    return await check()


@router.post("/radar/apply")
async def radar_apply_endpoint() -> dict[str, Any]:
    return await apply()


@router.post("/radar/rollback")
async def radar_rollback_endpoint() -> dict[str, Any]:
    try:
        return await rollback()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
