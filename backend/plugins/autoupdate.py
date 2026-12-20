"""Plugin auto-update (v1.6.1, LDP-112).

Settings -> Plugins -> "Auto-update plugins" (off by default). When on, Anvil checks the catalogue
every few hours and installs newer versions of installed plugins. Every download is checked
against the catalogue's sha256/size and the zip's plugin.sig is verified again (catalogue installs
must be signed). An update is NOT installed automatically, and is flagged for the user instead,
when it would change the plugin's tier, its effective trust (for example an unsigned hand-installed
copy being replaced by a signed one), or when it asks for permissions the installed version
doesn't have. Built-in plugins are never touched.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from pathlib import Path

from backend.plugins import catalog, install
from backend.plugins.manager import get_manager

log = logging.getLogger("llm_dash.plugins.autoupdate")

SETTING = "plugin_auto_update"
INTERVAL_SECONDS = 6 * 3600
FIRST_DELAY_SECONDS = 120
_STATE: dict = {"last_check": None, "last_error": None, "updated": [], "flagged": {}}
_TASK: asyncio.Task | None = None


def enabled() -> bool:
    from backend.config import get_setting

    return str(get_setting(SETTING, "false") or "false").strip().lower() in {"1", "true", "yes", "on"}


def set_enabled(value: bool) -> bool:
    from backend.config import set_setting

    set_setting(SETTING, "true" if value else "false")
    return enabled()


def review_reasons(entry: dict, rec) -> list[str]:
    """Why this catalogue update needs the user's OK instead of installing by itself."""
    reasons: list[str] = []
    m = rec.manifest or {}
    if (entry.get("tier") or "free") != (m.get("tier") or "free"):
        reasons.append(f"tier changes from {m.get('tier') or 'free'} to {entry.get('tier')}")
    if not rec.trusted or rec.effective_tier != (entry.get("tier") or "free"):
        reasons.append("trust changes (the installed copy is not signed by Anvil)" if not rec.trusted
                       else "the plugin's effective tier would change")
    old = set(m.get("permissions") or [])
    new = {p["id"] if isinstance(p, dict) else str(p) for p in entry.get("permissions") or []}
    added = sorted(new - old)
    if added:
        reasons.append("asks for new permissions: " + ", ".join(added))
    return list(dict.fromkeys(reasons))


async def updates(force: bool = False) -> dict:
    """Installed plugins with a newer catalogue version, each marked auto or needs review."""
    try:
        cat = await catalog.catalogue(force=force)
    except RuntimeError as exc:
        return {"count": 0, "items": [], "error": str(exc), **status()}
    records = get_manager().records
    items = []
    for entry in cat.get("plugins") or []:
        if not entry.get("update_available"):
            continue
        rec = records.get(entry["id"])
        if rec is None or rec.source == "builtin":
            continue
        reasons = review_reasons(entry, rec)
        items.append({
            "id": entry["id"], "name": entry.get("name"), "installed_version": entry.get("installed_version"),
            "version": entry.get("version"), "compatible": entry.get("compatible", True),
            "needs_review": bool(reasons), "reasons": reasons, "beta": bool(entry.get("beta")),
            "changelog": entry.get("changelog") or {},
        })
    return {"count": len(items), "items": items, "error": None, **status()}


def status() -> dict:
    return {"auto_update": enabled(), "last_check": _STATE["last_check"], "last_error": _STATE["last_error"],
            "recently_updated": list(_STATE["updated"][-10:]), "flagged": dict(_STATE["flagged"])}


async def _install_one(item: dict) -> None:
    rec = get_manager().records.get(item["id"])
    path, filename = await catalog.download(item["id"])
    try:
        info = await asyncio.to_thread(install.inspect_zip, Path(path), filename)
        # Re-check against what is actually in the signed zip, not just index.json.
        zip_entry = {"tier": info["tier"], "permissions": info["permissions"]}
        reasons = review_reasons(zip_entry, rec) if rec is not None else ["not installed"]
        if not info["signed"]:
            reasons.append("the download is not signed by Anvil")
        if reasons:
            _STATE["flagged"][item["id"]] = reasons
            get_manager().log_for(item["id"], "WARN", "auto-update held for review: " + "; ".join(reasons))
            return
        await install.install_zip(Path(path), filename, require_signed=True, origin="auto-update")
        _STATE["updated"].append({"id": item["id"], "version": info["version"], "at": time.time()})
        _STATE["flagged"].pop(item["id"], None)
    finally:
        Path(path).unlink(missing_ok=True)


async def run_once(force: bool = True) -> dict:
    data = await updates(force=force)
    _STATE["last_check"] = time.time()
    _STATE["last_error"] = data.get("error")
    for item in data["items"]:
        if item["needs_review"] or not item.get("compatible", True):
            _STATE["flagged"][item["id"]] = item["reasons"] or ["needs a newer Anvil-LLM"]
            continue
        try:
            await _install_one(item)
        except Exception as exc:  # noqa: BLE001
            _STATE["last_error"] = f"{item['id']}: {exc}"[:300]
            log.warning("plugin auto-update failed for %s: %s", item["id"], exc)
    return status()


async def _loop() -> None:
    await asyncio.sleep(FIRST_DELAY_SECONDS)
    while True:
        if enabled():
            with contextlib.suppress(Exception):
                await run_once(force=True)
        await asyncio.sleep(INTERVAL_SECONDS)


def start() -> None:
    global _TASK
    if _TASK is None or _TASK.done():
        _TASK = asyncio.get_running_loop().create_task(_loop())


async def stop() -> None:
    global _TASK
    if _TASK is not None:
        _TASK.cancel()
        with contextlib.suppress(BaseException):
            await _TASK
        _TASK = None
