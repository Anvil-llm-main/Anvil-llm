"""Updates-page status for installed Strata, QEngine and Basalt engines."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
from fastapi import HTTPException

from backend.config import get_setting, set_setting

ENGINES = ("strata", "qengine", "basalt")
REPOS = {
    "strata": "Niko1221/Strata",
    "qengine": "bpx03/QEngine",
    "basalt": "jesdga95/basalt",
}
LABELS = {"strata": "Strata", "qengine": "QEngine", "basalt": "Basalt"}


def _module(name: str):
    if name == "strata":
        from backend.runner import strata

        return strata
    if name == "qengine":
        from backend.runner import qengine

        return qengine
    from backend.runner import basalt

    return basalt


def _cache_key(name: str) -> str:
    return f"engine_update_{name}"


def _cached(name: str) -> dict[str, Any]:
    try:
        data = json.loads(get_setting(_cache_key(name), "") or "{}")
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


def installed_names() -> list[str]:
    names = []
    for name in ENGINES:
        try:
            if _module(name).requirements().get("installed"):
                names.append(name)
        except Exception:  # noqa: BLE001
            continue
    return names


def engine_status(name: str) -> dict[str, Any] | None:
    row = engine_listing(name)
    if not row or not row.get("is_installed"):
        return None
    return row


def engine_listing(name: str) -> dict[str, Any] | None:
    if name not in ENGINES:
        return None
    mod = _module(name)
    req = mod.requirements()
    cached = _cached(name)
    current = str(req.get("version") or "")
    latest = str(cached.get("latest") or "")
    job = req.get("job") or {}
    problems = list(req.get("problems") or [])
    can_run = bool(req.get("ok"))
    installed = bool(req.get("installed"))
    update_available = bool(installed and latest and current and latest != current)
    rebuild = name == "strata" and req.get("engine_choice") == "build"
    can_install = bool(req.get("can_install", can_run))
    install_label = "Build" if rebuild else "Install"
    return {
        "id": name,
        "name": LABELS[name],
        "installed": current if installed else "",
        "is_installed": installed,
        "latest": latest,
        "checked_at": cached.get("checked_at") or "",
        "notes": cached.get("notes") or "",
        "html_url": cached.get("html_url") or "",
        "update_available": update_available,
        "previous": str(req.get("previous_version") or ""),
        "rollback_available": bool(installed and req.get("previous_version")),
        "can_update": bool(installed and can_run),
        "can_install": can_install,
        "install_label": install_label,
        "problems": problems,
        "error": cached.get("error") or "",
        "job": job,
        "prepare_again": req.get("prepare_again") or "",
        "rebuild": rebuild,
        "rebuild_note": (
            "This update rebuilds Strata for this machine. It takes about 10 to 30 minutes."
            if rebuild and update_available
            else ""
        ),
        "engine_choice": req.get("engine_choice") or "",
    }


def overview() -> list[dict[str, Any]]:
    rows = []
    for name in ENGINES:
        row = engine_listing(name)
        if row:
            rows.append(row)
    return rows


async def check_one(name: str) -> dict[str, Any]:
    if name not in ENGINES:
        raise HTTPException(status_code=404, detail="Unknown engine.")
    await _check_names([name])
    row = engine_listing(name)
    return row or {}


async def check_installed() -> list[dict[str, Any]]:
    await _check_names(list(installed_names()))
    return overview()


async def _check_names(names: list[str]) -> None:
    from backend.net_proxy import client_kwargs
    from backend.updater.anvil import _headers

    for name in names:
        cached = {"checked_at": time.strftime("%Y-%m-%d %H:%M"), "latest": "", "notes": "", "html_url": "", "error": ""}
        try:
            async with httpx.AsyncClient(timeout=30, follow_redirects=True, **client_kwargs()) as client:
                resp = await client.get(
                    f"https://api.github.com/repos/{REPOS[name]}/releases/latest",
                    headers=_headers(),
                )
            if resp.status_code != 200:
                raise RuntimeError(f"GitHub release lookup failed ({resp.status_code}).")
            data = resp.json() or {}
            cached["latest"] = str(data.get("tag_name") or "")
            cached["notes"] = str(data.get("body") or "")[:8000]
            cached["html_url"] = str(data.get("html_url") or "")
            if not cached["latest"]:
                raise RuntimeError("Could not read the latest release tag.")
        except Exception as exc:  # noqa: BLE001
            cached["error"] = str(exc)[:300]
        set_setting(_cache_key(name), json.dumps(cached))


def _refuse_if_busy(name: str) -> None:
    mod = _module(name)
    busy = ""
    if hasattr(mod, "_engine_busy"):
        busy = mod._engine_busy(name)
    elif hasattr(mod, "_busy"):
        busy = mod._busy()
    if busy:
        raise HTTPException(status_code=409, detail=busy)


async def apply_engine(name: str) -> dict[str, Any]:
    if name not in ENGINES:
        raise HTTPException(status_code=404, detail="Unknown engine.")
    row = engine_status(name)
    if row is None:
        raise HTTPException(status_code=404, detail=f"{LABELS[name]} is not installed.")
    if not row["can_update"]:
        raise HTTPException(status_code=400, detail=" ".join(row["problems"]) or f"This host cannot run {LABELS[name]}.")
    _refuse_if_busy(name)
    mod = _module(name)
    if name == "basalt":
        await mod.install()
    elif name == "strata":
        await mod.start_install(source_build=mod.requirements().get("engine_choice") == "build", latest=True)
    else:
        await mod.start_install()
    return {"ok": True, "job": (mod.requirements().get("job") or {})}


def rollback_engine(name: str) -> dict[str, Any]:
    if name not in ENGINES:
        raise HTTPException(status_code=404, detail="Unknown engine.")
    if engine_status(name) is None:
        raise HTTPException(status_code=404, detail=f"{LABELS[name]} is not installed.")
    _refuse_if_busy(name)
    try:
        version = _module(name).rollback_version()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"ok": True, "version": version, "engine": engine_status(name)}


def notices() -> list[dict[str, Any]]:
    out = []
    for row in overview():
        if row.get("prepare_again") and row["id"] == "strata" and "after this Strata update" in str(row.get("prepare_again")):
            out.append({
                "component": "Strata",
                "key": f"strata:prepare:{row.get('installed')}",
                "title": "Strata models need Prepare again",
                "detail": row["prepare_again"],
                "notes": "",
                "apply_url": "",
            })
        if not row.get("update_available"):
            continue
        out.append({
            "component": row["name"],
            "key": f"{row['id']}:{row['latest']}",
            "title": f"{row['name']} {row['latest']} available",
            "detail": f"Installed: {row['installed'] or 'unknown'}",
            "notes": row.get("notes") or "",
            "apply_url": f"/api/updates/engines/{row['id']}/apply",
        })
    return out
