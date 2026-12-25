"""Plugin management API (v1.6.0): /api/plugin-manager/...

Plugin routes themselves live at /api/plugins/<id>/... (see manager.PluginDispatchMiddleware).
"""

from __future__ import annotations

import re
import secrets
import asyncio
import mimetypes
import subprocess
import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from backend.plugins import autoupdate, catalog, firewall, install, manifest as mf, tools
from backend.plugins.manager import deps_dir, get_manager

router = APIRouter(prefix="/api/plugin-manager", tags=["plugins"])

UI_TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml",
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".json": "application/json"}


def _rec(plugin_id: str):
    rec = get_manager().records.get(plugin_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Plugin not found.")
    return rec


def _overview() -> dict:
    return {
        "plugins": get_manager().list_public(),
        "tool_settings": tools.tool_settings(),
        "catalogue": catalog.cache_state(),
        "licence_pro": get_manager().licence_is_pro(),
        "auto_update": autoupdate.status(),
    }


@router.get("")
def list_plugins() -> dict:
    return _overview()


@router.post("/rescan")
async def rescan() -> dict:
    await asyncio.to_thread(get_manager().discover)
    return _overview()


class EnableBody(BaseModel):
    enabled: bool


@router.post("/{plugin_id}/enabled")
async def set_enabled(plugin_id: str, body: EnableBody) -> dict:
    _rec(plugin_id)
    rec = await get_manager().set_enabled(plugin_id, body.enabled)
    return {"plugin": rec.public(), **_overview()}


@router.post("/{plugin_id}/reload")
async def reload_plugin(plugin_id: str) -> dict:
    _rec(plugin_id)
    try:
        rec = await get_manager().reload(plugin_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Plugin not found.") from None
    return {"plugin": rec.public(), **_overview()}


@router.get("/{plugin_id}/settings")
def read_settings(plugin_id: str) -> dict:
    rec = _rec(plugin_id)
    return {"schema": rec.public()["settings_schema"], "values": get_manager().settings_for(plugin_id, include_secrets=False)}


class SettingsBody(BaseModel):
    values: dict = Field(default_factory=dict)


@router.put("/{plugin_id}/settings")
def write_settings(plugin_id: str, body: SettingsBody) -> dict:
    _rec(plugin_id)
    try:
        values, changed = get_manager().save_settings(plugin_id, body.values)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"values": values, "changed": changed}


# v1.6.1a: secret settings — generate / copy / clear. Values are never logged.
SECRET_KEY_RE = re.compile(r"^[a-z0-9_]{1,64}$")


def _secret_setting(plugin_id: str, key: str) -> dict:
    rec = _rec(plugin_id)
    if not SECRET_KEY_RE.match(key):
        raise HTTPException(status_code=400, detail="Invalid setting key.")
    for item in (rec.manifest or {}).get("settings") or []:
        if item.get("key") == key:
            if item.get("type") != "secret":
                raise HTTPException(status_code=400, detail=f"{key} is not a secret setting.")
            return item
    raise HTTPException(status_code=404, detail=f"This plugin has no setting {key}.")


def _no_store(payload: dict) -> JSONResponse:
    return JSONResponse(payload, headers={"Cache-Control": "no-store", "Pragma": "no-cache"})


@router.post("/{plugin_id}/settings/{key}/generate")
def generate_secret(plugin_id: str, key: str) -> JSONResponse:
    item = _secret_setting(plugin_id, key)
    if not item.get("generate"):
        raise HTTPException(status_code=400, detail=f"{key} does not offer Generate.")
    value = f"{item.get('generate_prefix') or ''}{secrets.token_urlsafe(32)}"
    try:
        get_manager().save_settings(plugin_id, {key: value})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    rec = _rec(plugin_id)
    return _no_store({"ok": True, "key": key, "set": True, "plugin": rec.public()})


@router.post("/{plugin_id}/settings/{key}/copy")
def copy_secret(plugin_id: str, key: str) -> JSONResponse:
    """The saved secret, for the clipboard only (the page never shows it)."""
    _secret_setting(plugin_id, key)
    value = get_manager().settings_for(plugin_id, include_secrets=True).get(key)
    if not value:
        raise HTTPException(status_code=404, detail="No value is saved for this setting.")
    return _no_store({"value": str(value)})


@router.post("/{plugin_id}/settings/{key}/clear")
def clear_secret(plugin_id: str, key: str) -> JSONResponse:
    _secret_setting(plugin_id, key)
    try:
        get_manager().save_settings(plugin_id, {key: ""})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return _no_store({"ok": True, "key": key, "set": False})


@router.get("/{plugin_id}/logs")
def read_logs(plugin_id: str) -> dict:
    rec = _rec(plugin_id)
    return {"logs": list(rec.logs)[-200:]}


@router.delete("/{plugin_id}")
async def uninstall_plugin(plugin_id: str, delete_data: bool = Query(default=False)) -> dict:
    _rec(plugin_id)
    try:
        result = await install.uninstall(plugin_id, delete_data=delete_data)
    except install.InstallError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {**result, **_overview()}


@router.post("/install")
async def install_upload(request: Request, filename: str = Query(..., max_length=200),
                         accept_unsigned: bool = Query(default=False)) -> dict:
    """Manual zip install. The body is the raw zip (no multipart)."""
    import os
    import tempfile

    fd, name = tempfile.mkstemp(prefix="anvil-plugin-", suffix=".zip")
    path = Path(name)
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            async for chunk in request.stream():
                total += len(chunk)
                if total > install.MAX_ZIP_BYTES:
                    raise HTTPException(status_code=413, detail="The zip is too large (over 200 MB).")
                out.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="No file was received.")
        try:
            result = await install.install_zip(path, filename, accept_unsigned=accept_unsigned, origin="manual upload")
        except install.NeedsConfirmation as exc:
            raise HTTPException(status_code=409, detail={"message": str(exc), "needs_confirmation": True, "plugin": exc.info}) from None
        except install.InstallError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
    finally:
        path.unlink(missing_ok=True)
    return {**result, **_overview()}


@router.get("/catalog")
async def read_catalog(refresh: bool = Query(default=False)) -> dict:
    try:
        return await catalog.catalogue(force=refresh)
    except RuntimeError as exc:
        return {"repo": catalog.repo(), "plugins": [], "error": str(exc)}


@router.get("/catalog/{plugin_id}/changes")
async def read_plugin_changes(plugin_id: str) -> dict:
    if not mf.ID_RE.match(plugin_id or ""):
        raise HTTPException(status_code=400, detail="Invalid plugin id.")
    try:
        return await catalog.plugin_changes(plugin_id)
    except RuntimeError as exc:
        return {"id": plugin_id, "available": False, "summary": "", "changes": [], "error": str(exc)}


class RepoBody(BaseModel):
    repo: str = Field(default="", max_length=120)


@router.put("/catalog/repo")
def write_catalog_repo(body: RepoBody) -> dict:
    try:
        return {"repo": catalog.set_repo(body.repo)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.post("/catalog/{plugin_id}/install")
async def install_from_catalog(plugin_id: str) -> dict:
    try:
        path, filename = await catalog.download(plugin_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    try:
        result = await install.install_zip(path, filename, require_signed=True, origin="catalogue")
    except install.InstallError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    finally:
        path.unlink(missing_ok=True)
    return {**result, **_overview()}


# v1.6.1 (LDP-112): plugin updates and the auto-update switch.
@router.get("/updates")
async def read_updates(refresh: bool = Query(default=False)) -> dict:
    return await autoupdate.updates(force=refresh)


class AutoUpdateBody(BaseModel):
    enabled: bool


@router.put("/auto-update")
def write_auto_update(body: AutoUpdateBody) -> dict:
    autoupdate.set_enabled(body.enabled)
    return autoupdate.status()


@router.post("/auto-update/run")
async def run_auto_update() -> dict:
    return {**(await autoupdate.run_once(force=True)), **_overview()}


# v1.6.1 (LDP-113c): plugin ports and the firewall.
@router.get("/{plugin_id}/firewall")
async def read_firewall(plugin_id: str) -> dict:
    rec = _rec(plugin_id)
    return await asyncio.to_thread(firewall.check, rec)


@router.post("/{plugin_id}/firewall/open")
async def open_firewall(plugin_id: str) -> dict:
    rec = _rec(plugin_id)
    report = await asyncio.to_thread(firewall.open_ports, rec)
    rec.firewall = report
    return report


class ToolSettingsBody(BaseModel):
    mode: str | None = None
    allow_write: bool | None = None


@router.put("/tool-settings")
def write_tool_settings(body: ToolSettingsBody) -> dict:
    try:
        return {"tool_settings": tools.save_tool_settings(body.mode, body.allow_write)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.get("/tools")
def list_tools() -> dict:
    return {"tools": [t.public() for t in tools.all_tools()], "tool_settings": tools.tool_settings()}


@router.post("/{plugin_id}/requirements")
async def install_requirements(plugin_id: str) -> dict:
    """Install a plugin's requirements.txt into its own folder (data/plugin_deps/<id>)."""
    rec = _rec(plugin_id)
    req = rec.folder / "requirements.txt"
    if not req.is_file():
        raise HTTPException(status_code=404, detail="This plugin has no requirements.txt.")
    target = deps_dir(plugin_id)
    target.mkdir(parents=True, exist_ok=True)

    def run() -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--target", str(target), "-r", str(req)],
                              capture_output=True, text=True, timeout=900, check=False)

    proc = await asyncio.to_thread(run)
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=f"pip failed: {(proc.stderr or proc.stdout or '')[-400:]}")
    packages = [line.strip() for line in req.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    # v1.6.2: a running (or failed but enabled) plugin is restarted so it picks the packages up.
    restarted = False
    if rec.enabled and rec.state in {"running", "failed"}:
        try:
            rec = await get_manager().reload(plugin_id)
            restarted = True
        except Exception:  # noqa: BLE001
            restarted = False
    return {"ok": True, "packages": packages, "restarted": restarted, "plugin": rec.public(), **_overview()}


@router.get("/{plugin_id}/requirements")
def read_requirements(plugin_id: str) -> dict:
    rec = _rec(plugin_id)
    req = rec.folder / "requirements.txt"
    if not req.is_file():
        return {"packages": [], "installed": False}
    pkgs = [line.strip() for line in req.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    return {"packages": pkgs, "installed": deps_dir(plugin_id).is_dir()}


@router.get("/{plugin_id}/files/{file_path:path}")
def plugin_file(plugin_id: str, file_path: str) -> Response:
    """Serve a plugin's UI files (ui/ and assets/ only) so CSP 'self' allows them."""
    rec = _rec(plugin_id)
    parts = Path(file_path).parts
    if not parts or parts[0] not in {"ui", "assets"} or any(p in {"..", ""} for p in parts):
        raise HTTPException(status_code=404, detail="Not Found")
    root = rec.folder.resolve()
    path = (rec.folder / file_path).resolve()
    if root not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Not Found")
    media = UI_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return Response(path.read_bytes(), media_type=media, headers={"Cache-Control": "no-cache"})
