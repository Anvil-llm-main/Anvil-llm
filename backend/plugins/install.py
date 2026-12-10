"""Install / uninstall plugin zips (v1.6.0). See the plugin spec, sections 9 and 15.

A zip is ``<id>_<tier>.zip`` with one top-level folder ``<id>/`` holding ``plugin.json``. The
signature is checked before anything is written. Unsigned (or badly signed) zips are only
installed when the user has confirmed the "not approved by Anvil" warning, and they always run
as Free. Catalogue installs must be signed and must match the sha256 and size in index.json.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
import uuid
import zipfile
from pathlib import Path, PurePosixPath

from backend.plugins import manifest as mf
from backend.plugins import signature
from backend.plugins.manager import BUILTIN_DIR, get_manager, plugin_data_root, plugins_dir

MAX_ZIP_BYTES = 200 * 1024 * 1024
MAX_UNPACKED_BYTES = 500 * 1024 * 1024
MAX_FILES = 5000


class InstallError(ValueError):
    pass


class NeedsConfirmation(InstallError):
    def __init__(self, info: dict) -> None:
        super().__init__("This plugin is not signed by Anvil. Confirm the warning to install it anyway.")
        self.info = info


def parse_zip_name(filename: str) -> tuple[str, str]:
    name = Path(str(filename or "")).name.strip()
    # browsers add " (1)" to repeat downloads
    name = re.sub(r"\s*\(\d+\)(?=\.zip$)", "", name, flags=re.IGNORECASE)
    m = mf.ZIP_NAME_RE.match(name.lower())
    if not m:
        raise InstallError("The zip must be named <id>_<tier>.zip, for example ollama_api_free.zip.")
    return m.group("id"), m.group("tier")


def inspect_zip(zip_path: Path, filename: str) -> dict:
    """Validate layout, manifest and signature without writing anything."""
    plugin_id, name_tier = parse_zip_name(filename)
    size = Path(zip_path).stat().st_size
    if size > MAX_ZIP_BYTES:
        raise InstallError("The zip is too large (over 200 MB).")
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        raise InstallError("That file is not a valid zip.") from None
    with zf:
        infos = [i for i in zf.infolist() if i.filename.replace("\\", "/").split("/", 1)[0] != "__MACOSX"]
        if len(infos) > MAX_FILES:
            raise InstallError("The zip has too many files.")
        total = 0
        tops: set[str] = set()
        for info in infos:
            name = info.filename.replace("\\", "/")
            if not name.strip("/"):
                continue
            tops.add(name.split("/", 1)[0])
            total += int(info.file_size)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise InstallError(f"Symlinks are not allowed in plugin zips: {name}")
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or re.match(r"^[A-Za-z]:", name):
                raise InstallError(f"Unsafe path in zip: {name}")
        if total > MAX_UNPACKED_BYTES:
            raise InstallError("The zip unpacks to more than 500 MB.")
        if tops != {plugin_id}:
            raise InstallError(f"The zip must contain exactly one folder named {plugin_id}/ (found: {', '.join(sorted(tops)) or 'nothing'}).")
        try:
            raw = json.loads(zf.read(f"{plugin_id}/plugin.json").decode("utf-8-sig"))
        except KeyError:
            raise InstallError(f"{plugin_id}/plugin.json is missing.") from None
        except ValueError as exc:
            raise InstallError(f"plugin.json is not valid JSON: {exc}") from None
    try:
        manifest = mf.validate(raw, folder_name=plugin_id)
    except mf.ManifestError as exc:
        raise InstallError(str(exc)) from None
    if manifest["tier"] != name_tier:
        raise InstallError(f"The zip name says {name_tier} but plugin.json says {manifest['tier']}. They must match.")
    if (BUILTIN_DIR / plugin_id).is_dir():
        raise InstallError(f"'{plugin_id}' is a built-in Anvil plugin and can't be replaced by a zip.")
    result = signature.verify_zip(Path(zip_path), plugin_id)
    sig_state = "signed" if result.ok else ("invalid" if result.has_sig else "unsigned")
    return {
        "id": plugin_id,
        "name": manifest["name"],
        "version": manifest["version"],
        "tier": manifest["tier"],
        "effective_tier": manifest["tier"] if sig_state == "signed" else "free",
        "permissions": [{"id": p, "label": mf.PERMISSIONS.get(p, p)} for p in manifest["permissions"]],
        "signature": sig_state,
        "signed": sig_state == "signed",
        "signature_reasons": result.reasons[:12],
        "signer": result.signer_short,
        "has_requirements": False,
    }


def _extract(zip_path: Path, plugin_id: str, dest_root: Path) -> Path:
    target = dest_root / plugin_id
    target.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.endswith("/") or name.split("/", 1)[0] != plugin_id:
                continue
            rel = name[len(plugin_id) + 1:]
            if not rel or signature.is_junk(rel):
                continue
            out = target.joinpath(*PurePosixPath(rel).parts)
            if not str(out.resolve()).startswith(str(target.resolve())):
                raise InstallError(f"Unsafe path in zip: {name}")
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return target


async def install_zip(zip_path: Path, filename: str, *, accept_unsigned: bool = False, require_signed: bool = False,
                      origin: str = "upload") -> dict:
    import asyncio

    manager = get_manager()
    info = await asyncio.to_thread(inspect_zip, zip_path, filename)
    if require_signed and not info["signed"]:
        raise InstallError("Catalogue plugins must carry a valid Anvil signature, and this one doesn't: "
                           + "; ".join(info["signature_reasons"][:3]))
    if not info["signed"] and not accept_unsigned:
        raise NeedsConfirmation(info)
    plugin_id = info["id"]
    root = plugins_dir()
    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".staging-{plugin_id}-{uuid.uuid4().hex[:8]}"
    try:
        await asyncio.to_thread(_extract, zip_path, plugin_id, staging)
        async with manager.lock:
            rec = manager.records.get(plugin_id)
            was_enabled = bool(rec and rec.enabled)
            if rec is not None and rec.state in {"running", "loading"}:
                await manager._unload(plugin_id, state="off")
            final = root / plugin_id
            old = root / f".old-{plugin_id}-{uuid.uuid4().hex[:8]}"
            if final.exists():
                os.replace(final, old)
            os.replace(staging / plugin_id, final)
            shutil.rmtree(old, ignore_errors=True)
            rec = manager.refresh_one(plugin_id)
            if rec is not None:
                rec.add_log("INFO", f"installed v{info['version']} from {origin} ({info['signature']})")
                if was_enabled:
                    await manager._load(plugin_id)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    rec = manager.records.get(plugin_id)
    return {"installed": info, "plugin": rec.public() if rec else None}


async def uninstall(plugin_id: str, *, delete_data: bool = False) -> dict:
    manager = get_manager()
    async with manager.lock:
        rec = manager.records.get(plugin_id)
        if rec is None:
            raise KeyError(plugin_id)
        if rec.source == "builtin":
            raise InstallError("Built-in plugins can't be uninstalled. Turn them off instead.")
        await manager._unload(plugin_id, state="off")
        folder = plugins_dir() / plugin_id
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
        if delete_data:
            shutil.rmtree(plugin_data_root() / plugin_id, ignore_errors=True)
            from backend.config import connect

            with connect() as conn:
                conn.execute("DELETE FROM settings WHERE key IN (?, ?)", (f"plugin_settings:{plugin_id}", f"plugin_enabled:{plugin_id}"))
        manager.records.pop(plugin_id, None)
    return {"ok": True, "id": plugin_id, "data_deleted": delete_data}


def save_upload(fileobj, suffix: str = ".zip") -> Path:
    fd, name = tempfile.mkstemp(prefix="anvil-plugin-", suffix=suffix)
    total = 0
    with os.fdopen(fd, "wb") as out:
        while True:
            chunk = fileobj.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_ZIP_BYTES:
                out.close()
                os.unlink(name)
                raise InstallError("The zip is too large (over 200 MB).")
            out.write(chunk)
    return Path(name)
