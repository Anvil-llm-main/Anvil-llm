"""v1.6.2d: read-only folder browser limited to mounted shares.

Used by ``GET /api/storage/browse`` (admin sign-in, like the other /api/storage routes) and by
plugins through ``ctx.storage`` (permission ``storage.read``).

Allowed roots:
* managed mounts directly under ``mount_root()`` (``/mnt/anvil-mounts/<name>``): every row in the
  ``storage_mounts`` table whose mount point exists, plus any other existing folder there;
* system mounts from :func:`backend.storage.mounts.system_mounts` that exist.

Every requested path is resolved with ``os.path.realpath`` and must be one of the roots or inside
one, so ``..`` and symlinks cannot escape. Nothing is ever created, changed or deleted here.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Query

from backend.storage import mounts

MAX_ENTRIES = 500


class BrowseError(Exception):
    """A browse request that cannot be answered. ``status`` is the HTTP status to report."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _real(path: str | os.PathLike) -> str:
    return os.path.realpath(os.fspath(path))


def _is_within(path: str, root: str) -> bool:
    root = root.rstrip("/") or "/"
    return path == root or path.startswith(root.rstrip("/") + "/")


def _managed_rows() -> dict[str, dict[str, Any]]:
    """storage_mounts rows keyed by real mount point (empty if the table cannot be read)."""
    try:
        rows = mounts.list_rows()
    except Exception:  # noqa: BLE001 - browsing must still work without the table
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        point = str(row.get("mount_point") or "")
        if point:
            out[_real(point)] = row
    return out


def allowed_roots() -> list[dict[str, Any]]:
    """[{name, path, read_only, mounted, managed}] for every share the browser may show."""
    entries = mounts.read_proc_mounts()
    mounted_points = {e["mount_point"] for e in entries if e.get("fstype") != "autofs"}
    mounted_real = {_real(p) for p in mounted_points}
    root = mounts.mount_root()
    rows = _managed_rows()
    found: dict[str, dict[str, Any]] = {}

    def add(path: Path, name: str, read_only: bool, managed: bool) -> None:
        real = _real(path)
        if real in found or not os.path.isdir(real):
            return
        found[real] = {
            "name": name,
            "path": real,
            "read_only": bool(read_only),
            "mounted": real in mounted_real,
            "managed": managed,
            "known_share": real in rows,
        }

    for real, row in rows.items():
        add(Path(real), str(row.get("name") or Path(real).name), bool(row.get("read_only", 1)), True)

    try:
        children = sorted(root.iterdir(), key=lambda p: p.name.lower()) if root.is_dir() else []
    except OSError:
        children = []
    for child in children:
        if child.name.startswith("."):
            continue
        add(child, child.name, True, True)

    for item in mounts.system_mounts(entries):
        point = Path(str(item["mount_point"]))
        add(point, point.name or str(point), bool(item.get("read_only")), False)

    return sorted(found.values(), key=lambda r: (r["name"].lower(), r["path"]))


def _public_root(item: dict[str, Any]) -> dict[str, Any]:
    return {k: item[k] for k in ("name", "path", "read_only", "mounted")}


def _root_for(real: str, roots: list[dict[str, Any]]) -> dict[str, Any] | None:
    best = None
    for root in roots:
        if _is_within(real, root["path"]) and (best is None or len(root["path"]) > len(best["path"])):
            best = root
    return best


def _unmounted_message(name: str) -> str:
    return (f"The share '{name}' is not mounted. Mount it again in Settings → Storage, "
            "then try again.")


def list_roots() -> dict[str, Any]:
    roots = allowed_roots()
    out: dict[str, Any] = {"roots": [_public_root(r) for r in roots]}
    if not roots:
        out["message"] = "No mounted shares were found. Add a NAS share in Settings → Storage."
    return out


def browse(path: str | None) -> dict[str, Any]:
    """List subfolders of *path*; with no path, return the allowed roots."""
    text = str(path or "").strip()
    if not text:
        return list_roots()
    if "\x00" in text:
        raise BrowseError(400, "That path is not valid.")
    if not os.path.isabs(text):
        raise BrowseError(400, "The path must be an absolute folder path.")

    roots = allowed_roots()
    real = _real(text)
    root = _root_for(real, roots)

    if root is None:
        # Is it a managed share that is known but not mounted (so its folder is missing)?
        for point, row in _managed_rows().items():
            lexical = os.path.normpath(text)
            # Only when the path itself is the share: a symlink inside the share that points
            # outside is an escape attempt (403 below), not an unmounted share.
            if lexical == os.path.normpath(point) or (real == point and not os.path.exists(point)):
                raise BrowseError(404, _unmounted_message(str(row.get("name") or Path(point).name)))
        if not os.path.exists(real):
            raise BrowseError(404, "That folder was not found.")
        raise BrowseError(403, "That folder is outside the mounted shares. Only shares added in "
                               "Settings → Storage and existing system mounts can be browsed.")

    if root["known_share"] and not root["mounted"]:
        raise BrowseError(404, _unmounted_message(root["name"]))
    if not os.path.exists(real):
        raise BrowseError(404, "That folder was not found.")
    if not os.path.isdir(real):
        raise BrowseError(400, "That path is not a folder.")

    dirs: list[dict[str, str]] = []
    truncated = False
    try:
        with os.scandir(real) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    if not entry.is_dir():  # follows symlinks; broken links are skipped
                        continue
                except OSError:
                    continue
                target = _real(entry.path)
                if _root_for(target, roots) is None:
                    continue  # symlink pointing outside the shares
                dirs.append({"name": entry.name, "path": os.path.join(real, entry.name)})
    except PermissionError:
        raise BrowseError(403, "Anvil-LLM does not have permission to read that folder.") from None
    except OSError as exc:
        raise BrowseError(404, f"That folder could not be read ({exc.strerror or 'error'}).") from None

    dirs.sort(key=lambda d: (d["name"].lower(), d["name"]))
    if len(dirs) > MAX_ENTRIES:
        dirs = dirs[:MAX_ENTRIES]
        truncated = True

    parent = None if real == root["path"] else os.path.dirname(real)
    return {
        "path": real,
        "name": root["name"] if real == root["path"] else os.path.basename(real),
        "parent": parent,
        "root": root["path"],
        "dirs": dirs,
        "truncated": truncated,
    }


@mounts.router.get("/browse")
def storage_browse(path: str | None = Query(default=None, max_length=4096)) -> dict:
    """v1.6.2d: read-only folder browser for mounted shares (admin sign-in)."""
    try:
        return browse(path)
    except BrowseError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from None
