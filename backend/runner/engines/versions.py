"""Keep the current engine version and one previous version for rollback."""

from __future__ import annotations

import shutil
from pathlib import Path

from backend.runner.engines import install


def read_marker(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def write_marker(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def keep_current_and_previous(versions: Path, current: str, previous: str) -> None:
    if not versions.is_dir():
        return
    keep = {name for name in (current, previous) if name}
    for child in list(versions.iterdir()):
        if child.name.startswith("."):
            install.wipe(child)
            continue
        if child.name not in keep:
            install.wipe(child)


def activate_dir(staging: Path, final: Path) -> None:
    """Move a verified staging folder into place without touching other versions first."""
    final.parent.mkdir(parents=True, exist_ok=True)
    backup = final.with_name(final.name + ".replacing")
    if backup.exists():
        install.wipe(backup)
    if final.exists():
        final.rename(backup)
    try:
        staging.rename(final)
    except OSError:
        if backup.exists() and not final.exists():
            backup.rename(final)
        raise
    if backup.exists():
        install.wipe(backup)


def copy_tree(src: Path, dest: Path) -> None:
    if dest.exists():
        install.wipe(dest)
    shutil.copytree(src, dest, symlinks=True)
