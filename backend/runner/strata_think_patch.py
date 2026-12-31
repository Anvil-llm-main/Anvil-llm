"""Apply Anvil's tested Strata think-tag parser fix to an installed control package.

The patched ``serve/frontend.py`` ships inside Anvil. The live file is replaced
only when its MD5 matches a known tested original. Unknown files are left alone.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("anvil-llm.strata")

ORIGINAL_MD5 = "91159cb003227e4ef2dc1e05e93a82ea"
PATCHED_MD5 = "ffb64902a18d0b0596e45be87135ad4e"
BACKUP_SUFFIX = ".anvil-think-tag.bak"
PAYLOAD = Path(__file__).resolve().parents[1] / "vendor" / "strata" / "frontend_v0.2.42_patched.py"

LogFn = Callable[[str], None]


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def payload_bytes() -> bytes:
    data = PAYLOAD.read_bytes()
    got = hashlib.md5(data).hexdigest()
    if got != PATCHED_MD5:
        raise RuntimeError(f"Shipped Strata think-tag patch is corrupt (md5 {got}).")
    return data


def find_frontend_files(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    found: list[Path] = []
    for path in base.rglob("frontend.py"):
        if path.parent.name != "serve" or not path.is_file():
            continue
        if path.name.endswith(BACKUP_SUFFIX) or path.name.endswith(".bak"):
            continue
        found.append(path)
    return found


def _say(message: str, job_log: LogFn | None) -> None:
    if job_log:
        job_log(message)
    else:
        log.info(message)


def patch_file(path: Path, job_log: LogFn | None = None) -> str:
    """Patch one ``serve/frontend.py``. Returns patched, already, skipped, or missing."""
    if not path.is_file():
        return "missing"
    try:
        current = file_md5(path)
    except OSError as exc:
        _say(f"Could not read Strata frontend.py at {path}: {exc}", job_log)
        return "skipped"
    if current == PATCHED_MD5:
        return "already"
    if current != ORIGINAL_MD5:
        _say(
            f"Strata think-tag patch skipped: {path} md5 {current} is not the tested original "
            f"({ORIGINAL_MD5}) or the patched file ({PATCHED_MD5}).",
            job_log,
        )
        return "skipped"
    try:
        patched = payload_bytes()
    except (OSError, RuntimeError) as exc:
        _say(f"Strata think-tag patch skipped: {exc}", job_log)
        return "skipped"
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    try:
        if not backup.is_file():
            backup.write_bytes(path.read_bytes())
        path.write_bytes(patched)
        result = file_md5(path)
    except OSError as exc:
        _say(f"Strata think-tag patch failed for {path}: {exc}", job_log)
        return "skipped"
    if result != PATCHED_MD5:
        try:
            if backup.is_file():
                path.write_bytes(backup.read_bytes())
        except OSError:
            pass
        _say(
            f"Strata think-tag patch wrote {path} but md5 {result} did not match {PATCHED_MD5}; restored the original.",
            job_log,
        )
        return "skipped"
    _say(f"Applied Strata think-tag parser fix to {path}.", job_log)
    return "patched"


def apply_to_tree(base: Path, job_log: LogFn | None = None) -> dict[str, Any]:
    """Patch every ``serve/frontend.py`` under ``base``. Never raises."""
    summary = {"patched": 0, "already": 0, "skipped": 0, "missing": 0, "files": []}
    try:
        files = find_frontend_files(base)
    except OSError as exc:
        _say(f"Could not search for Strata frontend.py under {base}: {exc}", job_log)
        return summary
    if not files:
        return summary
    for path in files:
        status = patch_file(path, job_log)
        summary[status] = int(summary.get(status) or 0) + 1
        summary["files"].append({"path": str(path), "status": status})
    return summary


def apply_installed(job_log: LogFn | None = None) -> dict[str, Any]:
    from backend.runner.strata import root

    return apply_to_tree(root(), job_log)
