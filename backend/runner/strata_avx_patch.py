"""Patch Strata's AVX2 MXFP4 lookup table so it is not initialised at load time.

``engine/src/quant/x86/dot_avx2.cpp`` is built with AVX2. A namespace-scope
``k_mxfp4_e8m0_half`` runs that initialiser before main, which crashes CPUs
that have AVX but not AVX2. The table becomes a function-local static, filled
on first use. The file is changed only when that global is present.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("anvil-llm.strata")

BACKUP_SUFFIX = ".anvil-avx-lut.bak"
GLOBAL_RE = re.compile(
    r"inline\s+const\s+Mxfp4E8m0Lut\s+k_mxfp4_e8m0_half\s*;",
)
LogFn = Callable[[str], None]


def _say(message: str, job_log: LogFn | None) -> None:
    if job_log:
        job_log(message)
    else:
        log.info(message)


def find_dot_files(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    found: list[Path] = []
    for path in base.rglob("dot_avx2.cpp"):
        if path.is_file() and not path.name.endswith(BACKUP_SUFFIX):
            found.append(path)
    return found


def patch_text(text: str) -> str | None:
    """Return patched source, or None when the global initialiser is absent."""
    if "k_mxfp4_e8m0_half()" in text and not GLOBAL_RE.search(text):
        return None
    if not GLOBAL_RE.search(text):
        return None
    updated = GLOBAL_RE.sub(
        "inline const Mxfp4E8m0Lut& k_mxfp4_e8m0_half() {\n"
        " static const Mxfp4E8m0Lut table;\n"
        " return table;\n"
        "}",
        text,
        count=1,
    )
    updated = updated.replace("k_mxfp4_e8m0_half.v", "k_mxfp4_e8m0_half().v")
    if GLOBAL_RE.search(updated) or "k_mxfp4_e8m0_half.v" in updated:
        return None
    return updated


def patch_file(path: Path, job_log: LogFn | None = None) -> str:
    """Patch one dot_avx2.cpp. Returns patched, already, skipped, or missing."""
    if not path.is_file():
        return "missing"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        _say(f"Strata AVX2 lookup patch skipped: could not read {path}: {exc}", job_log)
        return "skipped"
    if "inline const Mxfp4E8m0Lut& k_mxfp4_e8m0_half()" in text and not GLOBAL_RE.search(text):
        return "already"
    patched = patch_text(text)
    if patched is None:
        _say(
            f"Strata AVX2 lookup patch skipped: {path} does not contain the load-time k_mxfp4_e8m0_half table.",
            job_log,
        )
        return "skipped"
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    try:
        if not backup.is_file():
            backup.write_text(text, encoding="utf-8")
        path.write_text(patched, encoding="utf-8")
    except OSError as exc:
        _say(f"Strata AVX2 lookup patch failed for {path}: {exc}", job_log)
        return "skipped"
    _say(f"Patched Strata AVX2 lookup table in {path} so it is not initialised at load time.", job_log)
    return "patched"


def apply_to_tree(base: Path, job_log: LogFn | None = None) -> dict[str, Any]:
    summary = {"patched": 0, "already": 0, "skipped": 0, "missing": 0}
    try:
        files = find_dot_files(base)
    except OSError as exc:
        _say(f"Could not search for Strata dot_avx2.cpp under {base}: {exc}", job_log)
        return summary
    if not files:
        _say(f"Strata AVX2 lookup patch skipped: no dot_avx2.cpp under {base}.", job_log)
        return summary
    for path in files:
        status = patch_file(path, job_log)
        summary[status] = int(summary.get(status) or 0) + 1
    return summary
