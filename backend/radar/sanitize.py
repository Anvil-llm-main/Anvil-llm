"""One-click GGUF-Radar sanitize (content disarm & reconstruction).

Modelled on GGUF Radar's ``cdr.sanitize_gguf_file`` (MIT, @Root0ne): rebuilds
the GGUF header without flagged chat templates / metadata, keeps only the
first copy of duplicate keys, zero-fills alignment padding, and drops any
bytes after the last tensor. Tensor data is copied byte-for-byte, so model
weights are unchanged. Only ever runs on writable local folders.
"""

from __future__ import annotations

import os
import shutil
import struct
from pathlib import Path
from typing import Any

from backend.radar.engine import (
    TEMPLATE_KEY,
    TEMPLATE_NAMES_KEY,
    ParsedHeader,
    scan_local_file,
)

COPY_CHUNK = 16 * 1024 * 1024
BACKUP_SUFFIX = ".radar-bak"
DISK_HEADROOM = 256 * 1024 * 1024
# Never touch these, regardless of what the mount table says (read-only TrueNAS share).
HARD_READONLY_PREFIXES = tuple(
    p.rstrip("/") for p in os.environ.get("LLM_DASH_READONLY_PATHS", "/mnt/models").split(":") if p.strip()
)
_REQUIRED_PREFIXES = ("tokenizer.ggml.", "general.architecture", "general.alignment")


class SanitizeError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def is_hard_readonly(path: Path) -> bool:
    text = str(path)
    return any(text == prefix or text.startswith(prefix + "/") for prefix in HARD_READONLY_PREFIXES)


def sanitize_block_reason(path: str | Path) -> str:
    """Empty string when ``path`` may be sanitized, otherwise a user-facing reason."""
    from backend.models.scanner import _configured_root_for, _is_readonly_mount, is_folder_writable

    p = Path(path)
    try:
        resolved = p.resolve()
    except OSError:
        return "File could not be resolved."
    if is_hard_readonly(resolved) or is_hard_readonly(p):
        return "Read-only NAS mount — Sanitize only works on writable local folders."
    if not resolved.is_file() or not resolved.name.lower().endswith(".gguf"):
        return "Only .gguf files can be sanitized."
    root = _configured_root_for(resolved)
    if root is None:
        return "File is outside the configured model folders."
    parent = resolved.parent
    if _is_readonly_mount(parent) or not is_folder_writable(parent) or not is_folder_writable(root):
        return "Read-only folder — Sanitize only works on writable local folders."
    return ""


def _keys_to_drop(head: ParsedHeader, findings: list[dict[str, Any]]) -> tuple[set[str], bool]:
    template_flagged = False
    drop: set[str] = set()
    arch = str(head.kv().get("general.architecture") or "")
    for item in findings:
        if not item.get("fixable"):
            continue
        key = str(item.get("key") or "")
        if not key:
            continue
        if key == TEMPLATE_KEY or key.startswith(TEMPLATE_KEY + "."):
            template_flagged = True
            continue
        if item.get("category") == "duplicate_key":
            continue
        if key.startswith(_REQUIRED_PREFIXES) or (arch and key.startswith(arch + ".")):
            continue
        drop.add(key)
    if template_flagged:
        for entry in head.entries:
            if entry.key == TEMPLATE_KEY or entry.key.startswith(TEMPLATE_KEY + ".") or entry.key == TEMPLATE_NAMES_KEY:
                drop.add(entry.key)
    return drop, template_flagged


def build_clean_copy(src: Path, dest: Path, head: ParsedHeader, findings: list[dict[str, Any]]) -> dict[str, Any]:
    if head.version == 1:
        raise SanitizeError("GGUF v1 files cannot be rebuilt safely.")
    if head.expected_eof is None:
        raise SanitizeError("File uses an unknown tensor type, so it cannot be rebuilt safely.")
    drop, template_flagged = _keys_to_drop(head, findings)
    seen: set[str] = set()
    kept = []
    duplicates = 0
    for entry in head.entries:
        if entry.key in seen:
            duplicates += 1
            continue
        seen.add(entry.key)
        if entry.key in drop:
            continue
        kept.append(entry)
    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", head.version, len(head.tensors), len(kept))
    for entry in kept:
        header += head.raw[entry.start : entry.end]
    for tensor in head.tensors:
        header += head.raw[tensor.start : tensor.end]
    align = head.alignment
    pad = (align - len(header) % align) % align
    header += b"\x00" * pad
    data_len = head.expected_eof - head.data_start
    with open(src, "rb") as fin, open(dest, "wb") as fout:
        fout.write(header)
        fin.seek(head.data_start)
        remaining = data_len
        while remaining > 0:
            chunk = fin.read(min(COPY_CHUNK, remaining))
            if not chunk:
                raise SanitizeError("Tensor data is cut off by the end of the file.")
            fout.write(chunk)
            remaining -= len(chunk)
        fout.flush()
        os.fsync(fout.fileno())
    return {
        "removed_keys": sorted(drop),
        "template_action": "stripped" if template_flagged else "preserved",
        "duplicate_keys_removed": duplicates,
        "overlay_bytes_removed": max(0, src.stat().st_size - head.expected_eof),
        "weights_bytes_copied": data_len,
    }


def sanitize_file(path: str | Path, *, keep_backup: bool = True) -> dict[str, Any]:
    reason = sanitize_block_reason(path)
    if reason:
        raise SanitizeError(reason, status=403)
    src = Path(path).resolve()
    before, head = scan_local_file(src)
    if before.verdict == "CLEAN":
        return {"ok": True, "changed": False, "before": before.to_dict(), "after": before.to_dict(), "message": "Already CLEAN — nothing to sanitize."}
    if head is None:
        raise SanitizeError("The GGUF header is corrupt, so a clean copy cannot be rebuilt.")
    findings = before.to_dict()["findings"]
    free = shutil.disk_usage(src.parent).free
    needed = (head.expected_eof or src.stat().st_size) + DISK_HEADROOM
    if free < needed:
        raise SanitizeError("Not enough free disk space to write a clean copy.", status=507)
    tmp = src.with_name(f".{src.name}.radar-clean.part")
    backup = src.with_name(src.name + BACKUP_SUFFIX)
    if backup.exists():
        backup = src.with_name(f"{src.name}.{int(os.path.getmtime(src))}{BACKUP_SUFFIX}")
    try:
        details = build_clean_copy(src, tmp, head, findings)
        check, _ = scan_local_file(tmp)
        st = src.stat()
        os.replace(src, backup)
        os.replace(tmp, src)
        try:
            os.chmod(src, st.st_mode & 0o7777)
        except OSError:
            pass
        if not keep_backup:
            backup.unlink(missing_ok=True)
    except SanitizeError:
        tmp.unlink(missing_ok=True)
        raise
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        if backup.exists() and not src.exists():
            os.replace(backup, src)
        raise SanitizeError(f"Sanitize failed: {exc}", status=500) from exc
    after, _ = scan_local_file(src)
    return {
        "ok": True,
        "changed": True,
        "before": before.to_dict(),
        "after": after.to_dict(),
        "clean_check": check.verdict,
        "backup_path": str(backup) if keep_backup else "",
        **details,
        "message": f"Sanitized — re-scan verdict {after.verdict}.",
    }
