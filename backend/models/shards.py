"""Split (sharded) GGUF helpers: marketplace grouping, library folding, start/delete checks.

llama.cpp can load a set such as ``Qwen3-...-00001-of-00003.gguf`` when every part
sits in the same folder and the server is given part 1. Later parts also start
with the GGUF magic, but only part 1 carries the full metadata header.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

SPLIT_RE = re.compile(r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def parse_split(path: str | Path) -> dict[str, Any] | None:
    """Parse a ``*-NNNNN-of-MMMMM.gguf`` name. ``path`` may be a basename or a relative path."""
    text = str(path or "").replace("\\", "/").strip().lstrip("/")
    if not text:
        return None
    name = Path(text).name
    match = SPLIT_RE.fullmatch(name)
    if not match:
        return None
    index = int(match.group("index"))
    total = int(match.group("total"))
    if index < 1 or total < 2 or index > total:
        return None
    prefix = match.group("prefix")
    dirname = str(Path(text).parent).replace("\\", "/")
    if dirname in {".", ""}:
        dirname = ""
    return {
        "index": index,
        "total": total,
        "prefix": prefix,
        "dirname": dirname,
        "name": name,
        "rel_path": text,
        "group_key": (dirname.lower(), prefix.lower(), total),
        "display_name": prefix,
        "display_basename": f"{prefix}.gguf",
    }


def part_name(prefix: str, index: int, total: int) -> str:
    return f"{prefix}-{int(index):05d}-of-{int(total):05d}.gguf"


def part_rel_path(dirname: str, prefix: str, index: int, total: int) -> str:
    name = part_name(prefix, index, total)
    return f"{dirname}/{name}" if dirname else name


def expected_rel_paths(info: dict[str, Any]) -> list[str]:
    total = int(info["total"])
    return [part_rel_path(info.get("dirname") or "", info["prefix"], index, total) for index in range(1, total + 1)]


def inspect_set(path: str | Path) -> dict[str, Any] | None:
    """Describe the local split set that ``path`` belongs to, or None if it is a single file."""
    target = Path(str(path))
    info = parse_split(target.name)
    if not info:
        return None
    folder = target.parent
    present: dict[int, Path] = {}
    missing: list[int] = []
    total_size = 0
    for index in range(1, info["total"] + 1):
        candidate = folder / part_name(info["prefix"], index, info["total"])
        if candidate.is_file():
            present[index] = candidate
            try:
                total_size += candidate.stat().st_size
            except OSError:
                pass
        else:
            missing.append(index)
    first = present.get(1)
    primary = first or (present[min(present)] if present else target)
    if not missing:
        warning = ""
    elif len(missing) == 1:
        warning = f"Missing part {missing[0]} of {info['total']}"
    else:
        listed = ", ".join(str(index) for index in missing)
        warning = f"Missing parts {listed} of {info['total']}"
    return {
        **info,
        "folder": folder,
        "present": present,
        "missing": missing,
        "total_size": total_size,
        "complete": not missing,
        "first_path": first,
        "primary_path": primary,
        "warning": warning,
    }


def missing_parts_message(path: str | Path | None) -> str | None:
    """Clear error if ``path`` is a split GGUF with missing parts; otherwise None."""
    if not path:
        return None
    info = inspect_set(path)
    if not info or not info["missing"]:
        return None
    missing = info["missing"]
    total = info["total"]
    if len(missing) == 1:
        which = f"part {missing[0]} of {total}"
    else:
        which = f"parts {', '.join(str(index) for index in missing)} of {total}"
    return (
        f"This model is incomplete ({info['warning'] or which}). "
        f"Put every part in the same folder as {part_name(info['prefix'], 1, total)} "
        "before starting a server."
    )


def local_parts_to_delete(path: str | Path) -> list[Path]:
    """Every present shard to remove when the user deletes this library entry."""
    info = inspect_set(path)
    if not info:
        return [Path(str(path))]
    return [info["present"][index] for index in sorted(info["present"])] or [Path(str(path))]


def local_parts_to_copy(path: str | Path) -> list[Path]:
    """Present shards (and only those) for Copy to Local."""
    info = inspect_set(path)
    if not info:
        return [Path(str(path))]
    return [info["present"][index] for index in sorted(info["present"])] or [Path(str(path))]


def select_library_paths(paths: list[Path]) -> list[Path]:
    """One path per split set (part 1, or the lowest present part if part 1 is missing)."""
    chosen: list[Path] = []
    groups: dict[tuple[str, str, int], dict[int, Path]] = {}
    order: list[tuple[str, str, int]] = []
    for path in paths:
        parsed = parse_split(path.name)
        if not parsed:
            chosen.append(path)
            continue
        try:
            folder = str(path.parent.resolve())
        except OSError:
            folder = str(path.parent)
        key = (folder, parsed["prefix"].lower(), parsed["total"])
        if key not in groups:
            groups[key] = {}
            order.append(key)
        groups[key][parsed["index"]] = path
    for key in order:
        members = groups[key]
        chosen.append(members.get(1) or members[min(members)])
    return chosen


def apply_split_annotation(item: dict[str, Any]) -> dict[str, Any]:
    """Fold size, name and missing-part warnings onto a library model dict."""
    path = Path(str(item.get("path") or ""))
    info = inspect_set(path)
    if not info:
        return item
    from backend.models.scanner import model_id_for, size_human

    part1 = info["folder"] / part_name(info["prefix"], 1, info["total"])
    try:
        item["id"] = model_id_for(part1)
    except OSError:
        pass
    primary = info["primary_path"]
    try:
        item["path"] = str(primary.resolve())
    except OSError:
        item["path"] = str(primary)
    item["name"] = info["display_name"]
    item["filename"] = primary.name
    item["size_bytes"] = int(info["total_size"])
    item["size_human"] = size_human(int(info["total_size"]))
    item["is_split"] = True
    item["part_count"] = info["total"]
    item["parts_present"] = len(info["present"])
    item["missing_parts"] = list(info["missing"])
    item["split_complete"] = bool(info["complete"])
    item["split_warning"] = info["warning"]
    item["parts_label"] = f"{info['total']} parts"
    item["split_parts"] = [
        {
            "index": index,
            "filename": part_name(info["prefix"], index, info["total"]),
            "path": str(info["present"][index]) if index in info["present"] else "",
            "present": index in info["present"],
        }
        for index in range(1, info["total"] + 1)
    ]
    return item


def group_marketplace_files(
    files: list[dict[str, Any]],
    *,
    budget: dict[str, Any] | None = None,
    fit_fn: Any = None,
) -> list[dict[str, Any]]:
    """Collapse split GGUF rows into one entry per set. Single files are unchanged."""
    from backend.models.scanner import size_human

    groups: dict[tuple[str, str, int], dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    group_order: list[tuple[str, str, int]] = []
    for item in files:
        parsed = parse_split(str(item.get("filename") or item.get("basename") or ""))
        if not parsed:
            passthrough.append(item)
            continue
        key = parsed["group_key"]
        if key not in groups:
            groups[key] = {"info": parsed, "members": {}}
            group_order.append(key)
        groups[key]["members"][parsed["index"]] = item

    result: list[dict[str, Any]] = []
    for key in group_order:
        group = groups[key]
        info = group["info"]
        members: dict[int, dict[str, Any]] = group["members"]
        parts: list[dict[str, Any]] = []
        total_size = 0
        for index in range(1, info["total"] + 1):
            rel = part_rel_path(info["dirname"], info["prefix"], index, info["total"])
            member = members.get(index)
            size = int((member or {}).get("size_bytes") or 0)
            total_size += size
            parts.append(
                {
                    "index": index,
                    "filename": str((member or {}).get("filename") or rel),
                    "basename": Path(str((member or {}).get("filename") or rel)).name,
                    "size_bytes": size,
                    "size_human": size_human(size) if size else "",
                    "download_url": str((member or {}).get("download_url") or ""),
                    "present": member is not None,
                }
            )
        first = members.get(1) or members[min(members)]
        set_filename = part_rel_path(info["dirname"], info["prefix"], 1, info["total"])
        entry = {
            **{field: value for field, value in first.items() if field not in {"size_bytes", "size_human", "fit", "fit_kind"}},
            "filename": set_filename,
            "basename": info["display_basename"],
            "size_bytes": total_size,
            "size_human": size_human(total_size),
            "quant": first.get("quant") or "",
            "download_url": str((members.get(1) or first).get("download_url") or ""),
            "is_split": True,
            "part_count": info["total"],
            "parts_label": f"{info['total']} parts",
            "parts": parts,
        }
        if fit_fn is not None:
            fit = fit_fn(total_size, budget)
            entry["fit"] = fit["label"]
            entry["fit_kind"] = fit["kind"]
        result.append(entry)
    result.extend(passthrough)
    result.sort(key=lambda item: (item.get("size_bytes") or 10**18, item.get("filename") or ""))
    return result
