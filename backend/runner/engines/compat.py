"""Which engines can run a library model. Uncertain matches are labelled, not guessed as yes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

STRATA_FAMILIES = (
    "qwen4", "qwen3.8-flash", "qwen3.6-35b", "qwen3.6", "hy4", "inkling", "ling-3", "ling3",
    "nemochonk", "ornith",
)
QENGINE_FAMILIES = (
    "qwen4", "inkling", "qwen3.8-27b", "qwen3.8-flash", "gpt-oss-120", "glm-5.3", "deepseek-v4",
    "mistral 5 nano", "muse glimmer",
)


def _text(model: dict[str, Any]) -> str:
    return " ".join(
        str(model.get(key) or "")
        for key in ("name", "filename", "architecture", "path")
    ).lower()


def _follow(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def _is_qengine_checkpoint(path: Path) -> bool:
    folder = path if path.is_dir() else path.parent
    folder = _follow(folder)
    if not folder.is_dir():
        return False
    names = {p.name.lower() for p in folder.iterdir()} if folder.is_dir() else set()
    if "config.json" in names and any(n.endswith(".safetensors") for n in names):
        return True
    return "base.safetensors" in names


def engines_for_model(model: dict[str, Any]) -> dict[str, Any]:
    path = Path(str(model.get("path") or ""))
    suffix = path.suffix.lower()
    text = _text(model)
    engines = ["llama.cpp"]
    notes: list[str] = []
    uncertain: list[str] = []

    if suffix == ".basalt" or str(model.get("engine") or "") == "basalt":
        return {"engines": ["basalt"], "uncertain": [], "notes": ["Basalt pack"]}

    if suffix == ".gguf" or suffix == ".strata" or path.is_dir():
        family_hit = next((fam for fam in STRATA_FAMILIES if fam in text), "")
        if family_hit or suffix == ".strata":
            engines.append("strata")
            if "abliterat" in text or "custom" in text:
                notes.append("Custom or abliterated GGUF of a Strata family: import through Strata.")
        elif int(model.get("expert_count") or 0) > 1:
            uncertain.append("strata")
            notes.append("MoE GGUF: Strata compatibility is uncertain until import is planned.")

    qe_hit = next((fam for fam in QENGINE_FAMILIES if fam in text), "")
    checkpoint = False
    try:
        checkpoint = _is_qengine_checkpoint(path)
    except OSError:
        checkpoint = False
    if checkpoint:
        engines.append("qengine")
    elif qe_hit:
        if "deepseek-v4" in text and suffix == ".gguf":
            engines.append("qengine")
        else:
            uncertain.append("qengine")
            notes.append("QEngine usually needs its own checkpoint folder, not this GGUF.")

    # Follow a symlink so NAS / linked libraries still tag correctly.
    if path.is_symlink():
        target = _follow(path)
        if target != path:
            notes.append(f"symlink -> {target}")

    return {
        "engines": list(dict.fromkeys(engines)),
        "uncertain": list(dict.fromkeys(uncertain)),
        "notes": notes,
    }


def annotate_model(model: dict[str, Any]) -> dict[str, Any]:
    info = engines_for_model(model)
    model["engines"] = info["engines"]
    model["engines_uncertain"] = info["uncertain"]
    model["engine_notes"] = info["notes"]
    return model
