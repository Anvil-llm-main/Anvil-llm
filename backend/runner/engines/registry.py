"""Engine names and adapter lookup."""

from __future__ import annotations

from typing import Any

ENGINES = ("llama.cpp", "basalt", "strata", "qengine")


def normalize_engine(value: Any) -> str:
    text = str(value or "llama.cpp").strip().lower()
    if text in {"", "llama", "llama.cpp", "llamacpp"}:
        return "llama.cpp"
    if text in {"basalt", "strata", "qengine"}:
        return text
    raise ValueError("engine must be llama.cpp, basalt, strata or qengine.")


def adapter_for(engine: str):
    name = normalize_engine(engine)
    if name == "strata":
        from backend.runner import strata

        return strata
    if name == "qengine":
        from backend.runner import qengine

        return qengine
    if name == "basalt":
        from backend.runner import basalt

        return basalt
    return None
