"""Anvil-LLM + llama.cpp core update endpoints."""

from backend.updater.core import router
from backend.updater import anvil  # noqa: F401  (registers v1.5.2 routes on the same router)
from backend.updater import radar  # noqa: F401  (v1.5.3a GGUF-Radar updater routes)
from backend.updater import engines as engine_updates  # noqa: F401

__all__ = ["router", "anvil", "radar"]
