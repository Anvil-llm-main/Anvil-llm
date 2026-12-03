"""Anvil-LLM + llama.cpp core update endpoints."""

from backend.updater.core import router
from backend.updater import anvil  # noqa: F401  (registers v1.5.2 routes on the same router)

__all__ = ["router", "anvil"]
