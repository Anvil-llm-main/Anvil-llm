"""Selectable inference engines: llama.cpp, Basalt, Strata, QEngine."""

from backend.runner.engines.compat import engines_for_model
from backend.runner.engines.registry import ENGINES, adapter_for, normalize_engine

__all__ = ["ENGINES", "adapter_for", "normalize_engine", "engines_for_model"]
