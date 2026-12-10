"""Anvil-LLM plugin system (v1.6.0): loader, signatures, ctx API, catalogue and management API.

Spec: plugin_spec.md (kept with the Anvil-LLM docs). Plugins only ever use the ``ctx`` object.
"""

from backend.plugins.manager import emit, get_manager, is_public_plugin_path  # noqa: F401
