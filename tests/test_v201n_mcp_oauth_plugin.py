"""The OAuth callback must use the MCP plugin instance created by the loader."""

from pathlib import Path

from backend.mcp_oauth_routes import _live_mcp_plugin
from backend.plugins.manager import PluginRecord, get_manager


def test_callback_finds_the_loader_plugin_instance():
    folder = Path(__file__).resolve().parents[1] / "backend" / "builtin_plugins" / "mcp"
    manager = get_manager()
    previous = manager.records.get("mcp")
    rec = PluginRecord(id="mcp", folder=folder, source="builtin")
    rec.manifest = {"entry": "backend.py"}
    module = manager._import_entry(rec)
    sentinel = object()
    module._PLUGIN = sentinel
    rec._module = module
    rec.state = "running"
    manager.records["mcp"] = rec
    try:
        assert _live_mcp_plugin() is sentinel
    finally:
        module._PLUGIN = None
        manager._purge_modules(rec.module_prefix)
        if previous is None:
            manager.records.pop("mcp", None)
        else:
            manager.records["mcp"] = previous
