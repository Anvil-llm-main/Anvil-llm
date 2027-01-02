"""Disabled MCP tools stay off the model catalog, and OAuth callback errors are specific."""

import asyncio

from fastapi.testclient import TestClient

from backend.main import app
from backend.plugins import tools as plugin_tools
from backend.plugins.manager import get_manager


def _load_mcp():
    manager = get_manager()
    manager.discover()
    rec = manager.records["mcp"]
    rec.enabled = True
    asyncio.run(manager._load("mcp"))
    return manager, rec


def test_disabled_mcp_tool_is_not_registered():
    manager, rec = _load_mcp()
    plugin = rec._module._PLUGIN

    class Conn:
        def __init__(self):
            self.cfg = {
                "id": "ha1",
                "name": "Home Assistant",
                "slug": "ha",
                "trusted": True,
                "disabled_tools": ["secret_tool"],
            }
            self.tools = [
                {"name": "light_on", "description": "Turn on"},
                {"name": "secret_tool", "description": "Hidden"},
            ]
            self.registered = []

        async def call_tool(self, name, arguments):
            return {"name": name}

    conn = Conn()
    try:
        plugin.register(conn)
        names = [tool.name for tool in plugin_tools.all_tools() if tool.plugin_id == "mcp"]
        assert any(name.endswith("light_on") or "light_on" in name for name in names)
        assert not any("secret_tool" in name for name in names)
        refused = asyncio.run(rec._module.Connection.call_tool(conn, "secret_tool", {}))
        assert "disabled" in refused["error"]
    finally:
        plugin.unregister(conn)
        asyncio.run(manager._unload("mcp"))


def test_oauth_callback_messages_are_specific():
    manager, _rec = _load_mcp()
    client = TestClient(app)
    try:
        missing = client.get("/api/mcp/oauth/callback")
        assert missing.status_code == 200
        assert "missing code and state" in missing.text
        assert "Sign-in did not finish." not in missing.text

        provider = client.get(
            "/api/mcp/oauth/callback",
            params={"error": "access_denied", "error_description": "<bad>"},
        )
        assert "access_denied" in provider.text
        assert "&lt;bad&gt;" in provider.text
        assert "<bad>" not in provider.text

        unknown = client.get("/api/mcp/oauth/callback", params={"code": "abc", "state": "expired"})
        assert "unknown or expired" in unknown.text
    finally:
        asyncio.run(manager._unload("mcp"))
