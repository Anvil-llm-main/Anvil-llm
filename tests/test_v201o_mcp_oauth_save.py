"""Saving an OAuth MCP server must succeed, and the redirect URI must follow the proxy."""

import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.builtin_plugins.mcp.oauth import redirect_uri
from backend.main import app
from backend.plugins.manager import get_manager


def test_redirect_uri_uses_forwarded_https_host():
    request = SimpleNamespace(
        headers={
            "x-forwarded-proto": "https, http",
            "x-forwarded-host": "anvil-llm.bennysplex.com, internal",
            "host": "127.0.0.1:7860",
        },
        url=SimpleNamespace(scheme="http", netloc="127.0.0.1:7860"),
        base_url="http://127.0.0.1:7860/",
    )
    assert redirect_uri(request) == "https://anvil-llm.bennysplex.com/api/mcp/oauth/callback"

    forwarded = SimpleNamespace(
        headers={"forwarded": 'for=192.0.2.60;proto=https;host=anvil-llm.bennysplex.com, proto=http;host=internal'},
        url=SimpleNamespace(scheme="http", netloc="127.0.0.1:7860"),
        base_url="http://127.0.0.1:7860/",
    )
    assert redirect_uri(forwarded) == "https://anvil-llm.bennysplex.com/api/mcp/oauth/callback"
    assert redirect_uri(request, "https://anvil.example") == "https://anvil.example/api/mcp/oauth/callback"


def test_save_oauth_server_through_servers_route():
    manager = get_manager()
    manager.discover()
    rec = manager.records["mcp"]
    rec.enabled = True
    asyncio.run(manager._load("mcp"))
    client = TestClient(app)
    server_id = ""
    try:
        created = client.post(
            "/api/plugins/mcp/servers",
            json={
                "name": "Home Assistant",
                "transport": "http",
                "url": "https://ha.example/mcp",
                "auth_type": "oauth",
                "oauth_client_id": "https://anvil.example/",
                "enabled": True,
            },
        )
        assert created.status_code == 200, created.text
        server = created.json()["server"]
        server_id = server["id"]
        assert server["auth_type"] == "oauth"
        assert server["oauth_client_id"] == "https://anvil.example/"
        assert "oauth_client_secret" not in server

        updated = client.post(
            "/api/plugins/mcp/servers",
            json={
                "id": server_id,
                "name": "Home Assistant",
                "transport": "http",
                "url": "https://ha.example/mcp",
                "auth_type": "oauth",
                "oauth_client_id": "https://anvil.example/",
                "enabled": True,
            },
        )
        assert updated.status_code == 200, updated.text

        shown = client.get(
            "/api/plugins/mcp/oauth/redirect",
            headers={
                "X-Forwarded-Proto": "https, http",
                "X-Forwarded-Host": "anvil-llm.bennysplex.com, internal",
            },
        )
        assert shown.status_code == 200, shown.text
        assert shown.json()["redirect_uri"] == "https://anvil-llm.bennysplex.com/api/mcp/oauth/callback"
    finally:
        if server_id:
            client.delete(f"/api/plugins/mcp/servers/{server_id}")
        asyncio.run(manager._unload("mcp"))
