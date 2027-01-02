"""OAuth callback for MCP server sign-in."""

from __future__ import annotations

import html

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["mcp-oauth"])


def _live_mcp_plugin():
    """The MCP plugin instance created by the plugin loader, not a second import."""
    from backend.plugins.manager import get_manager

    rec = get_manager().records.get("mcp")
    if rec is None or getattr(rec, "state", "") != "running":
        return None
    module = getattr(rec, "_module", None)
    return getattr(module, "_PLUGIN", None) if module is not None else None


def _loaded_oauth_module():
    import sys

    loaded = sys.modules.get("anvil_plugin_mcp.oauth")
    if loaded is not None:
        return loaded
    from backend.builtin_plugins.mcp import oauth

    return oauth


def _page(message: str, ok: bool) -> HTMLResponse:
    safe = html.escape(message, quote=True)
    flag = "true" if ok else "false"
    body = (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>MCP sign-in</title>"
        "<script src=\"/js/mcp-oauth-callback.js\"></script>"
        "</head><body data-ok=\"" + flag + "\">"
        "<p>" + safe + "</p>"
        "<p>You can close this tab.</p>"
        "<p><a href=\"/\">Back to the dashboard</a></p>"
        "</body></html>"
    )
    return HTMLResponse(body)


@router.get("/api/mcp/oauth/callback")
async def mcp_oauth_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    plugin = _live_mcp_plugin()
    oauth = _loaded_oauth_module()
    if plugin is None:
        return _page("MCP tools are not running.", False)
    if error:
        return _page("Sign-in did not finish.", False)
    pending = plugin.pending_oauth.pop(state, None) if state else None
    if not code or pending is None:
        return _page("Sign-in did not finish.", False)
    try:
        payload = await oauth.exchange_code(
            plugin.ctx.http,
            pending["token_endpoint"],
            code=code,
            callback=pending["redirect_uri"],
            verifier=pending["verifier"],
            client_id=pending["client_id"],
            client_secret=pending["client_secret"],
            resource=pending["resource"],
        )
        record = oauth.token_record(payload, pending)
        plugin.tokens.put(pending["server_id"], record)
        cfg = next((item for item in plugin.servers() if item["id"] == pending["server_id"]), None)
        if cfg is not None:
            await plugin.start(cfg)
    except Exception:  # noqa: BLE001
        plugin.ctx.log.warning("MCP OAuth callback failed")
        return _page("Sign-in failed.", False)
    return _page("Signed in. You can close this window.", True)
