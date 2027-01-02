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


def _short_reason(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    lowered = text.lower()
    for marker in ("access_token", "refresh_token", "client_secret", "code_verifier"):
        if marker in lowered:
            return "The token endpoint rejected the sign-in."
    return text[:180] or type(exc).__name__


@router.get("/api/mcp/oauth/callback")
async def mcp_oauth_callback(
    request: Request,
    code: str = "",
    state: str = "",
    error: str = "",
    error_description: str = "",
):
    plugin = _live_mcp_plugin()
    oauth = _loaded_oauth_module()
    if plugin is None:
        return _page("MCP tools are not running.", False)
    if error:
        detail = error if not error_description else f"{error}: {error_description}"
        return _page(f"The sign-in provider returned an error. {detail}", False)
    if not code or not state:
        missing = " and ".join(name for name, value in (("code", code), ("state", state)) if not value)
        return _page(f"Sign-in did not finish because the callback was missing {missing}.", False)
    pending = plugin.pending_oauth.pop(state, None)
    if pending is None:
        return _page("Sign-in did not finish because the state is unknown or expired.", False)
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
    except Exception as exc:  # noqa: BLE001
        reason = _short_reason(exc)
        plugin.ctx.log.warning("MCP OAuth callback failed: %s", reason)
        return _page(f"Token exchange failed. {reason}", False)
    return _page("Signed in. You can close this window.", True)
