"""OAuth callback for MCP server sign-in."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["mcp-oauth"])

_CLOSE_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>MCP sign-in</title></head>
<body>
<p>{message}</p>
<script>
if (window.opener) window.opener.postMessage({ source: "anvil-mcp-oauth", ok: {ok} }, window.location.origin);
window.close();
</script>
</body></html>
"""


@router.get("/api/mcp/oauth/callback")
async def mcp_oauth_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    from backend.builtin_plugins.mcp import backend as mcp_backend
    from backend.builtin_plugins.mcp import oauth

    plugin = mcp_backend._PLUGIN
    if plugin is None:
        return HTMLResponse(_CLOSE_PAGE.format(message="MCP tools are not running.", ok="false"), status_code=503)
    pending = plugin.pending_oauth.pop(state, None) if state else None
    if error or not code or pending is None:
        return HTMLResponse(_CLOSE_PAGE.format(message="Sign-in did not finish.", ok="false"), status_code=400)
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
        return HTMLResponse(_CLOSE_PAGE.format(message="Sign-in failed.", ok="false"), status_code=400)
    return HTMLResponse(_CLOSE_PAGE.format(message="Signed in. You can close this window.", ok="true"))
