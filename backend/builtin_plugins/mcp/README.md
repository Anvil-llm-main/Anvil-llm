# MCP tools (built-in plugin)

Connects Anvil-LLM to MCP servers and offers their tools to your models.

- **URL servers:** Streamable HTTP (current MCP) or the older HTTP + SSE transport. "Auto" tries
  Streamable HTTP first. Headers (for example `Authorization: Bearer YOUR_TOKEN`) are stored on the
  Anvil machine and never shown again in the browser.
- **Local servers (stdio):** a program that runs on the Anvil-LLM machine, for example
  `npx -y @modelcontextprotocol/server-filesystem /path/to/folder`. It runs as Anvil's user account.
- Tools appear as `mcp.<server>__<tool>` (models see `mcp__<server>__<tool>`). They are used on
  `/v1/chat/completions` according to Settings > Plugins > Plugin tools. Tools the server does not
  mark as read-only need approval unless you tick "Let this server's tools run without approval".

Settings: tool call timeout, connect timeout, notify on disconnect.

Permissions: `tools` (offer tools to models), `network` (reach URL servers), `subprocess`
(start local stdio servers), `notify` (disconnect notices).
