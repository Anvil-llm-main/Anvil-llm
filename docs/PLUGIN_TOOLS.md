# Plugin tool API (v1.6.2m)

The wider plugin notes are in `docs/plugin_spec.md`. This note is the core contract the
`programmatic_tools` plugin needs. It extends plugin spec section 5.7.

## `await ctx.tools()`

Lists every tool registered by enabled plugins, including the caller. No permission
is required. Order is sorted by the namespaced name.

```python
[{"name": "web_search.search_web", "plugin": "web_search", "description": str,
  "parameters": {...}, "read_only": bool, "version": "1.2.0"}, ...]
```

`name` is the namespaced form (`plugin.tool`). Models still see `plugin__tool`.

## `await ctx.call_tool(name, args)`

Runs the tool through the same dispatcher as `/v1` tool calling:

- accepts the namespaced name or the `plugin__tool` name models see
- `read_only=False` tools still need Settings → Plugins → "Allow tools that change things"
- unknown name raises `backend.plugins.tools.ToolNotFound`
- bad arguments raise `ToolValidation`; the message lists the tool's current parameter
  names, types and defaults
- a handler error raises `ToolFailed` with the tool's error text

No extra permission. An optional `caller_plugin` is logged (the plugin id only, never the arguments).

## `tools_changed`

```python
{"added": ["plugin.tool"], "removed": [...], "changed": [...]}
```

Fired when tools are registered or removed: plugin install, update, enable, disable,
uninstall and reload, and when a running plugin replaces a tool. Handlers use `ctx.on`.

## Live updates

`ctx.update_tool(name, description=..., parameters=..., read_only=..., fn=...)` replaces
a tool this plugin already registered. Registering the same name again does the same.
Both emit `tools_changed` with that name in `changed`.

## `await ctx.chat(..., second_slot=False)`

Needs `chat`. `second_slot=True` asks Anvil to run this chat on the reserved second slot of the answering llama.cpp server. If that server has no working second slot (feature off, another engine, or a build without the flags), the chat runs as a normal chat and does not raise. A prompt that leaves no room in the second slot fails with error type `second_slot_prompt_too_large`. If another plugin is already using the second slot, this call waits.

`time_context=False` skips the current-local-time line for this call. `timezone="Area/City"` sets the IANA zone used for that line. The same controls on `/v1/chat/completions` and the dashboard chat route are the request fields `anvil_time_context` and `anvil_timezone`. If the messages already contain a `Current local time:` line, Anvil does not add another.

## `await ctx.second_slot(model="default")`

Needs `chat`. Read-only. Uses the same server `ctx.chat()` would use for that model.

```python
{"available": bool, "size": int, "server_id": str, "reason": str}
```

When a working second slot is running, `available` is True and `size` is the slot size in tokens. Otherwise `available` is False, `size` is 0, and `reason` is `"no second slot"`. This is not an error.

## `before_chat`

```python
ctx.on("before_chat", handler)
```

`handler` receives `{"messages": [...]}` just before Anvil sends a chat to llama-server
(the dashboard's per-server chat route and `/v1/chat/completions`, including tool rounds).
Return a new list of messages, or `{"messages": [...]}`, to replace them (for example a
compacted history). Return nothing to leave the messages as they are. If the handler
raises or takes longer than the plugin chat command limit (Settings → Servers & API,
default 45 seconds, range 5 to 900), Anvil logs a warning and sends the messages it
already had. The hook runs for enabled plugins only and does not need a proxy port or
an API key.

## `request_finished`

When a `/v1` chat actually ran plugin tools, the payload may include
`tools_used: ["plugin.tool", ...]`. Chats that did not call a tool do not emit it.
