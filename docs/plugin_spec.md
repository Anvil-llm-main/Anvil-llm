# Anvil-LLM plugin notes (1.6.0 through 2.0)

`docs/PLUGIN_TOOLS.md` is the tool contract. This note lists the rest of the surface a plugin may rely on from 1.6.0 through 2.0. It does not include secrets or licence internals.

## Context methods already in use

- `ctx.log`, `ctx.kv`
- `ctx.servers`, server start and stop when the plugin has `servers.control`
- `ctx.chat`, including `second_slot`
- `ctx.tools()` and `ctx.call_tool(name, args)` (v1.6.2m)
- `ctx.on("tools_changed", handler)`

No new plugin hook or ctx method was added in v2.0.

## HTTP a plugin may call

These are dashboard endpoints, not new plugin hooks.

| Endpoint | Since | What it returns |
| --- | --- | --- |
| `GET /api/servers/config` | 1.5 | Saved server cards, in list order |
| `PUT /api/servers/config/order` | 2.0 | Saves card order from `{ "ids": [...] }` |
| `GET /api/servers/defaults` | 2.0 | Includes `llama_test_builds` when extra llama.cpp test binaries exist |
| `GET /api/kv-cache` | 2.0 | Settings plus `servers`: per-server `state`, `at`, `bytes` |
| `GET /api/engines/strata/prepared` | 2.0 | Prepared Strata packs and disk size |
| `DELETE /api/engines/strata/prepared/{key}` | 2.0 | Deletes a pack; 409 if a running server uses it |
| `GET /api/marketplace/downloads` | 1.5 | Download jobs, including `paused` |
| `POST /api/marketplace/downloads/{id}/pause` | 2.0 | Pauses and keeps the partial file |
| `POST /api/marketplace/downloads/{id}/resume` | 2.0 | Resumes with Range, or restarts if Range is unavailable |

## Events

`tools_changed` remains the tool-list event. v2.0 does not add a plugin event for downloads, KV cache, or server order.
