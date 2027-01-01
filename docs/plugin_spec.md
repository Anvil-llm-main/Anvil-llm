# Anvil-LLM plugin notes (1.6.0 through 2.0)

`docs/PLUGIN_TOOLS.md` is the tool contract. This note lists the rest of the surface a plugin may rely on from 1.6.0 through 2.0. It does not include secrets or licence internals.

## Context methods already in use

- `ctx.log`, `ctx.kv`
- `ctx.servers`, server start and stop when the plugin has `servers.control`
- `ctx.chat`, including `second_slot`, `time_context`, and `timezone`
- `ctx.tools()` and `ctx.call_tool(name, args)` (v1.6.2m)
- `ctx.on("tools_changed", handler)`

No new plugin hook or ctx method was added in v2.0.

## Top-bar page (v2.0, `anvil_min` 2.0.0)

A plugin that wants its own top-bar tab sets `ui.page` in `plugin.json` to a `.js` file. Optional `ui.page_label` is plain text, collapsed whitespace, capped at 24 characters. If it is omitted, the tab uses the plugin name.

```json
"anvil_min": "2.0.0",
"ui": {
  "page": "ui/page.js",
  "page_label": "Notes",
  "settings_tab": "ui/page.js"
}
```

`ui.page` and `ui.settings_tab` may be the same file. The tab is shown only while the plugin is installed, enabled, and running, the same condition as the panel button. A Pro plugin that is licence-locked does not get a tab. Tabs are sorted by label and sit after Chat and before Settings. The tab id and URL hash are `plugin:<id>`.

The page module uses the same contract as the settings panel:

```js
export default function mount(element, api) {
  // draw into element
  return () => { /* optional cleanup */ };
}
```

`api` is the panel helper: `get`, `post`, `put`, `del`, `settings`, `saveSettings`, and `notify`. Requests use the signed-in dashboard session. `panel.css` next to the page file is loaded the same way as for a panel. The page mounts full width in its own view, not in the Plugins panel.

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

## Inference routes

`ctx.inference_route(path, methods=["GET"])` registers a handler under `/v1/plugins/<plugin id>/<path>`. `methods` may include `GET`, `POST`, `PATCH`, `PUT`, and `DELETE`. The default is `GET`. The path may include parameters such as `memories/{id}`. The same inference API key used by `/v1` protects these routes. Two plugins may use the same method and path; each stays under its own plugin id. One plugin may register the same path with different methods.

The handler receives only the argument names it declares: `request`, `owner_scope`, `query`, `body`, and `path_params`. `body` is the parsed JSON body, or `None` when the request has no body. Invalid JSON returns HTTP 400 with `{"detail": "Invalid JSON body"}`. `path_params` is a dict of the matched path parameters. `request.state.owner_scope` is also set.

The handler may return a dict, a `(status_code, dict)` tuple, or a `Response`. It may raise an HTTP error to send a status such as 201, 403, or 404 with `{"detail": "..."}`.

## Events

`tools_changed` remains the tool-list event. v2.0 does not add a plugin event for downloads, KV cache, or server order.
