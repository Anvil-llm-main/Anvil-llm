# Anvil-LLM technical notes (1.6.0 through 2.0)

This note covers behaviour added from 1.6.0 through 2.0. It does not include secrets, signing keys, network addresses, or licence internals.

## 1.6.x

- Plugins can list tools with `ctx.tools()` and call them with `ctx.call_tool()`. Tool changes raise `tools_changed`. See `docs/PLUGIN_TOOLS.md`.
- Cluster workers can host a local llama-server, change the RPC cache folder, and clear that cache.
- The Windows worker lives in the folder `anvil-worker.bat` was started from.
- Downloads can use several connections and resume a `.part` file after a dropped connection.

## 1.7 to 1.9

- Engines besides llama.cpp: Strata, QEngine, and Basalt, with install, update, and rollback.
- Strata Prepare writes a run config for the selected model.
- Server cards are stored on the host (`server_configs`), including list position.
- Primary server is a setting (`primary_server_id`), not merely the first card.

## 2.0

### Strata

- On install, update, build, rollback, and startup, Anvil patches Strata `serve/frontend.py` only when the file matches a known original. The original is backed up. An unknown file is left alone.
- Prepare ignores `*.choices.json` and requires an `exe` field.
- A source build also compiles `strata-vision`, including on CPUs without AVX2. Vision is off by default. When it is on, the run config includes the helper and the model's mmproj.
- `GET /api/engines/strata/prepared` lists prepared packs and disk size. `DELETE /api/engines/strata/prepared/{key}` deletes a pack after confirmation, and returns 409 while a running server uses it.
- Each GPU can have its own Strata VRAM reserve (`strata_vram_reserve_by_gpu`). Unset cards keep the previous first-GPU and later-GPU defaults.

### Servers and switching

- LRU eviction skips CPU-only servers and embedding servers.
- A server stopped by eviction or idle unload is not marked desired-running, so an Anvil restart does not start it again.
- `GET /api/servers/defaults` includes `llama_test_builds` when extra `llama-server` binaries exist under `llama-core/test-*`.
- `PUT /api/servers/config/order` saves the card order. The Primary server is stored by id.
- Server settings hide options the chosen engine does not use. Hidden values stay saved.

### KV cache and requests

- `GET /api/kv-cache` includes `servers`, a per-server map of `state` (`ready`, `saving`, `saved`, `loaded`), `at`, and `bytes`.
- The Active Requests header shows busy slots and client requests separately.

### Downloads

- `POST /api/marketplace/downloads/{id}/pause` stops a download and keeps the partial file.
- `POST /api/marketplace/downloads/{id}/resume` continues with HTTP Range when the server supports it. If the server does not, Anvil says so and starts again.
- Paused downloads are written to the data folder and listed again after an Anvil restart.

### Cluster worker

- Setup stops an older Anvil worker that is still holding the status or RPC port, then starts the new one. If port 50070 or 50052 is held by something else, setup says so.
- When the master reports the worker as removed, the agent stops rpc-server and the status page says "Removed, run setup again."

### Plugin tabs

A running plugin with `ui.page` gets a top-bar tab. See `docs/plugin_spec.md`.

## Endpoints plugins or the UI may use

- `GET /api/engines/strata/prepared`
- `DELETE /api/engines/strata/prepared/{key}`
- `GET /api/kv-cache` (`servers` field)
- `GET /api/servers/defaults` (`llama_test_builds`)
- `PUT /api/servers/config/order`
- `POST /api/marketplace/downloads/{id}/pause`
- `POST /api/marketplace/downloads/{id}/resume`
