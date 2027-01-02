# Changelog

All notable changes to Anvil-LLM are documented here.

## v2.0

Beta fixes in 2.0.1a roll up into this v2.0 release. The beta build reports 2.0.1p. When this release is promoted to main, the version becomes 2.0.

### Version

The running version is `backend/__init__.py` (`__version__`). These must change with it: `pyproject.toml` (`version`), `frontend/index.html` (version pill, dashboard version, footer, and `styles.css?v=`), `frontend/licenses.html`, `frontend/js/app.js` (version fallback), `backend/builtin_plugins/mcp/backend.py` (`CLIENT_INFO`), and `tests/test_v19_part3_version.py`.

### 2.0.1p beta fixes

- MCP servers can enable or disable individual tools, with search and Enable all / Disable all. Disabled tools are not offered to models.
- Connected OAuth MCP servers show one Reconnect button.
- MCP OAuth callback pages name the actual sign-in failure.
- The MCP form warns when the dashboard is on https but the OAuth redirect URI is still http.

### 2.0.1o beta fixes

- Saving an MCP server with OAuth no longer fails with an internal error.
- The MCP OAuth redirect URI uses the public https address when the dashboard is opened through a reverse proxy.

### 2.0.1n beta fixes

- Fixed the MCP OAuth callback looking at a second copy of the plugin instead of the running one.

### 2.0.1m beta fixes

- Fixed the MCP plugin failing to start, and the OAuth callback page returning an error.

### 2.0.1l beta fixes

- MCP servers can sign in with OAuth

### 2.0.1k beta fixes

- Plugin inference routes support POST/PATCH/PUT/DELETE, path parameters and JSON bodies

### 2.0.1j beta fixes

- **Chat images:** dashboard chat reads `anvil_metadata.*.images` from the JSON reply and the final stream metadata chunk, and shows a thumbnail gallery under the assistant message. Thumbnails load only from the same-origin `proxy_url`. The gallery is saved with the chat. `ctx.current_request()` returns the current chat request ids during a chat, including while a plugin tool runs.

### 2.0.1i beta fixes

- **Plugin chat metadata:** `before_chat` receives `conversation_id`, `conversation_key`, and `tools`. Plugins can call `ctx.set_response_metadata()` and register `after_chat`. Core returns that metadata as `anvil_metadata` on JSON replies and as one SSE chunk before `[DONE]`. `ctx.inference_route()` adds a GET route under `/v1/plugins/<id>/` that uses the inference API key.

### 2.0.1h beta fixes

- **Library cache:** a finished scan is kept even if a folder timestamp changes during the scan. Scans no longer write probe files. Warm library, image-model, and diffusion-component requests are served from memory for the `library_cache_ttl_seconds` setting (default 60). A folder check runs at most once per TTL, and a stale cache refreshes once in the background. Server capability lists use the same Code detection and the per-model Code override as the library.

### 2.0.1g beta fixes

- **Dashboard load:** the model library is scanned once and reused by the library, image-model, and diffusion-component requests. A later request returns the cached list and refreshes it in the background. Server cards appear when the server list arrives, then update when the library arrives. Strata prepared sizes are cached, and a prepared model's size does not include the Strata install folders. Cluster status reads only the end of each runtime log. API requests slower than 1 second are logged. At about 1024px the model pill keeps a minimum width and uses an ellipsis. The text inside the model pill and the CLEAN / NOT SCANNED badge is vertically centred. Chat models show the Code capability by default, and each model can turn Code on or off in the library. Embedding, reranker, speech, image, and diffusion models stay without Code.

### 2.0.1f beta fixes

- Server cards: two-line layout

### 2.0.1e beta fixes

- **Chat time:** `POST /api/servers/{server_id}/v1/chat/completions` adds the same current local time line as `/v1/chat/completions`. The global switch, `anvil_time_context`, `anvil_timezone`, and an existing `Current local time:` line are honoured, and the line is added only on chat-capable servers.

### 2.0.1d beta fixes

- **Chat time:** every chat completion on a chat server gets a line such as `Current local time: Thursday 31 December 2026, 19:19 (Area/City).` The line is added on the server, so the dashboard Chat tab, `/v1/chat/completions`, and plugin `ctx.chat` all receive it. It is prepended to the existing system message, or a system message is added when there is none. Embedding, rerank, image, and TTS servers are left alone. Settings → General has an on/off switch, default on, and an IANA time zone. The default zone is this server's zone, or UTC. The browser zone is offered as a suggestion. A request can skip the line with `anvil_time_context: false` and can pass `anvil_timezone`. Plugins use `ctx.chat(..., time_context=False, timezone=...)`. If the messages already contain `Current local time:`, Anvil does not add a second line.
- **q4-lite VRAM reserve:** Strata status reports the geometry of the active binary, or of the server being edited. It does not pick the first installed build name. A q4-lite server keeps the per-GPU reserve fields disabled when both the default and q4-lite builds are installed.
- **Server card layout:** at 1280px and wider each card is one row. Name and port stay fully visible, the model pill takes the free space after the name, up to 260px, and the card stays inside the panel, and only the capabilities a server has are shown, packed together. Every card shows CLEAN, WARNING, MALICIOUS, ERROR, or NOT SCANNED in the same column, and badges, status pills, and actions line up across cards. On a running card, Rename and Delete sit in the settings drawer. Between 900px and 1280px the card uses two rows, with the actions on the second row. The drag handle is a full-height strip on the left of the card row. The Stats button is gone. Clicking the card bar still shows or hides live stats, and that open state is remembered. Enter or Space on the bar still opens settings. The model pill shows the model name or GGUF filename, and stays hidden when the only value is a hash or id.

### 2.0.1c beta fixes

- **Chat model list:** the Chat tab's Model dropdown refreshes when a server starts, stops, or swaps, and on the status poll. The current selection stays if that chat model is still loaded. Otherwise the dropdown falls back to `default`. Embedding, rerank, image, and TTS servers are left out, including bge-m3. `/v1/models` is unchanged for API clients. The Chat tab uses `/api/chat/models`, which lists chat servers only.
- **Server settings Model section:** opening an existing server's settings shows the Model section again, including Server type, the inference engine, and the model picker. Engine-specific fields no longer hide the whole Model fieldset.
- **Server card headers:** the name column takes the free width, and a long name truncates only when the space runs out. The full name is on the tooltip. Stopped servers show the configured model filename. Capability icons sit in one compact row of 26px slots. Strata cards keep a greyed KV icon and a blank CLEAN slot so Rename stays aligned. Stats is a small button before the chevron. After Test, the result pill keeps its text instead of shrinking to a tick.
- **Model swap target:** a request for a model that is not loaded starts the stopped server configured for that model. A chat model is not swapped into an embedding, rerank, image, TTS, or CPU-only server unless that server is configured for the same model. A server another client is using is left alone. If no suitable server exists, the request gets a clear error.
- **Strata tensor parallel:** Tensor parallel stays visible on a Strata server, with Off, Auto, and 2. It is shown even when this Strata build does not list `--tp`.
- **q4-lite VRAM reserve:** on q4-lite, the per-GPU reserve fields are disabled and the note says q4-lite takes one reserve.

### 2.0.1b beta fixes

- **Server card drag strip:** the grip is a slim strip inside the card, flush on the left edge, and it runs the full height of the header and any open stats or settings. Dragging, touch, and arrow keys reorder servers again.
- **Live stats:** the Prompt, Generate, Reply, Context, and Slots panel is hidden until the card header or Stats is clicked. The open state is remembered per server.
- **Server card columns:** name, model, capability icons, CLEAN badge, KV icon, and Rename use the same columns on every card. A missing capability keeps an empty slot.
- **Server settings:** Advanced and the other disclosures stay open across status polls. Focus, scroll position, and half-typed fields are kept. The live stats toggle stays as it was left.
- **Memory fit:** the estimate uses the KV cache type, leaves the projector out of VRAM when it stays on the CPU, and counts a draft model only when it is on the GPU. Tensor-split headroom is shared across GPUs. A payload that has loaded before uses the measured per-GPU VRAM. If the cards together have room but the split estimate does not, Anvil warns and tries the load, then uses the normal eviction path if the load fails. The refusal names the real free and needed memory on each GPU.
- **Strata tensor parallel:** each Strata server has Tensor parallel: Off, Auto, or 2. The default is Off (`--tp 1`, or `STRATA_TP=1` when the engine does not list `--tp`). The flag is passed only when the engine help lists `--tp`. Strata v0.2.48 can fail to start with tensor parallel on two matched GPUs ([issue 12824](https://github.com/Niko1221/Strata/issues/12824)).
- **Strata update:** after an update Anvil runs a short startup check. If that check fails and the previous version is still on disk, the previous version stays active. If a Strata server fails to start after an update, the card offers Roll back Strata to the previous version. `POST /api/engines/strata/rollback` does the same.
- **Strata Vision:** Anvil puts the bundled CUDA libraries on the library path and next to `strata-vision`. Vision is reported as available only after `strata-vision --version` runs.
- **Strata VRAM reserve:** q4-lite takes one reserve. The per-card fields are disabled, and Anvil passes the largest saved value and shows that value.
- **Active Requests:** embedding requests, including the embeddings test, leave the list when they finish, fail, or the client disconnects. Entries older than 15 minutes are removed.

### 2.0.1a beta fixes

- **Plugins tab:** tab buttons line up with the Plugins badge.
- **Strata on AVX-only CPUs:** before a source build, Anvil patches `dot_avx2.cpp` when the MXFP4 lookup table is a load-time global, so the AVX2 initialiser does not run before CPU dispatch. The original file is kept as a backup. A file without that pattern is left alone. A failed update still leaves the previous Strata version installed.
- **Default chat model:** an empty, `default`, or `auto` chat request uses a running chat server, in saved server order. Embedding, rerank, image, and TTS servers are skipped. If none is running, the reply is "No chat model is running".
- **Auto-restore:** a saved llama.cpp device of `test` becomes the matching `test-*` build when that build exists, otherwise the normal build. If saved start settings still fail validation, Anvil keeps them, logs the error, and shows it on the server card. It does not replace them with defaults.
- **Prepared Strata models:** the Models list shows the size of the files the prepared config points to, not only the small descriptor folder.
- **Strata VRAM reserve:** the first GPU reserve and the later-GPU reserve are passed to the engine. q4-lite hides the later-GPU field. Per-card fields the engine cannot honour are disabled with an explanation.
- **Memory fit:** a GPU model is checked against free VRAM, including tensor split when it is set. System RAM is not counted as free VRAM. CPU and embedding servers are not evicted.
- **Paused downloads:** progress uses the bytes actually written, including after an Anvil restart.
- **Dynamic switch:** a model switch keeps the server's saved capability toggles.
- **KV cache label:** servers the cache skips, such as vision projector servers, show skipped instead of ready. The status is a capability-row icon before Rename, with a tooltip. The separate KV text pill is removed.
- **Finished downloads:** a dismissed finished download leaves the list.
- **Embedding servers:** batch size is at least the context and the ubatch setting, unless extra flags already set the batch size.
- **Server card drag handle:** the reorder grip is a full-height strip on the left of the card, with a gap before the status dot. The collapsed card stays one row on desktop. Rename stays inline, and a long server name truncates with an ellipsis.

- **Strata think tags:** when Anvil installs, updates, builds or rolls back Strata, it applies a tested think-tag parser fix to Strata's `serve/frontend.py` if that file matches the known v0.2.42 original. The original is kept as a backup. A file that is already patched is left alone. Any other version is skipped with a warning and the install still finishes.
- **Strata Prepare model:** Prepare ignores Strata `*.choices.json` settings files and only copies a written config that has an `exe` path, so `run.json` is not overwritten by the choices file.
- **Dynamic switching:** LRU / VRAM eviction leaves CPU-only servers (0 GPU layers, or device none/CPU) and embedding servers running.
- **Stopped servers:** a server Anvil stops for eviction or idle unload is marked not desired-running, so an Anvil restart does not launch it again. A stop in progress is not treated as a crash.
- **Test llama.cpp builds:** server settings can pick an extra `llama-server` found under `llama-core/test-*` when that binary exists. The mmproj vram-swap build adds `--mmproj-vram-swap` when a projector is set, and `--no-mmproj-offload` when it is not already present. Saved extra flags stay as they are. llama.cpp core updates leave those test folders in place.
- **Licence on reload:** server cards wait until the licence has loaded before showing PRO · Locked.
- **Updates:** each engine's last-check line names the engine. What's Changed notes strip HTML to plain text.
- **Strata Vision:** a source build also compiles `strata-vision`, including on CPUs without AVX2. Vision is a tick box, off by default, and writes the helper and mmproj into the run config. The setting says when Vision cannot be used and why. It uses extra VRAM and applies after a restart.
- **Strata prepared models:** the Models list shows each prepared pack and its disk size. Delete asks for confirmation and refuses while a running Strata server uses that pack.
- **Strata VRAM reserve:** each GPU can have its own reserve. Until that is changed, the existing first-GPU and later-GPU values stay as they are. q4-lite hides the later-GPU reserve.
- **Engine options:** server settings hide controls the chosen engine does not use. Saved values stay when switching engine and back.
- **KV cache:** each llama.cpp server card shows ready, saving, saved or loaded when KV cache files are on, with the last action time and size on hover.
- **Active Requests:** the header shows busy slots and client requests side by side.
- **Server order:** drag a server by its handle, or move it with the arrow keys. Touch drag is supported. The order is saved. A server whose settings are open does not move. The Primary server stays the same server.
- **Downloads:** Pause keeps the partial file. Resume continues with HTTP Range. If the server cannot resume, Anvil says so and starts again. A paused download is still listed after an Anvil restart.
- **Worker setup:** setup stops an older worker that is still running, then starts the new one. If port 50070 or 50052 is held by something else, setup says so.
- **Removed worker:** when the master removes a worker, the agent stops rpc-server and the status page says "Removed, run setup again."
- **Docs:** `docs/TESTER_GUIDE.md`, `docs/Anvil_Technical_doc.md`, and `docs/plugin_spec.md`.
- **Plugin tabs:** a plugin with `ui.page` gets a top-bar tab after Chat while it is installed, enabled, and running. The tab uses `ui.page_label`, or the plugin name, and the same mount contract as the settings panel.

## v1.9.5
- **Strata Prepare model:** Prepare model no longer fails with "failed with code 6" after Strata has prepared the model. Strata v0.2.42 has no prepare-only mode, so `strata launch` is now given a free port instead of its default 8080, which Anvil itself uses. The launch server is still stopped afterwards so Anvil owns serving. If the start fails after Strata has written this model's run config, prepare keeps that config instead of failing.
- **Strata Prepare model:** prepare now also finds the run config in Strata's own folders (`~/.local/share/strata/install/`, or `XDG_DATA_HOME`, and `~/.local/state/strata/launch/`), and only uses a config that belongs to the selected model.
- **Strata Prepare model:** when prepare fails, the status shows Strata's own `strata: ...` error line instead of only "failed with code 6".
- **Strata Prepare model:** the Prepare model confirmation is a short plain summary (note, model, family and architecture, disk needed, free space, and any warning) instead of Strata's raw plan JSON.

## v1.9.4
- **Strata Prepare model:** Prepare model now finds the selected model when the server card sends a Library model id or a path relative to the models folder, so models such as Ornith-1.5-35B no longer fail with "Model path does not exist." A plan that fails shows Strata's real reason instead of the "about 26-27 GB for a Qwen4 GGUF" text, and a model Strata cannot use says "Model not supported by Strata" with its GGUF architecture. Free disk space is shown in GB, and the prepare status shows progress and any prepare error.
- **Strata Prepare model:** a Strata plan problem that is not an unsupported architecture, such as "this is not a model size Strata knows" on a custom Qwen4 quant, is shown as a warning. You can still confirm, and prepare goes ahead.

## v1.9.3
- **Second slot:** llama.cpp chat servers can reserve one extra slot for plugin quick replies. Off by default. Size 1K to 6K, default 2K. Needs a restart. Plugins use `ctx.chat(..., second_slot=True)` and `await ctx.second_slot()`. Normal chats never use the reserved slot. If the build lacks `--kv-unified` / `--kv-unified-per-slot`, the server starts without it.

## v1.9.2
- **KV cache:** a chat that times out waiting for a free slot no longer clears slot ownership, so busy chats can still save. The waiter gets a clear timeout instead of running without a slot. Clear KV cache also removes orphaned Anvil cache files in the cache folder.
- **Servers:** POST start with an empty body, including `{ }`, uses the saved start settings. Plugin stop saves the KV cache the same way as the Stop button. A plugin direct reply on `/api/servers/{id}/v1/chat/completions` streams when `stream` is true. The Chat tab notes shortened history after a model swap.
- **Strata:** thinking budget is written as `reasoning_budget_tokens` when the engine is new enough. Stop, restart and start wait until the old Strata process tree, including child GPU processes, has left the GPU. The wait also covers a server known only from the saved record after Anvil itself restarted. The server card warns if a multi-GPU Strata server ends up on one GPU. The Vision option says when `strata-vision` is missing.
- **Login:** per-address limits stay. One username can have 30 failed tries a minute across all addresses. One address still cannot reach that ceiling by itself. nginx on the same machine still works.
- **Settings:** plugin chat command limit is adjustable (5 to 900 s, default 45) without a restart. Strata GPU release wait is adjustable (5 to 120 s, default 30).
- **Updates:** Strata, QEngine and Basalt are always listed. Each engine has Check for updates. The result names every engine and GGUF-Radar, including failures. Those engines show Stable only. An installed engine with no version string shows Installed, version unknown.
- **Cluster:** workers are llama.cpp only. QEngine refuses a start that still has workers selected.
- **Dashboard:** System Memory gauge sits beside its graph. Temperature history matches the telemetry history window, and the time axis spans the chosen range ending now. Desktop top bar shows temperatures and tok/s / PP/s. Phone server cards stay inside the screen.
- **Plugins:** the Plugin Developer Guide PDF is at `/plugin-developer-guide.pdf` and linked on the Plugins page.

## v1.9.1b
- **Strata context limit:** when a Strata server answers HTTP 400 because the chat is too long, Anvil rewords that error the way llama.cpp does (`exceeds the available context size`, type `exceed_context_size_error`) so clients such as OpenHands can shorten the chat. Other errors, and errors from llama.cpp, QEngine and Basalt, are unchanged.

## v1.9.1a
- **Strata live speeds:** the dashboard and server card read Strata's JSON `/metrics` `live` object, so prompt speed, reply speed, token totals and busy state update during a long prompt read. Cached prompt tokens are not counted as read. An idle Strata server stays idle. Older Strata builds without `/metrics/prometheus` fail quietly. llama.cpp and QEngine are unchanged.

## v1.9
- **User Manual:** the bundled manual is updated to v1.9 (`docs/Anvil-LLM-User-Manual-v1.9.pdf`, served at `/manual.pdf`).
- **Strata CUDA tools:** a Strata build uses a CUDA compiler of 12.1 or newer, or 13.0 and newer on driver 580. If none is installed, Anvil downloads NVIDIA's build tools into its own folder and the built engine loads those libraries from there. Ubuntu's CUDA 12.0 package is not used. On an sm_120 card, CUDA 13.2 builds below 13.2.86 are skipped. Checksums and unpacking run off the dashboard's event loop.
- **Strata build fixes:** an update on a build host installs the new tag, cancel stops the compile, and a ready-made engine is not blocked by a card change. The build compiles only the `strata` target, and a failed build reports the first real compiler error. A new install waits until a cancelled build has finished stopping.
- **Strata build:** a CPU without AVX2 gets a local engine build instead of the ready-made engine. Start errors name the engine and the last useful log line. The Chat tab reports the real slot count, temperature history averages every fan reading, and a never-licensed install can open the 7 day trial.
- **Chat context:** before_chat receives the answering server and the tokens one chat can use. The Chat tab explains a context overflow in plain text, leaves that failed message out of later turns, and notes when older messages were shortened.
- **Inference engine:** the engine selector and its install, Strata and QEngine controls sit at the top of the server form, under Server type. The old section is now called Speed.
- **Strata prepared configs:** a q4-lite `run.json` is kept when its trunk and second shard belong to the model Anvil starts. A config that names a different model is still rejected, even if that file is missing.
- **Review fixes (busy slots):** a chat waits for a llama.cpp slot Anvil has assigned instead of letting the server pick one. The wait limit is `kv_cache_slot_wait_seconds` (default 120). Strata and QEngine install routes are registered before the generic engine installer. A prepared Strata config in that model's folder is accepted when its paths do not name a different model. Settings shows `preset_start_timeout_seconds`, and applying a preset returns the final server status.
- **Engine updates:** the Updates page lists each installed Strata, QEngine or Basalt engine with its version, latest release, notes, Update and a Rollback button (for example **Rollback Strata**). Check for Updates looks up only installed engines. An update installs into a new version folder and keeps the previous version. A server using that engine blocks the update with 409. Scheduled engine updates are off by default.
- **Review fixes (slot ownership):** a KV cache save uses only the slot that session owns now. Stopping or restarting the model server clears live slot ownership, and older cache files are not restored. Applying a preset waits until the server is running or reports the start error. An older Strata prepared config is reused only when its own model path matches.
- **Review fixes:** chat history no longer truncates JSON and uses a revision so two tabs cannot silently overwrite each other. KV cache files stay in an `anvil-kv` subfolder, one slot per session, and save after idle. The primary server setting is saved. Strata skips `--vram-reserve-later-mib` on q4-lite and keys prepared configs by full model path. Applying a preset restarts a running server.
- **Session key:** one helper builds a stable key from `X-Anvil-Session`, then body `user`, then a hash of the system prompt and first user message. Keys are hashed and separated by the signed-in user.
- **KV cache across restarts:** off by default, llama.cpp only. Settings cover on/off, folder, file and size limits, and idle save. Chats are stored on disk. Vision and sliding-window models are skipped. A failed restore falls back to a normal prompt read. Changing the setting needs a server restart.
- **route_model:** plugins can choose a model before routing. Timeouts and errors leave the request unchanged. `/v1/raw` and `X-Anvil-Skip-Plugins` skip it.
- **Plugin hooks:** `ctx.servers.list_presets()`, `ctx.servers.apply_preset()`, `ctx.status.generation()`, and `before_chat` may return `{"reply": "..."}`.
- **Chat history:** built-in Chat history is stored per signed-in user and can be included in selective backup.
- **Temperatures:** the dashboard temperature line opens a 72-hour graph. Gaps stay blank. Plugin fan percent is optional.
- **Prompt sparkline:** the prompt-processing chart uses the last real prompt speed when the live rate is idle.
- **Usage per app:** `/v1/<name>/...` and `/v1/raw/<name>/...` label a client. The name does not change access. Token usage has a Per client table.
- **Auto-restore:** the primary server starts first, and restore waits for the llama-server start timeout.
- **Login rate limit (review):** client IP is taken from the trusted end of `X-Forwarded-For`. `X-Real-IP` is used only when there is no forward chain. Bundled nginx appends with `$proxy_add_x_forwarded_for`.
- **Strata launch (review):** install the control package, Prepare model with Strata's own launch plan, then serve the run config Strata wrote. Vision, MTP and drafting follow that config. The API key stays in `STRATA_API_KEY`.
- **Engine processes (review):** restart re-attaches or stops Strata, QEngine and Basalt by engine, not only `llama-server`. Strata and QEngine pin GPUs in their own settings, not with `CUDA_VISIBLE_DEVICES`.
- **Worker join (review):** the certificate is pinned on the request connection. Windows PowerShell 5.1 can download again; hashes are still checked. With no fingerprint, normal certificate verification is used. Already-joined workers keep working.
- **Newsletter (review):** Sign up or No thanks hides the box for good. Settings still reopens it.
- **Transfer page:** the link is `https://anvil-llm.com/transfer/`. After Deregister this machine, paste the code on that page.
- **Engines:** each server and preset can use llama.cpp, Basalt, Strata or QEngine. Engine choice is free. Install happens only when asked. Strata is MIT; QEngine is MIT.
- **Licence end:** when a trial or Pro licence ends (including while Anvil is running), Pro plugins stay installed with their settings, their enable switch is greyed out with a short reason, the primary server keeps running, and every other running server stops without deleting settings. A valid key makes them available again.
- **Transfers left:** licence keys can carry a transfer count in the existing `flags` field (bit 1 present, bits 4–7 count 0–15). Settings → General → Licence shows the count, or “Up to 15 transfers a year” for older keys. Trial keys show nothing about transfers.
- **Licence links:** Settings → General → Licence has a Transfer licence link (`https://anvil-llm.com/transfer`) and a Buy now link beside the machine code (`https://anvil-llm.com/#buy&hwid=<machine code>`), hidden while a full Pro licence is active.
- **Pro prompt:** Free users see a short in-app prompt at Pro features, with the Buy link and “Try the Pro features now for 7 days.” Trials still start from a key pasted in Settings → General → Licence.
- **Free Extra flags:** on Free, `--tensor-split`, `-ts`, `--split-mode`, `-sm`, `--main-gpu` and `-mg` in Extra flags are ignored and logged. Pro and trial are unchanged.
- **Newsletter:** an optional box appears once after a fresh install or update (`Get Anvil news by email`). Sign up sends only the email address. Settings can reopen the box.
- **Login rate limit:** `X-Forwarded-For` is trusted only from loopback or configured trusted proxies, and sign-in is also limited per username.
- **Worker join:** the Cluster join command checks the installer hash and the master certificate fingerprint instead of a bare `curl -k`.
- **Diffusion servers:** saved step and CFG settings are no longer replaced by model defaults.
- **Pre-download scan:** a GGUF-Radar scan error blocks the download until the user confirms.
- **Worker agent:** split-GGUF checks stay inside the standalone agent and no longer import the `backend` package.
- **Basalt install:** tar extraction uses `filter="data"`.
- **Install guide:** `INSTALL.md` uses `https://get.anvil-llm.com/install.sh`.
- **Cluster join tokens:** tokens expire (lifetime is a Cluster setting, default 168 hours) and can still be rotated.
- **Marketplace memory fit:** GPU memory falls back to `read_gpus()` (pynvml, nvidia-smi, AMD/Intel sysfs). Failures are logged. A CPU-backend PC is not judged against a small integrated GPU.

## v1.8.1j
- **`/v1/raw` routing:** mount `/v1/raw` before `/v1` so authenticated `/v1/raw/models` and `/v1/raw/chat/completions` reach the real handlers instead of the `/v1` catch-all 404.

## v1.8.1i
- **Raw OpenAI bypass:** `/v1/raw/...` mirrors the unified `/v1` routes (including `/v1/raw/chat/completions`, `/v1/raw/models`, `/v1/raw/completions`, and `/v1/raw/embeddings`) so clients such as OpenHands or Cline can set Base URL to `http://<anvil>:8080/v1/raw`. Auth, API keys, model routing, and telemetry stay the same; `before_chat` plugin hooks (for example Context Compactor) are skipped so the prompt reaches the model unchanged. Standard `/v1/...` is unchanged. Optional `X-Anvil-Skip-Plugins: *` (or `all`) skips every `before_chat` hook on `/v1/chat/completions`; a comma-separated list of plugin IDs skips only those plugins.

## v1.8.1h
- **Selective Backup & Restore:** Backup & Restore checkboxes (all on by default) choose Backend/General settings, Image/Media settings, Server configs, Custom presets, Model folders & storage mounts, Marketplace sources, and Per-client switching defaults. Existing full backup files still restore every category they contain. Secrets stay excluded.
- **GPU plugin unload:** plugins may implement `release_vram(gpu_index=None, reason=...)` (sync or async). Anvil calls it before image generation, during VRAM eviction, and when starting or switching an LLM server, so GPU-backed plugins can free the card immediately. Missing or failing hooks are ignored.
- **Plugin What's new:** available plugin updates show a What's new link that opens the latest version's summary and change list from the catalogue `changelog` field or the plugin's `changes.json`. Plugins without notes still update as before.
- **Branding:** remaining user-facing `llm-dash` labels now say Anvil-LLM. Install paths, `llm_dash.db`, `llm-dash.service`, package names, and environment variables are unchanged.

## v1.8.1g
- **Auto-restore:** every server with `desired_running` is restored on boot/restart. Saved payloads are rebuilt from the card when needed, starts are retried, and skips are logged.
- **Marketplace VRAM:** the fit badge sums VRAM across all detected GPUs, so multi-GPU hosts are not scored against a single card.
- **Custom presets:** applying a saved preset also selects its model in the Model dropdown when that model is installed.
- **Image prompt rewrite:** the rewrite call turns thinking off (`enable_thinking: false`, `reasoning_budget: 0`) so the chat model writes the prompt directly.
- **CPU offload size:** txt2img Options and img2img Options each have a CPU-offload size threshold (default Off). At or above that pixel area, generation passes `--offload-to-cpu` and the CPU VAE flags.
- **Mobile UI:** the Marketplace Show NSFW switch stays a compact 40×22 control, and Generate / txt2img Options / img2img Options line up on narrow screens.
- **Installer:** on NVIDIA hosts, `install.sh` best-effort installs `nvidia-cuda-toolkit` (`nvcc`) unless it is already present.

## v1.8.1f
- **Beta plugin catalogue:** a beta Anvil (Beta update channel, a `beta` git checkout, or a letter-suffixed beta build) also reads `index.json` from the `beta` branch of `Benny254565/anvil_llm_plugins` and merges those plugins into Browse plugins. Beta entries show a **BETA** badge. A plugin that exists only on `beta` is listed as beta-only; if the same id is on both branches, the newer or different beta build is offered and labelled BETA, otherwise the stable build stays. Install and update download from the branch that supplied the entry, with the same sha256 / size / `plugin.sig` checks as main. If the beta index is missing or unreachable, main plugins still load. Stable Anvil never fetches or shows beta plugins.

## v1.8.1e
- **Account menu:** tapping the top-bar user icon opens the account popover on phones as well as desktop. The menu is placed on `document.body` so the single-row mobile top bar (`overflow: hidden`) no longer clips it. It closes on outside click, Escape, or when Notifications opens.

## v1.8.1d
- **Low-VRAM VAE cutoff:** the free-VRAM threshold that moves the VAE to CPU defaults to **3 GiB** (was 8 GiB), so a card with about 5–6 GB free can run the FLUX.2 VAE on the GPU with `--vae-tiling`.
- **VAE settings:** Image Engine settings include **VAE device** (`auto` / `gpu` / `cpu`, saved as `image_vae_mode`) and **Low-VRAM VAE cutoff (GB)** (`image_vae_cpu_threshold_gb`, default `3`, range 0–32). Auto uses the CPU VAE only when free VRAM is below the cutoff.
- **CPU-VAE retry:** if `sd-cli` fails with a VAE or CUDA out-of-memory error and the CPU-VAE flag was not already set, Anvil logs a warning and retries that run once with `--vae-on-cpu` (or `--backend vae=cpu`).

## v1.8.1c
- **Image Generation GPU:** `sd-cli` now sets `CUDA_VISIBLE_DEVICES` to one GPU. **Auto (most free VRAM)** is the default, so a dual-GPU host with an LLM on GPU 0 uses the free card instead of failing VAE weight preparation. Image Engine settings include a GPU dropdown (Auto plus each detected card). The choice is saved as `image_gpu` in `/api/media/settings`.
- **Low-VRAM VAE:** when the chosen GPU has under 8 GiB free, `sd-cli` is launched with `--vae-on-cpu` (or `--backend vae=cpu` on builds that only list the newer flag) so VAE encode/decode does not OOM during weight preparation.

## v1.8.1b
- **Image Generation:** **txt2img Options** and **img2img Options** are separate popups with independently saved settings. Generate uses the txt2img set when no source picture is attached, and the img2img set when one is attached.
- **img2img:** Match source aspect ratio fits the long side to at most 1024 px, so a full-resolution phone photo does not launch SDXL at 1536×2048.
- **Image errors:** a failed `sd-cli` run returns HTTP 500 with the real error detail. If a proxy still replaces that with an HTML page, the Image Generation box shows a short message instead of the raw HTML. Failures are also written to the Anvil log.
- **Models:** txt2img Options and img2img Options each have a Model selector. img2img can stay on **Same as txt2img**. A source picture switches generation to the img2img model unless the API request names a model.
- **img2img size:** if Match source aspect ratio is off and no size is chosen, generation uses 768×768 instead of the raw source photo size.
- **FLUX.2 Klein / FLUX.1 Kontext:** Klein models pair with a FLUX.2 VAE and Qwen3 4B or 8B. Klein and Kontext edits use `sd-cli -r` for the source picture.

## v1.8.1a
- **img2img:** prompt enhancement never rewrites an edit instruction. `/v1/images/edits`, `/v1/images/generations` with a source picture, and the dashboard img2img flow send the user's prompt unchanged. Default strength is `0.45`. With no `size`, the output keeps the source picture's aspect ratio. Edit responses include `revised_prompt` and `strength` when they apply.
- **Image Generation:** the test box keeps the prompt, optional source picture, **Generate**, and a single **Options** button. Options opens a centered modal for size, steps, CFG, seed, sampler, negative prompt, CLIP skip, txt2img prompt mode, and img2img strength / match-aspect controls.
- **Chat:** conversations use a compact dropdown with **New Chat**, **Rename**, and **Delete**. Rename saves on Enter or blur and cancels on Escape. Custom titles stay with the chat in this browser.

## v1.8.1
- **Release:** clean `v1.8.1` roll-up of `v1.8.0a`–`v1.8.0n`. Highlights: built-in **Chat** tab, GGUF-Radar scans `.gguf` files only, cluster **Worker only**, per-server thinking budget, User Manual and Plugins Guide PDFs, plugin telemetry stats, and live Usage / Avg telemetry.
- **Library / Settings:** the GGUF-Radar action is labelled **GGUF-Radar Scan**, with a tooltip that it security-scans `.gguf` files and does not refresh folders.
- **User Guide:** the bundled manual is updated to `v1.8.1` (`docs/Anvil-LLM-User-Manual-v1.8.1.pdf`, served at `/manual.pdf`).

## v1.8.0n
- **GGUF-Radar:** library scans skip non-`.gguf` files (`.safetensors`, `.ckpt`, `.sft`, `.basalt`, and other image/diffusion weights) instead of flagging them as WARNING. Corrupt `.gguf` files are still scanned and flagged. The Library hides the Radar badge and Scan button on those rows.

## v1.8.0m
- **Plugins:** `ctx.status.system()` now includes each GPU's `index`, `power_w`, and `power_limit_w`. `ctx.status.servers()` now includes `pp_tps` and `active_requests` beside `tok_s`.

## v1.8.0l
- **Chat:** a built-in Chat tab sits between Plugins and Settings. It uses the dashboard session (`/api/chat/models` and `/api/chat/completions`) and the same chat pipeline as `/v1/chat/completions`, so Prompt Profiles, plugin tools, Active Requests, and token usage apply without an API key.

## v1.8.0k
- **Telemetry:** Network, Prompt Processing, and Token Throughput show an Avg beside Peak and Last. Network averages every recorded sample. Prompt and token averages skip idle zeros so gaps do not drag the tok/s figure down.

## v1.8.0j
- **Telemetry:** the Usage strip is a full card matching Active Requests — boxed border, muted background, and a subtle accent hover and focus state.

## v1.8.0i
- **Usage:** the Active Requests count pill uses the Anvil accent while any request is in flight. USAGE · live and the savings counter follow in-flight requests, including tokens not yet written to the database.

## v1.8.0h
- **Plugins:** `before_chat` hooks now have 45 seconds to finish (was 8), so plugins such as Context Compactor can complete LLM summaries on larger or thinking local models without being skipped.

## v1.8.0g
- **Telemetry:** plugins can publish a subtle, centered stats strip under Usage with `ctx.status.publish_stats(label, items, state=...)`. No extra permission. The pills stay while the plugin runs and disappear when it stops, is disabled, or unloads.

## v1.8.0f
- **In-app updater:** archive and non-git updates now copy `docs/` and `CHANGELOG.md`, so `/manual.pdf` and `/plugins-guide.pdf` stay available after an in-app update.

## v1.8.0e
- **Plugins Guide:** the PDF is bundled at `docs/Anvil-LLM-Plugins-Guide.pdf` and served at `/plugins-guide.pdf` (no sign-in required, including during first-run). `?download=1` saves it as `Anvil-LLM-Plugins-Guide.pdf`. The First-Run Setup Wizard and dashboard footer link it beside the User Manual. Editable HTML and the rebuild script live in `docs/manual-source/`.

## v1.8.0d
- **User Manual:** the v1.8 PDF is bundled at `docs/Anvil-LLM-User-Manual-v1.8.pdf` and served at `/manual.pdf` (no sign-in required, including during first-run). `?download=1` saves it. The First-Run Setup Wizard offers that download, and the dashboard footer links the manual for later. Editable HTML and the rebuild script live in `docs/manual-source/`.

## v1.8.0c
- **Thinking budget:** When Thinking is on, each server can stay unlimited or set a token budget (slider from 256 to 16,384, or any exact value from 1 to 131,072). A budget is passed as `--reasoning-budget N`. Unlimited (`-1`) omits the flag. Thinking off still passes `--reasoning-budget 0`.

## v1.8.0b
- **Cluster worker-only fix:** Hide host GPUs via empty `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` / `GGML_VK_VISIBLE_DEVICES` instead of `--device RPC[host:port]`, fixing startup on newer `llama.cpp` builds where RPC devices are named `RPC0`, `RPC1`, etc.

## v1.8.0a
- Cluster: a per-server **Worker only** option places the model on the ticked workers (`--device RPC[...]`) and does not pin this machine's GPUs. If no selected worker is available, `--device` is left off and the existing unreachable policy (skip or fail) applies.

## v1.8.0
- Auto-tune launches a short llama-server test for each candidate and keeps the best tok/s that did not run out of memory.
- Kokoro voice browser lists the official v1 voices, with search and a language filter.
- Image engine builds stable-diffusion.cpp with CUDA when `nvcc` is installed, and stays on the release binary when it is not.
- `ctx.run_process` accepts `clean_env`, `memory_mb`, `cpu_seconds` and `timeout`.
- A worker that is already listening on ports 50070/50052 is reported clearly. Removing a worker stops its `rpc-server`.
- All GPUs mode draws one concentric ring and one sparkline per GPU. Power (nearest 0.5 W) sits only under GPU utilisation, on the host and on a worker. An Appearance switch (off by default) can add online worker GPUs as extra rings.
- Sparkline scale labels sit above the plot.
- Plugins can register `before_chat` to replace `messages` just before they are sent to llama-server, for the dashboard chat path and `/v1/chat/completions`. A hook that fails or times out is skipped.
- Setup wizard can offer Qwen4 35B A3B Q4_K_M (`bartowski/Qwen4-35B-A3B-GGUF`) when the host has about 24 GB of VRAM. Split GGUF downloads still fetch every shard.

## v1.7.0g
- **Plugin tool loop**: the tools-free final call after `MAX_ROUNDS` now tells the model the tool limit is reached and to answer in plain text, and strips any leftover raw `<tool_call>` markup from that answer.

## v1.7.0f
- **Plugin tool loop**: when `run_chat_with_tools()` exhausts `MAX_ROUNDS`, perform one final completion without `tools` so the model returns a final answer from the last tool result instead of returning the mid-turn tool-call message.

## v1.7.0e
- **Plugin tool loop**: always emit `request_finished` via `try ... finally` in `run_chat_with_tools()` when plugin tools ran, so plugins like Programmatic Tool Calling reset their per-turn retry counter on normal replies.

## v1.7.0d

- Generated Content cleanup: new "Video data" row (with its own Clear button) for finished videos saved by the ComfyUI video plugin in `data/plugin_data/comfyui_video/videos/`. It only appears when that folder exists, and videos count towards the size limit and auto-purge. Clear all and Purge now include them.
- Generated Content size limit now defaults to 15 GB (was 2 GB). A limit you already saved is kept.

## v1.7.0c

- New Settings > Appearance option "Extra GPU ring colours": pick the colours of rings 2 to 6 (GPU1 to GPU5) on the nested "All GPUs" gauges. GPU utilisation, VRAM, labels, sparklines and the cluster view all follow it, saved on this device. A Default button restores the original colours. The outer ring (GPU0) still follows the theme accent.

## v1.7.0b

- Telemetry: with "All GPUs" picked on a machine with two or more GPUs, the GPU Utilisation and VRAM Usage gauges show one nested ring per GPU, each in its own colour, with per-GPU labels under the gauge and one sparkline line per GPU. Picking a single GPU keeps the single arc.
- Telemetry: power now shows only under GPU Utilisation, rounded to the nearest 0.5 W (for example 43.5 W / 70 W).

## v1.7.0a

- Removed the MQTT / Home Assistant bridge.

## v1.6.2n

- Fixed: the Plugins page was blank after Plugins moved into the main nav, because the Settings sub-tab code hid its content.
- Settings: the Token usage card is now first in the Servers & API tab.

## v1.6.2m

- Settings: Backup & Restore, the GPU backend block and Storage · Network Drives are collapsible sections on the Advanced tab. The GPU backend still defaults to Auto. With no GPU, Primary GPU shows None (CPU) instead of a placeholder GPU 0.
- Last checked times are local, for example `10 Dec, 19:05`.
- Token Throughput shows Peak and Last (last generation tok/s). The Usage card ticks about once a second while a request is running and includes in-flight tokens.
- Worker telemetry keeps the host gauges. A worker that has not reported yet shows an em dash.
- Server bars show the loaded model as a muted pill. Every server, including the first one, can be renamed and that name is what the bar, presets and the primary-server choice use.
- Quick-switch presets above Live Instances save and restore a server's full launch settings, including extra flags. One server is marked primary.
- Plugins are a main navigation item. Browse plugins is a chevron toggle.
- API key and status key settings sit under Servers & API, with optional per-user keys (hashed, shown once, limits, revoke). The main key and the status key are unchanged.
- GGUF Radar has Show results, skips false warnings on image GGUFs (SD, Flux, Qwen-Image), and the update Info button opens the same release-notes window as llama.cpp.
- Copy to Local skips files that are already local at the same size and only blocks when the main model file is already there. The mmproj tick re-plans the job.
- Cancelling an image job returns 409 Cancelled instead of HTTP 500.
- Download proxy is used for LoRA downloads only.
- Vision projectors next to split GGUFs show in the dropdown and add the Vision capability.
- Context is a snapping slider plus an exact number, with a KV-cache estimate that follows q8_0 K/V. KV quant boxes, speculative decoding and cache reuse are saved with the server and with presets.
- Auto-tune estimates GPU layers and MoE offload from the GGUF and free memory, and can keep a verified preset for that model on this machine.
- llama.cpp can keep a CPU build and a GPU build side by side (`llama-server.cpu` and `llama-server.cuda` / Vulkan / ROCm). Image generation has the same CPU/GPU switch as speech-to-text, including a clear message when nvcc is missing.
- Optional idle unload per server (off by default) stops llama-server after N quiet minutes and reloads it on the next request.
- NVIDIA DGX Spark (GB10, aarch64) is reported as unified memory. An arm64 CUDA llama.cpp asset is selected when upstream publishes one.
- Plugins can `await ctx.tools()` and `await ctx.call_tool(name, args)` through the same path as /v1 tool calling, and they receive `tools_changed` when the tool list changes. See `docs/PLUGIN_TOOLS.md`.
- The Home Assistant MQTT bridge is unchanged. There is no separate Home Assistant integration in core.

## v1.6.2l

- Fixed: MCP tools panel Edit/Reconnect/Remove buttons were swallowed by the plugin card and left the panel stuck on 'Loading…'.

## v1.6.2k

- New **Device** switch (CPU / GPU) in Settings > Speech-to-Text. GPU is only enabled when an NVIDIA / CUDA GPU is detected, and a GPU picker (GPU 0, GPU 1, ...) appears when GPU is chosen. The choice is saved (`stt_device`, `stt_gpu_index`); until it is chosen, behaviour is unchanged.
- whisper.cpp builds now live side by side in `data/engines/stt/current/bin` as `whisper-cli.cpu` and `whisper-cli.cuda`. An existing plain `whisper-cli` still works: it counts as the CPU build unless it is linked against CUDA. A hand-built `whisper-cli.cuda` is picked up as is and never rebuilt or deleted.
- Switching (and **Install & Configure**) builds the selected build in the background when it is missing, with progress on the card. The CUDA build uses `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<GPU compute capability, e.g. 75>` (`native` if it cannot be read). nvcc is looked for on PATH, then `/usr/local/cuda/bin` and `/usr/bin`. If it is missing you get "CUDA toolkit (nvcc) not installed: run sudo apt install nvidia-cuda-toolkit" and the server stays on the CPU.
- On GPU, whisper runs with `CUDA_VISIBLE_DEVICES=<GPU index>`; on CPU with `CUDA_VISIBLE_DEVICES=""` (for that process only). If the CUDA binary fails, that request is retried once on the CPU, and a warning is logged and shown. A custom STT Binary path is never rebuilt or overwritten; only the environment is applied.
- New **Rebuild** button next to the switch forces a rebuild of the selected build (POST /api/engines/stt/rebuild; the switch is POST /api/engines/stt/device).
- New per-server **Ubatch size** setting (Server settings > Performance): the micro-batch size, passed as `-ub N`. Blank or 0 passes nothing, so llama keeps its default of 512. A `-ub` / `--ubatch-size` in Extra flags wins.

## v1.6.2j

- Fixed: the llama.cpp updater installed the CUDA build without its separate CUDA runtime (cudart) download, so `libggml-cuda` could not load `libcudart`/`libcublas` and models quietly ran on the CPU. When the chosen build is a CUDA build, the updater now also downloads the matching `cudart-*` archive (same CUDA version, OS and arch; Linux and Windows) and puts its libraries next to `llama-server`. If no matching runtime is found, it logs a clear warning.
- The updater now reads the CUDA version the NVIDIA driver supports (`nvidia-smi`) and prefers the highest CUDA build that is not newer than it, so a driver that reports CUDA 13.0 gets the CUDA 12.8 build rather than 13.5. If the driver version cannot be read, the previous choice is kept.
- After installing a CUDA build, Anvil runs `llama-server --list-devices`. If no CUDA GPU is listed, a warning is shown in the Updates notices and logged instead of silently using the CPU. The install itself still succeeds.
- An existing CUDA install that is missing its runtime shows **Update llama.cpp** (and a "CUDA runtime missing" notice). Clicking it fetches the matching runtime in place. Auto-update does the same repair.
- New compact temperature line under the Telemetry card subtitle, e.g. `GPU0 35°C · GPU1 39°C · CPU1 48°C · Inlet 22°C`. It lists the host GPUs and any CPU sensors the host exposes, plus temperatures published by plugins. Each value is green when good, amber when warm and red when near its limit (GPUs: amber from 70°C, red from 80°C; CPUs: amber from 70°C, red from 85°C, or the sensor's own limits). Missing values are hidden, and so is the line when there are no temperatures. It updates with the live telemetry.
- New plugin hook `ctx.status.publish_temps([{label, temp_c, warn_c, crit_c}])` (permission `status`) adds temperatures to that line. Entries are de-duplicated by label and disappear about 60 s after the last publish, or when the plugin stops.

## v1.6.2i

- New setting **Non-streamed request timeout (seconds)** in Settings → Servers & API → Unified /v1 API Router (default 600, 30 to 86400). It is how long Anvil waits for the running instance to finish a non-streamed /v1 reply, including requests made by the plugin tool loop. Streamed requests have no overall limit and are not affected. Changes apply without a restart.
- When a non-streamed request times out, the 502 error now says "Timed out after N s waiting for the running instance (non-streamed request; raise the limit in Settings > Servers & API or use stream: true)" instead of an empty "Could not reach the running instance: ". Other connection errors are unchanged, except that the exception type name is shown when the message is empty.

## v1.6.2h

- New dashboard **Usage** card, directly under Token Throughput / Prompt Processing: three big numbers (tokens read, tokens written, money saved) in the theme accent colour with thin dividers. They roll up from 0 when the card first shows and roll smoothly to new values later (respects reduced-motion; stacks on narrow screens). Click it for the details panel: a per-client / model table, the example API prices, and a Reset totals button (with a confirm).
- Lifetime token totals persist in the existing usage database and survive restarts. A new per-client breakdown (X-Anvil-Client header, otherwise the User-Agent) is kept per model from this build on, for streaming and non-streaming /v1 requests alike.
- Savings counter: what the same tokens would cost on a paid API. Prices per 1M tokens and the currency symbol are settings (defaults are an example: Claude Sonnet-class, $3 input / $15 output).
- New endpoints: GET /api/usage/stats (totals, savings, prices, per-client rows, live read/write tok/s; also readable with the status key), PUT /api/usage/prices. DELETE /api/usage/tokens now also clears the per-client table.
- Each running server bar shows a small muted live read / write tok/s label (for example "↓ 420 · ↑ 38 tok/s") while a request is in progress.

## v1.6.2g

- Plugin Text-to-Speech backends: a plugin can now offer its own TTS engine with `ctx.register_tts_provider(label, synthesize, list_voices=None, id=None, default_voice=None)` in `setup(ctx)`. While the plugin is enabled the backend (key `plugin:<plugin id>`) is listed in Multi-Modal Engines → Text-to-Speech → Backend next to Piper and Kokoro. When it is selected, `POST /v1/audio/speech`, the Speak test box, the Voice list and every plugin's `ctx.tts()` / `ctx.tts_voices()` (Telegram, Discord, Home Assistant bridge …) use it, and the card shows Ready without asking for a Piper or Kokoro install.
- The plugin manager removes a plugin's TTS backends automatically when the plugin is disabled, stopped, reloaded or fails to start. The saved choice is kept: while the plugin is off Anvil falls back to the built-in backend used before (Piper, or Kokoro) and the card says so; when the plugin is enabled again its backend is used again.
- No new permission is needed to register a TTS backend (a plugin can only offer its own code). `ctx.tts()` / `ctx.tts_voices()` still need the `speech` permission and the Pro licence, as before.
- If a plugin's synthesize() itself calls `ctx.tts()`, that inner call goes to Piper / Kokoro instead of looping back into the plugin. Plugin WAV output is converted to mp3 / opus / aac / flac with ffmpeg when a client asks for those formats and ffmpeg is on PATH.

## v1.6.2f

- /v1 routing: a request with `"model": "default"` or `"model": "auto"` (any case) is now served by whatever model is loaded on the first running instance (or the first cluster worker endpoint when nothing is running locally), the same as a request with no model name. Before, it returned 404 "No running instance is serving that model".
- Model switching: `default` and `auto` never trigger a dynamic model swap, even if a library model name contains those words. Clients such as Home Assistant can send `default` to always use the loaded model.
- Cluster workers (worker agent 1.3.2): while a client (the master) holds the rpc-server connection, the worker no longer opens and closes a local TCP probe to rpc-server on every heartbeat. Those probes showed up in `rpc-server.log` as "Accepted client connection" / "recv returned 0 (peer closed?)" every 2 seconds during active serving. The worker still reports rpc-server as running / in use, so it stays online. The worker picks up the new agent when `anvil_worker.py` is downloaded from the master again (re-run the worker installer or replace the file) and the worker is restarted.

## v1.6.2e

- Dashboard → Telemetry → **Source**: picking a cluster worker now shows the same gauges and sparkline charts as This host (CPU, GPU, VRAM and System Memory), instead of plain tiles. The "Cluster worker …" heading and the status line (status, last seen, rpc) stay above the gauges.
- A worker with no GPU shows the same "No GPU" state as the host. With several GPUs the GPU dropdown picks which one is shown, and "All GPUs" combines them. Host-only strips (Network, Prompt Processing, Token Throughput) are hidden while a worker is selected, because workers don't report them. Switching back to This host restores the normal view.
- The master keeps a short in-memory history for each worker (the last 60 heartbeats of CPU %, RAM %, and each GPU's utilisation and VRAM %) so the charts are already filled in when you pick a worker. It is cleared when the worker is removed or leaves, and when the service restarts. New admin-auth route `GET /api/cluster/workers/{id}/history`.
- Fix: the Telemetry heading no longer flips back to the host text every second while a worker is selected.

## v1.6.2d

- Dashboard → Telemetry: the **GPU** and **Source** dropdowns now line up. Both labels sit on the same line, both dropdowns have the same height and top edge, and the **LIVE** (and **EMULATED**) pill sits to the right of the Source dropdown, centred on it. On narrow screens the Source dropdown and pill move below the GPU dropdown and stay side by side.
- Plugins: new read-only folder browser for mounted shares, `GET /api/storage/browse?path=...` (admin sign-in, like the other Storage routes). With no path it lists the shares added in Settings → Storage (under `/mnt/anvil-mounts`) and existing system mounts; with a path it lists that folder's subfolders (sorted, no dot-folders, at most 500, `truncated` flag). Paths are resolved with `realpath`, and anything outside the shares is refused (403). A saved share that is not mounted gets a clear "not mounted" message.
- Plugins: `ctx.storage.roots()` and `ctx.storage.browse(path)` give plugins the same browser, behind the new permission `storage.read`.
- Plugins: a `list` setting with `"widget": "folder_picker"` shows a **Browse…** button next to the textarea. It opens the folder browser (share dropdown, breadcrumb, subfolders, Up, Use this folder) and adds the chosen folder as a new line. `"picker_format": "name|path"` adds `<folder name>|<path>` instead of just the path. `widget` and `picker_format` are checked in `plugin.json`.
- LoRAs: more trigger words. Image Generation → LoRAs → a LoRA's **Info** now accepts and shows up to 50 trigger words (was 12 when shown, 24 when saving), and each word can be up to 200 characters (was 120). The Trigger words box in the Info editor takes up to 6000 characters (was 1500). Trigger words read from the LoRA file itself go up to 32 (was 8), and Civitai search results and Civitai downloads keep up to 50 (was 8 and 12). The LoRA card shows the first 6 trigger words with a **+N more** hint; hover over it to see the full list. The note shown when you switch a LoRA on also lists 6 (was 3).

## v1.6.2c

- Settings: the **Generated Content** card moved from the **Servers & API** tab to the **Engines** tab.

## v1.6.2b

- Marketplace: the **File type** switch (GGUF / Image models / LoRAs) now has three equal-width segments with centred labels, and the orange pill fills its segment evenly. The middle label is just **Image models** (a tooltip says they are .safetensors files).
- Marketplace → Image models: new **Image model source** dropdown (Hugging Face / Civitai). Civitai lists Checkpoints through the download proxy, using the NSFW switch and your saved Civitai key. Each result shows the base model, size and a small preview picture (fetched by the server, because the page only allows same-origin images). **Download to image models** saves into the folder chosen in **Download to**.
- Download proxy: if a Civitai search or download fails because the proxy dropped out, Anvil retries with the next working proxy from the last **Find working proxies** list (3 tries in all), keeps the one that worked as the active proxy and says so (host and port only).
- Civitai mature content: with **Show NSFW** on, searches (LoRAs and image models) go to `civitai.red` with every content level; with it off they use `civitai.com` (PG and PG-13). civitai.red links work anywhere civitai.com links do (LoRA link box, model links, the preview picture, the proxy's Civitai-only checks).
- LoRA and image model downloads (search results, link box, Civitai and Hugging Face) are now normal marketplace downloads: a progress bar with %, MB done / total, speed, time left and **Cancel**, shown at the top of the Marketplace, in Notifications and in Image Generation → LoRAs. They keep going and keep showing after a page refresh, and failures say what happened (for example "The download proxy dropped out").

## v1.6.2a

- Plugins: a number setting in `plugin.json` with `"widget": "slider"` is now shown as an Anvil slider (label, current value and range) in the plugin's Settings form, using its `min`, `max` and `step` (defaults 0 / 100 / 1). The value shown updates as the slider moves, and the saved value is still a number. Without `widget`, number settings stay number boxes.
- Plugins: `plugin.json` can set `ui.panel_label` (text, up to 24 characters) to rename the plugin card's **Open panel** button, for example `"panel_label": "Status"`.

## v1.6.2

- Image Generation: the **LoRAs** section looks like the img2img dropdown, with a ▶ arrow that turns when it opens and no outline box.
- Multi-Modal Engines: **Embeddings** is a compact full-width box above the engine grid, so the grid no longer breaks.
- Marketplace: new **LoRAs** file type. It searches Hugging Face (`lora` tag / `base_model:adapter:` repos) or Civitai (`types=LORA`, through the download proxy because Civitai is blocked in the UK), and **Download to LoRAs** saves into the LoRA folder with the v1.6.1 LoRA downloader. New **Show NSFW** switch, off by default and remembered in the browser, hides NSFW LoRAs (`not-for-all-audiences` on Hugging Face, the nsfw flag on Civitai) and NSFW models in the GGUF and image model results. No preview pictures are shown (the page only loads same-origin images).
- Download proxy: the proxy setting (Image Generation → LoRAs → Civitai key and download proxy) is now a dropdown: No proxy, the working free proxies found by **Find working proxies**, or **Custom…** (the existing hidden box). Find working proxies fetches the proxyscrape free list for the chosen country (default US), tests up to 300 HTTP / SOCKS5 proxies in parallel against the Civitai API (8 s timeout, 64 at a time, TLS verification on) and lists the working ones fastest first. The choice is remembered on the server. When a LoRA or marketplace download fails because of the proxy, the proxy is flagged in the dropdown until another is picked or a download succeeds. Note: "Free proxies are run by strangers; a VPN is more reliable."
- Notifications: the **Hide for…** menu is back on the llama.cpp update notice, and the popover no longer re-renders while the menu is open, so it stays open while you choose.
- Plugins: `ctx.status.system()` now reads the real telemetry snapshot and returns `{cpu, ram: {used, total} (GB), ram_used, ram_total, gpus: [{name, vram_used, vram_total (MB), temp, util}], worker_gpus: [...]}`; `worker_gpus` lists the GPUs of connected cluster workers with the worker name. Before, CPU, RAM and GPU came through blank.
- Plugins: `ctx.image(prompt, size, **kwargs)` returns PNG bytes from Anvil's built-in image engine (the same code as `POST /v1/images/generations`, called internally), with "No image model is running in Anvil" when none is loaded. New `ctx.image_edit(image, prompt, size=None, strength=None, **kwargs)` (img2img, as `/v1/images/edits`). Discord `/imagine` now works.
- Plugins: `ctx.stt`, `ctx.tts` and `ctx.tts_voices` use Anvil's built-in whisper.cpp and Piper / Kokoro engines. When an engine is not set up, the error names what to install in Multi-Modal Engines.
- Plugins: a plugin with a requirements.txt whose packages are not installed shows a **Needs Python packages** notice with **Install packages** instead of a red import error. After installing, a running plugin restarts by itself; otherwise **Restart plugin** is offered. The Python packages box is unchanged.
- Dashboard: the Telemetry card shows the GPUs of connected cluster workers (utilisation, VRAM, temperature, labelled with the worker name) under this host's gauges, only while workers are connected.
- Settings → Token usage: Period, Refresh and Reset counts sit in a toolbar at the top, the card is full width so every table column shows, and "No requests recorded yet in this period." is shown inside the table.
- Cluster: the Windows PowerShell and Command Prompt **Copy command** one-liners download `anvil-worker.bat` and `anvil-worker.ps1` into `%USERPROFILE%\Anvil-Worker` (created if needed) and run from there instead of `%TEMP%`, so the worker installs into that folder.

## v1.6.1c

- Windows worker: setup no longer looks stuck after "Joining ...". The installer script (`anvil-worker.ps1`) captured everything the worker agent printed, including the cache-folder and autostart questions and the llama.cpp download progress. The agent now runs attached to the console, so its output and questions show live, and the script still gets the agent's exit code. `PYTHONUNBUFFERED=1` is set for the agent.
- Windows worker: the worker now lives in the folder `anvil-worker.bat` was started from, not in `%LOCALAPPDATA%\Anvil-Worker`. That folder holds the portable Python, `anvil_worker.py`, config.json, logs, the rpc-server download and the default RPC cache (unless you pick another folder). If `anvil-worker.ps1` is missing next to the .bat, it is downloaded into that same folder. The copied PowerShell/cmd commands from the Cluster tab save the script in `%TEMP%`, so they use the current folder instead. The logon task's launcher sets `ANVIL_WORKER_HOME` to the worker folder. Existing installs: if there is a config.json in the old `%LOCALAPPDATA%\Anvil-Worker` and none in the new folder, it is copied once so the worker keeps its id and secret; the old folder is left as it is. Uninstall on Windows now removes only the worker's own files, not the whole folder. Linux is unchanged. Worker agent 1.3.1.

## v1.6.1b

- Plugins: **Installed** plugins in Settings → Plugins are full-width, single-column cards again, as in v1.6.0, without the grid and without "Show more". The on/off toggle slider stays, always on the right of the title row. The 4-then-"Show more" grid is now only used for the Catalogue.

## v1.6.1a

- Plugins: secret settings in a plugin's Settings form now show a masked box. It shows dots (••••••••••) when a value is saved and is empty when nothing is saved; the saved value is never sent to the browser on load. Typing a new value and pressing **Save** still replaces it.
- Plugins: new manifest options for secret settings, `"generate": true` and optional `"generate_prefix"`. With them set, a **Generate** button appears next to the box. It creates `prefix + secrets.token_urlsafe(32)` on the server, saves it straight away and notifies the plugin with the usual `settings_changed` event, the same as Save. If a value already exists, you are asked to confirm first. **Copy** (shown when a value is saved) copies the value to the clipboard without showing it on screen; on plain http on the LAN it uses a hidden textarea, because `navigator.clipboard` needs https. **Clear** removes the saved value after a confirmation. The three routes (`POST /api/plugin-manager/<id>/settings/<key>/generate`, `/copy` and `/clear`) need the same sign-in as the other plugin settings routes, only work for settings declared `"type": "secret"`, and never log the value.
- Plugins: `ctx.models()` now reports `type: "llm"` only for GGUF language models (not mmproj or projectors). Image and diffusion checkpoints (safetensors, `.ckpt`, flux, wan, `diffusion_pytorch_model`) are `"image"`. VAE, taesd, text encoder, decoder and LoRA companions and projectors are the new type `"other"`. Embedding models stay `"embedding"`. Before, companions and diffusion files could be listed as chat models, for example by the Ollama API plugin.

## v1.6.1

- Notifications (LDP-108): the llama.cpp notice's **Hide for…** menu no longer closes or resets while you use it. The updates list is only rebuilt when the notices actually change, and never while the Hide-for control is focused.
- Settings (LDP-111): the tab bar now spans the full width of the page, with tabs sharing the space evenly. On phones it still scrolls sideways.
- Plugins (LDP-112): **auto-update**. **Settings → Plugins** has an **Updates available** section and an **Auto-update plugins** switch (off by default). With it on, Anvil checks the catalogue every 6 hours and installs signed updates. An update is held for you to review when it changes the plugin's tier, its trust (signer), or asks for new permissions. The Plugins tab shows a badge with the number of updates waiting. **Check now** checks straight away. API: `GET /api/plugin-manager/updates`, `PUT /api/plugin-manager/auto-update`, `POST /api/plugin-manager/auto-update/run`.
- Plugins (LDP-113): plugin cards use toggle sliders for on/off and for yes/no settings. The MCP panel was tidied: hint text wraps, a **Servers** heading, a clearer **+ Add server** button, switches in the form and compact server buttons. The **catalogue** now looks like the model Marketplace: a responsive grid of small cards (name, version, Signed/Free/Pro badges, short description, permissions, Install / Installed / Update), with 4 shown first and **Show more**. The "from <repo>" label and Refresh stay. Installed plugins use the same grid and Show more; an expanded plugin spans the full width.
- Plugins (LDP-113): **firewall helper for plugin ports**. When a plugin that listens on the network (for example the Ollama API plugin) is turned on, Anvil checks whether ufw is blocking its port. If it is and Anvil runs as root (or has passwordless sudo), it adds `ufw allow from <your LAN subnet> to any port <port>`, never from anywhere. Otherwise the plugin card shows a warning with the exact command and a **Check again** button. The command is also available as `sudo bash deploy/anvil-plugin-port.sh PORT [tcp|udp] [SUBNET]`. The subnet is worked out from this machine's default network interface. Plugins can declare their ports in `plugin.json` (`"ports"`, see the plugin spec, section 5.9).
- Image generation (LDP-107): **LoRA support**. The Image Generation tester has a **LoRAs** section with:
  - a picker for the LoRAs in the server's LoRA folder, a toggle and a strength slider (−1 to 2) for each, up to 6 at once, and a hint when the combined strength is over 2.0;
  - an info card per LoRA (base model, trigger words, your notes), with **Add to prompt** for its trigger words and a warning when its base model doesn't match the loaded model;
  - upload by drag and drop or file picker (in 32 MB chunks, up to 8 GB, with progress);
  - download from a Civitai or Hugging Face link. A Civitai API key can be saved for downloads that need one. It stays on the server and is never sent back to the browser.
  - a **Clip skip** setting.
  Active LoRAs are added to the prompt as `<lora:name:weight>` and the server gets `--lora-model-dir`. The LoRA folder is set per image server (**LoRA folder**), and defaults to `loras` in the models folder. API: `/api/loras`, and `loras` / `clip_skip` on the image test endpoint.
- Downloads: new optional **download proxy** (HTTP, HTTPS or SOCKS5, with optional username and password) used for Marketplace and LoRA downloads. The proxy address and password stay on the server. SOCKS5 needs the `socksio` package, which the update installs.
- Marketplace: LoRA files on Hugging Face get an **Add to LoRAs** button, which downloads them into the LoRA folder. LoRA folders are no longer listed as models in the Library.
- Image sizes: new 4K (3840×2160, 2160×3840) and social media presets: square 1080, portrait 4:5, Story/Reel 9:16, 16:9 landscape and link preview 1.91:1. They are labelled with the platforms they suit. Sizes that aren't a multiple of 64 are generated at the nearest multiple of 64 with the same shape (for example 1080×1080 generates at 1088×1088). Image servers accept widths and heights up to 3840.
- Settings → Engines: the **Multi-Modal Engines** layout was tidied. Cards no longer stretch to match their neighbours. Image Generation spans the full width, with settings on the left and the tester on the right on wide screens. The Timeout help sits under the Timeout field, and spacing is tighter. On phones it is one column.
- Server settings (LDP-88): new **Speed** section in Advanced.
  - **Op offload**: Auto, On or Off. Auto passes `--no-op-offload` when a model is split over cluster (RPC) workers and some weights stay on the CPU (fewer layers offloaded than the model has, experts kept in RAM, or a tensor override to CPU). This stops prompt processing from sending weights over the network. On keeps the llama.cpp default, and Off always passes the flag.
  - **Tensor overrides** (`-ot` / `--override-tensor`, for example `exps=CPU`).
  - Each flag is passed only when the installed llama-server lists it in `--help`, and a flag already in Extra flags always wins. `--n-cpu-moe` was already in the MoE options.
- Server settings: **N-gram lookup decoding**, per server. Passes `--spec-type ngram-cache` with a per-server lookup cache file (`--lookup-cache-dynamic`). The cache folder can be set, and defaults to `ngram-cache` in the data folder. If the installed llama.cpp core doesn't support it, the setting is kept, a note shows in the section, and the log says why it was skipped.
- Server settings: **Engine** switch per server, between **llama.cpp** (default) and **Basalt** (github.com/jesdga95/basalt).
  - Basalt is an OpenAI-compatible engine for NVIDIA Blackwell GPUs (compute capability 12.x) that runs its own `.basalt` model packs.
  - Selecting it shows what this host is missing, if anything: Blackwell GPU, NVIDIA driver R580+, glibc 2.38+ and Python 3.12+.
  - **Install Basalt** downloads the latest release archive for this platform into the data folder, with a Python venv for its server.
  - A Basalt server is started with `basalt serve` on the server's port and context, with the inference key passed through a key file, and is stopped, logged and health-checked like llama-server.
  - `.basalt` files now show up in the Library.
  - Cluster (RPC) splitting, MoE and chat template options are llama.cpp only.
  - API: `GET /api/basalt/status`, `POST /api/basalt/install`.
- Cluster: workers now update rpc-server themselves when the master's llama.cpp build changes. On the next heartbeat after the change, the worker downloads the master's build, restarts rpc-server on it and shows the result on the Cluster page. It waits while rpc-server is in use, retries a failed update after an hour, and can be turned off with `"rpc_auto_update": false` in the worker's config.json. Worker agent version is now 1.3.0; older workers need setup run again once to get this.
- Cluster: the dashboard **Telemetry** card has a **Source** dropdown when cluster workers exist. Choose a worker to see its CPU, RAM and per-GPU utilisation, VRAM and temperature.
- Cluster: **Copy model** on each worker copies a GGUF model (all of its split parts) from the master's Library to the worker's models folder (`<worker data folder>/models`), with a progress bar and Cancel. The copy is streamed over the worker's authenticated connection, resumes if interrupted, checks free space first, and skips files that are already there. Needs worker agent 1.3.0.
- Token usage (Pro): every chat completion through Anvil-LLM records its prompt and completion tokens (and image requests are counted) in a local database. **Settings → Servers & API → Token usage** shows totals for today, the last 7 days and the chosen period. Pro also shows per-day and per-model tables. **Reset counts** clears them. API: `GET /api/usage/tokens?days=N` (the breakdowns are only included on Pro, feature `token_tracking`), `DELETE /api/usage/tokens`.

## v1.6.0

- Plugins: new plugin system. Plugins are folders in `data/plugins/<id>/` with a `plugin.json` and a `backend.py` (`async def setup(ctx)`), and are managed in the new **Settings → Plugins** tab: on/off switch (asks you to confirm the plugin's permissions first), settings form built from the plugin's settings list (secrets are never sent back to the browser), logs, restart, the plugin's own panel, optional Python packages (installed into the plugin's own folder), and uninstall (optionally with its data). **Rescan** picks up plugins copied into the folder by hand.
- Plugins: every plugin has a `plugin.sig` (Ed25519 signature over the SHA-256 of each file). Anvil-LLM only contains the public key. The signature is checked when a plugin is installed and again every time it starts. Unsigned plugins, and plugins whose files were changed after signing, can still be installed by hand after a large "Not approved by Anvil" warning, are marked in the list, and always run as Free. Pro plugins need a Pro licence; plugins signed by someone other than Anvil are Free only.
- Plugins: the **catalogue** lists plugins from the Anvil plugins repository (`index.json`). Only signed entries are shown; download size and SHA-256 are checked, and the signature is checked again on install. Updates show an **Update** button. You can also install a zip named `<id>_free.zip` or `<id>_pro.zip` (a browser's " (1)" suffix is ignored); zips with links, paths outside the plugin folder, the wrong top folder, or a tier that doesn't match the name are refused.
- Plugins: plugin API (`ctx`): settings, key-value storage and a data folder, logging, a web router mounted at `/api/plugins/<id>/` (public routes under `/api/plugins/<id>/public/` need the `routes.public` permission; everything else needs sign-in), events (`server_started`, `server_stopped`, `server_failed`, `model_loaded`, `settings_changed`, `licence_changed`), `await ctx.models()`, chat and embeddings through Anvil's own servers, server status/start/stop/switch, tools for models, background tasks with restart back-off, extra HTTP/TCP listeners, subprocesses and outbound HTTP (each behind a permission). A plugin that throws, fails to load or takes too long to start is marked Failed and the rest of Anvil-LLM keeps running. Plugins are stopped cleanly on shutdown.
- Plugins: the existing **Ollama API** plugin (`ollama_api`) loads and runs unchanged.
- MCP: new built-in **MCP** plugin. Anvil-LLM connects to MCP servers by URL (streamable HTTP, or SSE for older servers) or runs a local stdio MCP server command on the Anvil host. Headers and environment values are stored as secrets. Failed servers reconnect with back-off. Their tools are offered to models on `/v1/chat/completions`: **Settings → Plugins → Plugin tools** chooses Only when the request asks (`"anvil_tools": true` or `X-Anvil-Tools: on`, the default), Always, or Never. Anvil runs the tool calls (up to 8 rounds) and returns the final answer; tools not marked read-only only run if **Allow tools that change things** is on. Requests that bring their own `tools` keep working as before. `GET /v1/anvil/tools` lists the tools on offer.
- Settings: split into tabs: **General** (Licence, Appearance, Supervision, Backup), **Security** (Access & Security, Web interface, Inference key, Status key, TLS), **Updates** (Updates, Update channels), **Servers & API** (Unified router, Switching, Storage, GGUF-Radar, Log management, MQTT, Generated config), **Engines**, **Plugins** and **Advanced** (Danger zone). On phones the tab bar scrolls sideways. Deep links and notifications still open the right card.
- Licence: Pro features are enforced by the server as well as the UI. On Free, standby models, auto-failover, tensor split, main GPU and per-GPU placement are ignored when a server starts (they stay saved, so they come back with Pro), the model swap endpoint refuses, and only one llama server can be created (image servers don't count).
- Licence: the licence expiry is now checked in the background every 5 minutes, offline. A warning banner and notification appear 14, 7, 3 and 1 days before a Pro licence or trial ends. When it ends, Anvil-LLM switches to Free and gracefully stops llama servers beyond the Free allowance (the primary server keeps running, nothing is deleted) and stops Pro plugins. When you add a renewed key, the stopped servers start again. `GET /api/license` has a new `notice` field.
- systemd: on Linux, when running as a service, Anvil-LLM installs `graceful-shutdown.conf` (stop waits at most 15 seconds), `keep-llama.conf` and the new `anvil-name.conf` (service description "Anvil-LLM" instead of "LLM Dash") into `/etc/systemd/system/<unit>.d/` and reloads systemd, if it can write there. Otherwise the log says so, and `sudo bash deploy/install-systemd-dropins.sh` does the same by hand. The unit file name does not change.
- README brought up to date.

## v1.5.10j

- Server settings: tidied layout. The panel (and the Add form, which uses the same panel) now has the everyday settings at the top in four sections, in this order: **Model**, **Performance & GPU**, **Cluster workers**, **Context & chat defaults**, then **Network**. Everything else is in one collapsed **Advanced** drawer (renamed from "Advanced & GPU Settings"), with collapsed sub-sections **Long context & parallel slots**, **GPU tuning** (Flash Attention, power limit, MoE), **Chat template**, **Failover & standby** and **Extra flags**. **Cluster workers** moved out of Advanced and sits straight after Performance & GPU; it is still Pro only and only shows when cluster workers are available, so Free users never see it. Empty sub-sections hide themselves, and on narrow screens the fields stack in one column. All setting IDs, saved settings and the Image server view are unchanged.
- Server settings fixes: "Auto-failover if this instance fails" now says "...if this server fails". On Free, GPU Assignment, Main GPU and Tensor split are now all shown greyed out with a PRO badge inside the server settings panel (before, GPU Assignment was hidden while the other two were greyed). Half-width fields fill their row properly. The Thinking / Reasoning checkbox and Template thinking now point to each other. Hints are shorter: llama.cpp flag names (`--rpc`, `--main-gpu`, `--tensor-split`, `--flash-attn`, `--cpu-moe`, `--chat-template`, and so on) moved into the "?" tooltips, so nothing is lost.
- Notifications: llama.cpp update notices have a **Hide for…** control: 24 hours (default), 1 hour, 3 days, 7 days, or a custom number of hours. While snoozed, every llama.cpp update notice is hidden, even if a newer build comes out, and the notice comes back by itself when the snooze ends. Before, dismissing a notice only hid that one version, so the next llama.cpp build (several a day) brought it straight back. The snooze is saved in this browser next to the dismissed notices and is per component, so other update notices are not affected. Settings → Updates & Core Sync has a new **Update notice snooze** section, where **Default "Hide for…" length** sets the preselected choice. Clearing notifications works as before.
- Sign-in: new Settings → Access & Security option **Stay signed in for**: 1 day, **7 days** (default), 30 days, 90 days, or Never expire. Before, sign-ins always lasted 14 days and never renewed. Sessions now slide: while you keep using Anvil-LLM, the expiry is pushed forward to the full length once the session is past its first day (or past its first half, for 1-day sessions), so you stay signed in as long as you use it. The database is written at most about once a day per session, not on every request. Existing sessions keep working and are never shortened; the new length applies to new sign-ins and renewals. Never expire uses a very long session (10 years); browsers keep cookies for at most 400 days, so the cookie is refreshed while you use Anvil-LLM. Logging out still deletes the session.

## v1.5.10i

- Server settings: new **Chat template** section (Advanced & GPU Settings). Choose **Built-in (from model)** (the default, no flag: llama-server uses the template stored in the GGUF), one of llama.cpp's named templates (`--chat-template NAME`, for example chatml or llama3), or **Custom file…** to upload a `.jinja`, `.jinja2` or `.txt` template (`--chat-template-file`). Uploaded templates are kept in a `chat-templates` folder in Anvil's data folder; files can be listed, replaced and deleted, and deleting one that a server uses asks first. **Template thinking** Auto / On / Off passes `--chat-template-kwargs '{"enable_thinking":true|false}'` (Auto passes nothing); the existing Thinking / Reasoning checkbox still controls `--reasoning-budget 0`, and a note warns when the two disagree. If Extra flags already contain `--chat-template`, `--chat-template-file`, `--chat-template-kwargs` or `--reasoning`, the Extra flags win and Anvil does not add its own. The choice is saved with the server (and syncs with the server cards) and applies on the next start.
- Cluster page: each worker has a **Clear cache** button. It asks for confirmation and warns that any model using this worker will stop and the next load will re-upload the whole model. The master queues the command and sends it in the worker's next heartbeat reply. The worker stops rpc-server, empties its RPC cache folder (only that folder: it never follows links out of it and refuses a drive root, the worker home folder or a folder holding llama.cpp programs), starts rpc-server again and reports done or failed with the freed size. The worker's RPC column shows pending, clearing, done (freed X), failed, or "update the worker to use this" for older workers (worker agent 1.2.0 or newer is needed). A clear started on the worker itself also shows there.
- Cluster worker: new command `anvil-worker cache-clear [--yes]` and menu option 8 "Clear the RPC cache" (Windows: `anvil-worker.ps1 -Command "cache-clear"`, or menu 8). If the worker runs in the background it does the clear; if it is not running, the cache is emptied directly unless something is listening on the rpc-server port. Worker agent version is now 1.2.0.
- Cluster page: the **Used by** column now shows the server's loaded model (short GGUF name), its state (Loading, with the load stage, or Running) and live request stats for that server: prompt reading speed (tok/s), generation speed (tok/s), tokens generated so far in the current reply, and context used / total. These are the same numbers as the live stats on the Servers card (llama-server `/metrics` and `/slots`). If `/slots` is off, the context line says it is not reported. It refreshes at the Cluster page's existing rate and wraps on phones.

## v1.5.10h

- Cluster worker (Windows): fixed cmd windows repeatedly opening and closing after v1.5.10f. The background worker was started without a console, so rpc-server and every helper command opened its own window. The worker now starts with a hidden console, and all child processes are created with no window.

## v1.5.10g

- Cluster worker: you can now choose which drive or folder holds the RPC tensor cache, so it no longer has to fill the C: drive. Setup asks "RPC cache folder [<current>]" after joining. On Windows it lists the fixed drives with their free space (for example "C: 51.0 GB free, D: 1450.0 GB free") and suggests the drive with the most free space, as `<drive>:\Anvil-Worker\rpc-cache`. Type a path, or just a drive letter such as `D`. Press Enter to keep the current folder. With no terminal, or when nothing is typed, the current folder is kept. `--cache-dir PATH` on setup (Windows installer: `-CacheDir PATH`) answers without the prompt.
- Cluster worker: new command `anvil-worker cache-dir [PATH] [--move]`. With no PATH it shows the current cache folder and size, the free space on that drive, and where llama.cpp downloads go. With a PATH it checks the folder (creates it, checks it is writable, warns if the drive has less than about 20 GB free), saves it in config.json as `rpc_cache_dir`, offers to move the existing cache (or moves it with `--move`), and restarts the worker so rpc-server uses the new folder. Menu option 7 "Change cache/data drive" does the same step by step. On Windows: `anvil-worker.bat -Command "cache-dir"` and `anvil-worker.bat -Command "cache-dir D:\Anvil-Worker\rpc-cache --move"`.
- Cluster worker: downloaded llama.cpp builds follow the same drive. They go in a `llama` folder next to the chosen cache folder (saved as `data_dir` in config.json). When you change the folder, the worker offers to move the existing llama.cpp files too and updates the saved rpc-server path. config.json and the agent script stay in the home folder (`%LOCALAPPDATA%\Anvil-Worker` on Windows). Uninstall does not delete a cache or llama.cpp folder on another drive; it tells you where it is.
- Cluster page: each worker's RPC column shows the worker's cache folder and size, as the worker's own status page already did.

## v1.5.10f

- Cluster worker: setup no longer installs autostart (the Windows logon scheduled task `Anvil-Worker`, or the Linux systemd service) by itself. It now asks "Start the worker automatically when you log in? [y/N]" (default No). Use `--autostart` or `--no-autostart` to answer without the prompt; `--no-service` still works and means no. With no terminal and no flag, the answer is No. If you re-run setup on a PC that already has the logon task and answer No, setup removes the task.
- Cluster worker: when autostart is not chosen, setup still starts the worker in the background for this session. It is detached, so it keeps running when the setup window closes. After a reboot or log-out, start it again with `anvil-worker run` (on Windows, `anvil-worker.bat -Command run`). After setup installs a new rpc-server, it restarts that background worker, and if it cannot find the process it tells you to restart it yourself.
- Cluster worker: new command `anvil-worker autostart on|off|status`. `off` removes the logon task (Windows) or disables the systemd service (Linux) without stopping a worker that is running now. Menu option 6 does the same, and so does the Windows installer (`anvil-worker.ps1 -Command "autostart off"`, or menu 6, plus `-Autostart` / `-NoAutostart` for setup).
- Cluster worker (Windows): new logon tasks are registered for the current user only, so that user can remove them without an administrator terminal. If the task cannot be created, a launcher is added to the user's Startup folder instead. If an older task cannot be deleted ("Access is denied"), the worker says so and tells you to run `schtasks /Delete /TN Anvil-Worker /F` from an administrator terminal.

## v1.5.10e

- Servers: loading a model onto cluster (RPC) workers now shows what is happening instead of looking hung. The server card shows the load stage (starting, connecting to workers, uploading model to workers, loading layers, warming up) and a progress bar. While the model uploads, each worker shows how many MB have been sent, the speed in MB/s and the time left. After a worker cache clear the first load re-sends the whole model, which can take minutes. The same load finds the exact per-worker share in llama-server's log when it prints it; until then the figure is labelled "up to" the full model size. A warning appears if no data moves to a worker for 30 seconds during upload. If a worker already has the model cached, the row says so and nothing looks stuck at 0%. Bytes sent are read from the kernel's per-connection counters for the llama-server process (`ss -tin`, no root needed); if `ss` is not available you still get the stage text. The stage is also in `/api/servers` under `load`. Nothing is tied to a particular worker or machine.

## v1.5.10d

- Telemetry: the Prompt Processing meter no longer reports inflated tok/s (for example 5,656 when llama-server itself logged about 1,000). The live rate now uses only tokens that were actually evaluated — `/metrics` `prompt_tokens_total` already excludes cache hits — divided by the server's prompt eval time (`prompt_seconds_total`), which is the same basis as the log's "prompt eval time" lines. Cached tokens from a resubmitted chat are ignored, and a whole prompt-eval finishing between two polls is no longer divided by the short poll interval. Token Throughput uses the same eval-time method (`tokens_predicted_total` / `tokens_predicted_seconds_total`) so generation speed cannot be inflated the same way.

## v1.5.10c

- Telemetry: the Prompt Processing and Token Throughput meters now show a live tok/s reading while a request is running, taken from llama-server `/metrics` and `/slots` (and from the in-flight request tracker if those gauges are sitting at zero mid-request). When nothing is running, the meters keep the last reading instead of dropping to 0.0. The in-flight row's "on …" label now shows where the model is actually running — the RPC worker's name, or RPC GPU, or CPU + RPC when some layers stay on the host — rather than only the server name.

## v1.5.10b

- Servers: each running llama-server card now shows live stats from llama-server itself — prompt reading speed, generation speed, tokens in the current reply, prompt-processing progress, context used versus the context window (n_ctx), and busy/idle status for each slot. Figures refresh every couple of seconds while the Dashboard is visible, and the row is hidden if `/metrics` or `/slots` is not available (for example a server started without `--metrics`, or with `--no-slots`). Diffusion and emulated servers are unchanged. Works with cluster RPC workers; nothing is hard-coded to a particular machine.

## v1.5.10a

- Cluster: the Workers table now shows the loaded model under Used by when a worker is lending its GPU over RPC to a server on the master (server name, then the model in bold). Worker-hosted endpoints were already listed in Hosted model; this covers the RPC case. The worker count in the header is unchanged.

## v1.5.10

- Updates: the Check for Updates action now recognises llama.cpp version lines such as `version: 1.1.0-dev (build 12774, …)`, so the Update llama.cpp button appears when a newer nightly (or stable) build is available. It previously only understood `b12774` or `version: 12774`, treated the current install as having no build number, and hid the button even when an update existed.

## v1.5.9z

- Split GGUF models (files named like `…-00001-of-00003.gguf`, including inside a quant folder such as `Q4_K_M/`) now show as one model. In the marketplace, one row lists the base name, the quant, the number of parts and the total size, and the VRAM fit badge uses that total. One Download button fetches every part into the same folder, with combined progress; cancel and resume apply to the whole set. GGUF-Radar checks part 1 (the file with the metadata). The library also shows one entry, using the total size; later parts are hidden. If a part is missing, a warning is shown and the server cannot be started until the set is complete. Deleting the model removes every part (after the usual confirmation). Copy to Local copies every part too. Ordinary single-file models are unchanged. Cluster copy-to-worker is not in this build and still needs to copy every part when that feature lands.

## v1.5.9y

- Marketplace: a **File type** toggle lets you switch between GGUF (unchanged) and **Image models (safetensors)**. In image mode, Hugging Face is searched for image-generation repos so single-file checkpoints such as LUSTIFY, bigASP and Comfy-Org Z-Image-Turbo show up when you search by name. File lists show `.safetensors` (and `.sft`) sizes, skip sharded LLM weights (`model-00001-of-00005`) and unused diffusers folders (`unet/`, `text_encoder/`, and so on), and still show known companions such as `ae.safetensors` or a Qwen text encoder. Downloads go into the main models folder and keep the existing header check. GGUF-Radar still applies only to GGUF files. ModelScope, Ollama and custom catalogs stay GGUF-only.

## v1.5.9x

- Image sizes: clients such as Boris can GET `/v1/images/sizes` for the supported size presets (the same list as the Image Generation test box). The response includes the server's default size, the 2048 px limit, and that sizes are multiples of 64. The test-box dropdown now uses that shared list, so later sizes only need adding in one place. Auth is the same as the other `/v1/images` routes (the inference key, when it is enabled). The status key is unchanged.

## v1.5.9w

- Image generation: the default wait is now 90 minutes (5400 seconds), up from 30 minutes, so long CPU renders are less likely to hit a 504. The maximum is still 2 hours (7200 seconds); 0 still means wait as long as it takes. A saved setting of 0 was previously treated as the 30-minute default by mistake, and now correctly waits without a limit.
- Inference API key: a valid `anvil-sk-...` key may now read generated images without a dashboard login. Clients can GET (or HEAD) `/api/media/generated/recent` and `/api/media/generated/{category}/{filename}` only. The key cannot list all files, clear or purge them, or change settings. The status key is unchanged.
- Image Generation test box: CFG is now a slider from 1 to 15 in steps of 0.5, with the current value shown next to it. Picking a model still moves the slider to that model's default (for example 1 for Flux, 7 for Pony/SDXL). If you have not moved it, generation uses the same automatic default as before.

## v1.5.9v

- Telemetry: live stats, active requests and running-server status now refresh about every second, and cluster worker telemetry about every two seconds (workers also send a heartbeat every two seconds instead of ten). Refresh pauses while the tab is hidden. The interval lives in one place so a Settings control can be added later.

## v1.5.9u

- Settings: On/active status pills now use the same orange style as the Inference API Key card (Status key, Dynamic Model Switching, MQTT, TLS, Multi-Modal Engines including Image Generation, Text to Speech, Speech to Text and Embeddings, plus network-drive Mounted pills). They were grey because the orange style was tied only to the inference-key badge, while the other cards used a class with no matching style.

## v1.5.9t

- Settings: a read-only Status key so tools like Boris can read server, cluster and update status when login is required, without a browser session. Clients send `Authorization: Bearer anvil-st-...`. The key only allows GET (and HEAD) on `/api/servers`, `/api/cluster`, `/api/updates/status`, `/api/updates/anvil/status` and `/api/updates/overview`. It cannot change settings, start or stop servers, or reveal keys. A full API is planned later.

## v1.5.9s

- Telemetry: an always-on Network card sits directly above Prompt Processing, in the same strip layout. It shows live receive and transmit throughput for the Anvil host (sum of physical NICs, excluding lo, docker*, veth*, br-* and tailscale* unless those are the only interfaces), a sparkline auto-scaled to 125 MB/s for a 1Gb link and higher if needed, plus current, peak and last rates. Not tied to a running job.

## v1.5.9r

- Cluster tab: the Add a worker section now has one command box with Linux, Windows PowerShell and Windows Command Prompt buttons. The hint under the heading follows the selected platform, Show/Copy act on the visible command, and the last choice is remembered (Windows browsers default to PowerShell).

## v1.5.9q

- Windows worker installer: re-running `anvil-worker.bat` from its install folder no longer fails with "Cannot overwrite the item ... with itself". It only copies itself into the install folder when run from somewhere else.

## v1.5.9p

Feature: **RPC tensor cache** on cluster workers. `ggml-rpc-server` / `rpc-server` is started with `-c` (`--cache`) and `LLAMA_CACHE` set to the worker install's `rpc-cache` folder (`%LOCALAPPDATA%\Anvil-Worker\rpc-cache` on Windows, under the worker home on Linux). The directory is created up front (helps older Windows builds). The worker status page and CLI status show the cache path and size. Cache is on by default; set `"rpc_cache": false` in the worker config to turn it off.

Fix: **rpc-server "down / starting" while the master is using it.** The RPC server accepts one client. When the process is alive but the port refuses, resets, or already has an established connection, the worker reports **in use** (with the peer IP when known) and does not restart the process. The master's Cluster card and Test probe treat in use as healthy, including on an older worker that only reports `process: true` while a server holds the slot.

Feature: **Larger image size presets** in the Image Generation test box: 1024×1536, 1536×1024, 1280×1280, 1536×1536, and 2048×2048 (labelled "slow on CPU"). Existing defaults stay at 512×512. Init-image fitting now allows a 2048 px long edge (still rounded to multiples of 64). The API already accepted up to 2048 per side.

Feature: **Auto Pony quality tags.** When the selected or used image model name contains `pony` (case-insensitive), Anvil prepends `score_9, score_8_up, score_7_up, ` to the positive prompt and appends `score_6, score_5, score_4` to the negative prompt if those tags are not already present. Applied in `backend/media/prompts.py` from the shared image renderer, so `/v1/images`, the test generator, Open WebUI and OpenBot all get it. Settings toggle **Auto-add Pony quality tags** (default on).

Feature: **Worker failover** on the master. If a ticked RPC worker goes offline or disabled, or a running llama-server with `--rpc` exits, logs an RPC failure (`RPC handshake failed`, `Remote RPC server crashed`, and similar), or loses `/health` while a ticked worker is unreachable, Anvil restarts that server with the same model and settings, skipping the unreachable workers. Ticks in saved config are left as they are. The server is marked `degraded: running without <worker>`. Startup already skips unreachable workers and now also skips a version-mismatched build. When the worker's heartbeat is healthy again (RPC up or in use, matching build), a live server is not restarted mid-request; the server row shows **Worker back: restart to use it**. A per-server **Auto-rejoin workers when idle** option (default off) restarts only when there are no active requests. Failover and rejoin send an Anvil notification. Automatic restarts are limited to 3 in 5 minutes.

## v1.5.9o

Fix: **Cluster workers use the llama.cpp build actually running on the master.**

- The master was reporting the newest tag from the updater cache (`latest.json`, e.g. b12977) when `llama-server --version` looked like `version: 1.1.0-dev (build 12774, …)`. Workers then downloaded the wrong RPC server and the handshake failed (`RPC server version mismatch`). The reported build now comes from the core in `llama-core/current` (the running binary path and `(build NNNNN)` in `--version`); the cache is only a last resort.
- Workers install that exact tag (CUDA, then Vulkan, then CPU, same tag). A different nightly is no longer used as a silent fallback; setup fails with a clear error instead.
- The Cluster worker row shows `RPC version mismatch: master bNNNN, worker bMMMM` rather than Online when the builds differ. Handshake failures from the current llama-server log session appear on the Cluster card.

## v1.5.9n

Feature: **Worker-hosted llama-server.** A cluster worker can run its own `llama-server` alongside (or instead of only) rpc-server, and advertise it to the master as an OpenAI-compatible model.

- New `anvil-worker` menu option 5 and CLI subcommand `server` configure a local server: GGUF path (Windows paths may be pasted with or without quotes; the file must exist and end in `.gguf`), GPU layers (default 99), context size (default 8192), port (default 8081), optional display name (default: file name), and optional `--flash-attn auto`. Enable, disable, or remove is stored in `config.local_server`.
- The agent supervises `llama-server` / `llama-server.exe` from the same downloaded llama.cpp folder as rpc-server (including builds that renamed rpc-server to `ggml-rpc-server`). It binds to `0.0.0.0`, restarts on crash with backoff, and shows state on the local status page and in `/status` JSON.
- When `GET /health` succeeds, the worker heartbeat's `endpoints` is set to `{model, url: http://<worker-host>:<port>, api_key}` so the master's `/v1` router can reach it. The endpoint is cleared when the server is stopped or unhealthy. A random `--api-key` is generated and passed as `api_key`; the master already sends that key as `Authorization` when proxying (`_remote_key`).
- On Windows, enabling the server prompts for elevation and adds an inbound firewall rule for the chosen port (`Anvil-Worker llama-server`). A warning is shown that a local llama-server and an RPC split on the same GPU will compete for VRAM.
- The Cluster workers table has a read-only **Hosted model** column (name and URL). Master-side start/stop of the worker server is not in this release.

## v1.5.9m

Feature: **Flash Attention** as a per-server Auto / On / Off setting for llama.cpp servers (default Auto).

- Auto does not pass a flag, so existing servers keep their current start command.
- On start, Anvil reads `llama-server --help` and passes either `-fa on|off` / `--flash-attn on|off` (newer cores) or a bare `--flash-attn` (older cores). Off is skipped on older cores that have no off switch. A flag already typed in Extra flags wins.
- The setting is on the server's Advanced & GPU Settings panel, persisted with the other per-server options, and included in the start payload / `ServerStartBody` schema.

Feature: **Image jobs in Active Requests.** Running image generations appear in the telemetry / Dashboard in-progress list (the same `/api/requests/active` feed as chat), showing the image model name plus size and steps when they are known. Tracking already used by **Stop all jobs** is reused; chat and image counts are combined.

Feature: **Inline negative prompts** on every Anvil image path (OpenAI-compatible `/v1/images/generations` and `/v1/images/edits`, the Settings test generator, Open WebUI, OpenBot, and other API callers).

- If the prompt contains `-negative_prompt`, `--negative_prompt`, `-negative-prompt`, `--neg`, or `negative_prompt:`, the text after the flag (up to the next ` -flag` or the end) is used as the negative prompt and removed from the positive prompt.
- An explicit `negative_prompt` field in the request wins over the parsed value; the flag is still stripped from the prompt. Parsing runs on the server before prompt enhancement, so the chat model does not see the flag.
- The Telegram bridge is unchanged (that is Inky's).

Fix: **Newer llama.cpp RPC binary names.** Current releases (for example Windows CUDA b12977) ship `ggml-rpc-server.exe` / `ggml-rpc-server` instead of `rpc-server`. The worker now accepts both names when searching, chmod'ing and installing. After a successful download or when an existing binary is reused, `llama_build` and `rpc_server` are written to the worker config (previously a b12977 download could finish and still report "rpc-server not found" because the new filename was not recognised, so those keys were never saved).

## v1.5.9l

Fix: **Windows worker join command, Cluster card layout, and llama.cpp download.**

- The Cluster tab's Windows command is now a native PowerShell one-liner (safe to paste into PowerShell 5.1 or 7). There is a separate, labelled Command Prompt (cmd.exe) command — the previous `powershell -Command "..."` form expanded `$m` / `$p` too early when pasted into PowerShell.
- The Add a worker card wraps text, uses full-width command boxes and spaced labels (cluster CSS was trapped in an unclosed mobile `@media` query, so desktop used tiny default textareas). Copy fills the boxes without pressing Show first.
- The master no longer reports a fake llama.cpp build of `b1` (from `version: 1.1.1`). It now requires a 3–6 digit build number from `llama-server --version` or install metadata. Workers that are given a missing or invalid tag fetch the closest nightly (CUDA 12, then Vulkan, then CPU), warn that RPC versions should match, and print a clear error instead of joining silently without `rpc-server`. GitHub's `/releases/latest` (the v1.x tag, which has no binaries) is not used as the download source.


## v1.5.9k

Feature: **Windows cluster worker** so a Windows 11 PC (for example one with an RTX 3060) can join an Anvil-LLM master as an `anvil-worker`.

- New `deploy/anvil-worker.ps1` guided installer and `deploy/anvil-worker.bat` double-click launcher. Installs into `%LOCALAPPDATA%\Anvil-Worker`, uses an existing Python 3.8+ or a portable embeddable Python, fetches the agent from the master, downloads the official llama.cpp **Windows CUDA 12** `rpc-server` plus its **cudart** zip, adds Windows Firewall inbound rules for TCP 50052 and 50070 (elevation prompt), and starts the worker as a **logon scheduled task** (not a Windows service). Menu: 1 add to master, 2 remove, 3 uninstall, 4 status. Local status page stays on port 50070.
- `backend/cluster/agent.py` is cross-platform: Windows paths, MachineGuid, CPU/RAM via Win32 APIs, `nvidia-smi` telemetry (GPU name and VRAM), `rpc-server.exe`, process stop without `killpg`, and CUDA 12 asset picking. Linux behaviour is unchanged (CPU/Vulkan builds, systemd).
- Cluster tab shows a **Windows command** next to the Linux one-liner. The master serves `/cluster/anvil-worker.ps1` and `/cluster/anvil-worker.bat` (public, like the Linux installer).
- Note: splitting a model with llama.cpp RPC over a 1 Gbit LAN is often slow because tensors move across the network.

## v1.5.9j

Fix: **Settings sections start collapsed, and Clear closes the notifications box.**

- Licence, Appearance & Accessibility, and Access & Security were missing the `is-collapsed` class, so they opened fully whenever you opened Settings. Every Settings card now starts collapsed on page load. Previously opened sections are no longer restored from `localStorage`. Deep links (`#settings/updates-card`) and notification links still open the target section.
- Pressing **Clear** in the notifications box now closes the box after clearing the list.

## v1.5.9i

Feature: **Stop all jobs** on the Servers page. A red button on Inference Instances (with a confirm dialog) calls `POST /api/jobs/stop-all` and:

- Cancels every in-flight image generation the media service is tracking, marks those jobs cancelled, and cleans up their temp dirs.
- Finds leftover `sd-cli` processes from earlier runs (for example after an update restart, when the old process was reparented to PID 1). Matches the app's image engine binary under the configured data dir (`<data>/engines/image/`, not a hardcoded path) and only processes owned by the service user. SIGTERM, wait 3 seconds, then SIGKILL.
- Aborts tracked in-flight `/v1` chat and completion requests by closing their upstream HTTP streams. **Loaded llama servers are left running.**
- Returns counts (`image_jobs`, `orphan_sd_cli`, `chat_requests`) which the button shows in a toast. The request is short so it works on iPhone Chrome/Safari.

## v1.5.9h

Fix: **Flux (and other split-weight models) no longer run with CFG 7.** On Aibackend the built-in image engine ran Flux dev as `sd-cli --cfg-scale 7` with no sampler. CFG 7 is the old SD 1.5 default: for Flux it doubles the compute and degrades the picture. sd.cpp recommends `--cfg-scale 1.0` and `--sampling-method euler` (schnell also uses 4 steps).

- New `generation_defaults()` (`backend/models/diffusion.py`) applies the sd.cpp-docs values when the request leaves cfg / sampler / steps unset, or only sends the stock CFG 7 / 20 steps:
  - **Flux dev / Kontext:** CFG 1, euler, 20 steps.
  - **Flux schnell:** CFG 1, euler, 4 steps.
  - **SD3:** CFG 4.5, euler.
  - **Chroma:** CFG 4, euler.
  - **Z-Image-Turbo:** CFG 1, 8 steps; **Z-Image (base):** CFG 5.
  - **Qwen-Image:** CFG 2.5, euler.
  - **SDXL / SD 1.5 / SD2 Lightning, Turbo or Hyper:** CFG 1, euler, 8 steps.
- Used for the Image Generation test box and `/v1/images/generations` / `/edits`. The test box no longer injects CFG 7. A **CFG** field and a hint ("Flux: CFG 1 and euler applied automatically") show what will be used; suggested steps update when you pick a schnell or Turbo model if you haven't changed them.
- **Generated content is saved even if the client disconnects** (Chrome dropping the request or a proxy closing the connection). The render keeps running and the PNG is filed when it finishes (1.5.9g already did this for the HTTP wait timing out).

## v1.5.9g

Fix: **Image Generation no longer dies at a hidden 10–15 minute cap, and a late picture is not lost.** With Flux on CPU the tab could show "timed out after 600s" (or 900s, the previous engine wait) while stable-diffusion.cpp was still working; the result never appeared in the tab because the wait killed the HTTP request (and previously the process).

- New **Timeout (seconds)** field in Settings → Image Generation, next to Size and Steps. Default 1800 (30 minutes), maximum 7200 (2 hours), 0 means wait as long as it takes. Saved with the other media settings (`media_image_timeout_seconds`).
- That value is used as the HTTP wait around every image render: the Image Generation test box, `/v1/images/generations` and `/v1/images/edits`, and the image-server Test button. The sd.cpp process is no longer killed when the wait expires.
- If the wait still runs out, the API returns 504 `image_still_running` with a `job_id`. The tab keeps watching `GET /api/engines/image/jobs/{id}` (and Generated content as a fallback) and shows the picture when it is ready. The finished PNG is saved to Generated content.
- The shipped nginx config (`deploy/nginx-llm-dash.conf`) `proxy_read_timeout` / `proxy_send_timeout` is raised from 3600s to 7500s so a 2-hour wait can pass through nginx. **Aibackend is not changed automatically** — if its nginx still has a shorter timeout (or 600s), the HTTP connection can drop early; the tab should still pick up the finished image via the job / Generated content watch. Reload nginx there after copying the new values if you want the request itself to stay open for the full wait.

The LLM `/v1` proxy and embeddings client still use a separate 600s httpx timeout; that is not used for image generation. The frontend `fetch` has no AbortController cap of its own.

## v1.5.9f

Fix: **the Image Model card can switch T5-XXL (and other) versions.** 1.5.9e added the version dropdown to the server picker in `app.js`, but Ben's Flux "In use" view is the built-in Image Model card, rendered by `frontend/js/media.js`. That card had no variant dropdown and only showed Download on missing rows, so a present `t5xxl_fp16.safetensors` had no way to change to Q8_0.

- `renderRequirements` / `downloadControl` in `media.js` now match the 1.5.9e behaviour: a version dropdown on missing rows and on present / in-use rows with more than one variant, marked **in use** or **on disk**. Picking an on-disk file wires it into the built-in image engine immediately (`POST /api/media/image-model/companion`, so other slots are left alone). Picking a missing one shows Download; when it finishes that file is wired, not whichever match happens to be first. **Download all missing** uses each row's chosen variant. **Delete unused** asks first.
- **Use this model** passes any on-disk version already chosen in the dropdown, so it does not snap back to the first matching file.

## v1.5.9e

Feature: **switch component versions after one is already installed.** On 1.5.9c Ben downloaded the full T5-XXL fp16 (9.8 GB). The variant dropdown only appeared while a component was missing, so there was no way to change to the Q8_0 GGUF once fp16 was present.

- The image-model picker now keeps a version selector on a present / in-use row when more than one variant is known (T5-XXL and any other multi-variant slot). Options are marked **in use** or **on disk**.
- Picking a version already on disk wires it to the server's slot (`--t5xxl` and the other companion keys) immediately, with no download. Picking a missing one shows Download; when it finishes it is wired automatically.
- The previous file is kept. An optional **Delete unused** link asks for confirmation, then removes only that unused file (refused if a server still points at it).
- `GET /api/diffusion/components` reports `present`, `path` and `model_id` for each variant, looking at the usual `text_encoders/<author>/…` download path and the models library, so a file fetched on 1.5.9c is found. `already_present` on download uses the same search. Library delete also accepts `.safetensors`.

## v1.5.9d

Feature: **T5-XXL Q8_0 (GGUF) is offered next to the full fp16 file, and is the default.** On a CPU host the official `t5xxl_fp16.safetensors` is 9.79 GB; the city96 Q8_0 GGUF is 5.06 GB and is enough for Flux, SD3 and Chroma.

- The image-model picker already had a variant dropdown when more than one download is known. T5-XXL now lists **Q8_0 (GGUF, recommended for CPU)** first, then the full fp16 safetensors, then Q4_K_M (smallest). A short note under the Download button explains the size saving.
- **Download all missing** uses the default, which is now Q8_0 (or whichever variant you picked in the dropdown).
- Either file, once in the library, fills the `--t5xxl` slot and is wired in automatically. The city96 filename (`t5-v1_1-xxl-encoder-Q8_0.gguf`) is recognised as a T5-XXL encoder by name, even before the GGUF header is read.
- Hugging Face check (2026-12-05): `city96/t5-v1_1-xxl-encoder-gguf` / `t5-v1_1-xxl-encoder-Q8_0.gguf` is 5,061,584,064 bytes (`x-linked-size` and the tree API). The fp16 file remains 9,787,841,024 bytes. sd.cpp accepts a GGUF on `--t5xxl`; city96's llama.cpp tensor names work since [sd.cpp PR #654](https://github.com/leejet/stable-diffusion.cpp/pull/654) (merged July 2025).
- Tests: `tests/test_v159d_t5xxl_q8.py`.

## v1.5.9c

Fix: **image component downloads work for `.safetensors`.** On Aibackend, with the Flux model selected, the VAE (`ae.safetensors`), CLIP-L and T5-XXL Download buttons each failed with "Only .gguf model files can be uploaded." and **Download all missing** did the same.

- Root cause: the download engine (`backend/marketplace/downloads.py` `_start_download`) named the destination file with the *upload* sanitiser (`backend/models/uploader.py` `sanitize_filename`), which only accepts `.gguf` and renamed every file to `.gguf`. The file-type check on the Download request itself already allowed `.safetensors`, so only components in that format (VAE, CLIP, T5 fp16, Qwen-Image VAE, Wan VAE…) failed; `.gguf` components worked.
- `sanitize_filename` now takes the allowed suffixes and keeps the file's own extension. Downloads allow `.gguf` and `.safetensors`; the default stays `.gguf` only.
- Error messages are now accurate: "Only .gguf and .safetensors files can be downloaded / uploaded."
- **Upload Model accepts `.safetensors`** (image models, VAEs, text encoders) as well as `.gguf`. The server checks the safetensors header (and still checks GGUF headers for `.gguf`); the browser checks it before uploading.
- Tests: `tests/test_v159c_safetensors_components.py` (every component download path, the component endpoint, upload init/header checks).

## v1.5.9b

Fix: **an image server switched to another model no longer passes the old model's files to sd.cpp.** On Aibackend the server "Image" was switched from a Wan setup to SD1.5 but kept `sd_vae` = `wan_2.1_vae.safetensors` and `sd_t5xxl` = `umt5_xxl_fp8_e4m3fn_scaled.safetensors`. In *auto* mode any text-encoder field switched the launch to `--diffusion-model` (split weights) with no `-m`, so stable-diffusion.cpp had no main model to read and failed with "get sd version from file failed: ''" (HTTP 502 on Test and `/v1/images/generations`).

- `-m` vs `--diffusion-model` is now chosen by the model's architecture: SD 1.x / 2.x / SDXL always load with `-m`; split families (Qwen-Image, Z-Image, Flux, Chroma, HiDream, Wan, SD3) use `--diffusion-model` when their encoders are given; *diffusion* / *full* modes still force it (`backend/runner/diffusion.py` `plan_model_args`).
- Only companions the architecture uses are passed (`allowed_components` / `companion_fits` in `backend/models/diffusion.py`). Stale ones are ignored with a WARN log line and a notice on Test and image results; a missing stale file no longer blocks the start either.
- Changing a server's model in the editor (or assigning a model to it) clears companion files the new architecture does not use, with a short notice. The built-in picker already did this.
- The picker no longer lists Wan / Qwen / FLUX VAEs as an SD VAE: a companion only matches if the file is that component.
- An empty model path is refused with a clear 400 before sd.cpp runs.
- Tests: `tests/test_v159b_stale_companions.py` (the exact Aibackend config).

## v1.5.9a

Fix: **downloads show their finishing step.** On Aibackend a 4.36 GB text encoder (Qwen2.5-VL-7B) sat at "Downloading · 4.36 GB / 4.36 GB · 72 KB/s" with a full bar while the file was flushed, checked and moved into place.

- As soon as every byte is in, the job switches to `finalising` with `message` "Finishing… (verifying and moving into place)" and speed / average / ETA zeroed (`backend/marketplace/downloads.py`). Notifications, the Marketplace list and button, and the image-model / image-server companion downloads show that text instead of a speed.
- Flushing (`fsync`) and moving the file run in a worker thread, so they no longer freeze status polling; a move across filesystems falls back to copy-and-remove.
- The job is marked `completed` as soon as the file is in place; the library rescan runs afterwards in a thread instead of delaying it. The "Download finished" notice still fires once (acknowledged on the server and locally, as since v1.5.5).
- Tests: `tests/test_v159a_download_finishing.py` (single-connection and parallel downloads).

Fix: **downloaded image companions are used straight away.** On Aibackend Qwen-Image failed with `diffusion_missing_components` "Qwen2.5-VL 7B text encoder (--llm)" although the Download button had saved `models/diffusion/text_encoders/mradermacher/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf` and the picker listed it as found. The scanner and the download target already agreed; the cause was that companions (VAE / text encoders) were only wired into a server or the built-in engine when the model was picked and saved, so one downloaded afterwards was never passed to stable-diffusion.cpp.

- `backend/runner/diffusion.py` `fill_companions`: for every required companion with no file selected, the matching file in the models library is used at run time (generation, server start / Test preflight, `/v1/images`). A file you chose yourself always wins; *full* model mode adds nothing. No restart or re-save needed.
- A companion that really is missing is still reported (Aibackend's Qwen-Image VAE, for example).
- Tests: `tests/test_v159a_component_found.py` (the exact path and file name from Aibackend).

## v1.5.9

Stage 4c-5: **Cluster Control** (Pro). 1 Pro key = 1 master; workers are free and need no key. On Free the Cluster tab shows a "Pro feature" notice, the dashboard cluster API returns 403, workers cannot join, and servers start without `--rpc`.

- **Workers join with a token:** `GET /api/cluster` (workers, health, telemetry, events), `GET /api/cluster/token`, `POST /api/cluster/token/rotate`, `GET /api/cluster/join-command`, `PATCH`/`DELETE /api/cluster/workers/{id}`, `POST /api/cluster/workers/{id}/probe`. Agent-facing `POST /api/cluster/join` (join token), `/heartbeat` and `/leave` (per-worker secret, stored hashed in `DATA_DIR/cluster/workers.json`, 0600). Re-joining from the same machine keeps the worker id.
- **`anvil-worker` agent** (`backend/cluster/agent.py`, Python stdlib only; served by the master at `/cluster/anvil_worker.py`, installer at `/cluster/anvil-worker.sh`). Guided menu: 1 add to master, 2 remove from master, 3 uninstall, 4 status. Setup installs libraries (apt), downloads the **same llama.cpp build as the master** (the RPC protocol must match), runs `rpc-server` under a supervisor that restarts it, installs a systemd service (`anvil-worker`, own system user) and serves a local status page on port 50070 (`/` HTML, `/status` JSON).
- **Health:** online / RPC down / late / offline / disabled from heartbeats (every 10 s; late after 30 s, offline after 60 s; `ANVIL_CLUSTER_*` env overrides), plus TCP probes of `rpc-server`. Workers on a different llama.cpp build are flagged.
- **Distributed inference:** a server's settings get a **Cluster** section to tick workers. On start Anvil probes them and launches `llama-server --rpc host:port,…` (layers forced onto devices even on a CPU-only master; refused clearly if the core lacks RPC or Extra flags already has `--rpc`). Policy *skip* (default) leaves unreachable workers out; *fail* refuses to start. The card reads "Running · split over N workers".
- **Failure handling:** a monitor loop watches workers. When a worker a running server uses goes offline, reports rpc-server down, is disabled or removed, llama-server is stopped and either auto-restarted without that worker (skip) or left stopped and handed to failover (fail). Removing a worker in use asks first (409).
- **Routing:** workers can advertise OpenAI-compatible endpoints (e.g. their own llama-server); the unified `/v1` router lists them and routes to them when no local server serves that model, with a 10 s connect timeout and per-worker failure counts. Offline workers drop out of routing.
- **Cluster tab** in the dashboard: one-line install command, join token (show / copy / new), workers table with CPU / RAM / GPU / RPC / used-by and Test, Disable, Rename, Remove.
- **Pro gate:** `cluster_control` in `backend/licensing/gate.py` (one list for backend and UI). Backend: dashboard cluster endpoints answer 403 "Cluster Control is a Pro feature…"; `/api/cluster/join` and `/heartbeat` are refused (a worker joined under an expired licence is paused, and can still leave); `rpc_policy` *skip* starts on this machine only, *fail* refuses; `/v1` ignores worker endpoints; the monitor does nothing. UI (`featureAllowed("cluster_control")` from `/api/license`): the Cluster tab shows a "Pro feature" notice with **Open License settings** and a PRO badge, makes no cluster API calls, hides the server's Cluster section and sends no `rpc_workers`. The agent files stay downloadable.
- Tests: `tests/test_v159_cluster.py` (24 tests, mock workers, Pro granted with a throwaway signed key).

Fix: **video models are no longer offered as image models.** Picking Wan 2.2 I2V in the v1.5.7 image model picker made generation fail with "[E] Wan 2.2 I2V cannot be run with generate_image()". Video-only stable-diffusion.cpp families (Wan 2.x T2V / I2V / TI2V, LTX-Video, HunyuanVideo, Mochi, CogVideoX, Cosmos) are now detected by GGUF architecture or filename (`backend/models/diffusion.py`: `video_family`, `is_video_model`).

- The image model picker lists them greyed out as "Video model, not supported for images" (`video: true`, `selectable: false`); `POST /api/media/image-model` refuses them (400). The server model list marks them unselectable for image servers.
- Starting an image (diffusion) server with one, its preflight (auto-restore and Test), and `/v1/images/generations` / `/v1/images/edits` with `"model"` naming one all answer 400 with a clear message before sd.cpp is run.
- If a video model is already saved as the built-in image model, generation falls back to the best image model in the library and says so (`notice` in the response, a toast in the UI, a WARN log line, a notice under the picker and in the engine status). With no image model to fall back to it answers 400 with the message.
- Tests: `tests/test_v159_video_models.py`. Video generation itself is not supported yet.

Fix: **Notifications → Clear now sticks.** Recent Activity lived only in the page's memory, and Copy to Local re-announced every finished copy on each page load (the server keeps finished jobs; the browser forgot it had shown them), so cleared notifications and the bell badge came back after a reload.

- Recent Activity and Clear persist in the browser (`localStorage`); a reload shows the same list, and Clear in one tab clears other open tabs.
- Event notifications carry a stable key (`copy:<job>:<status>`) and are never re-added once cleared.
- Finished copies are acknowledged once, on the server (`POST /api/models/copy-local/jobs/{id}/ack`, shared by every device; `acknowledged` in the job list) and locally, the same way downloads have been since v1.5.5. The "Copied … to local disk" toast no longer repeats on reload either.
- The same message repeated (e.g. a recurring error) is counted (×3) instead of filling the list.
- Tests: `tests/test_v159_notifications.py`.

## v1.5.8

- **Licensing:** offline Ed25519 licence keys bound to the machine code (matches the standalone generator). Settings > Licence panel: status, machine code + Copy, activate key, remove key, **Deregister this machine** (gives a code for the seller and drops to Free). Trial keys show "Trial, N days left" (also in the header badge) and fall back to Free when they end, with nothing deleted. One feature gate (`backend/licensing/gate.py`, `featureAllowed()` in the UI). The old Free/Pro dev toggle is removed: the tier now comes only from a valid key. New requirement: `cryptography`. See `docs/LICENSING-PLAN.md`.
- The v1.5.7 media features all stay Free.

## v1.5.7

Stage 4c-4 (Media).

- **Image prompt modes:** `GET/POST /api/media/settings` (`enhance_enabled`, `prompt_mode` original|enhanced|advanced, `api_prompt_mode` original|enhanced, `enhance_model`). `POST /api/media/enhance` rewrites a prompt with the first running chat (non-embedding) llama-server (`chat_template_kwargs.enable_thinking=false`; `<think>` blocks, labels and quotes stripped). `/api/engines/image/test` takes `prompt_mode` + `original_prompt`. `/v1/images/generations` follows the API prompt mode (default Original → prompt sent unchanged, identical behaviour for existing clients); `revised_prompt` carries the prompt actually rendered.
- **Image model picker:** `GET /api/media/image-models`, `POST /api/media/image-model`. The built-in engine now stores companions (`engine_image_vae/clip_l/clip_g/t5xxl/llm`, `model_mode`) and builds the same `-m` / `--diffusion-model` + companion argv as diffusion servers (`diffusion.model_args_for`). Picking a model fills present required companions and clears ones the architecture doesn't use. Missing required companions → HTTP 409 `diffusion_missing_components` instead of an sd.cpp crash. Downloads reuse `/api/diffusion/components/download`.
- **img2img:** `init_image` (data URL / base64) + `strength` (0–1, default 0.75) + optional `image_mode` (auto|init|reference) on the image tester and `/v1/images/generations`; new `POST /v1/images/edits` (multipart or JSON). With no size given the output follows the source picture's shape (long side ≤ 1024, multiples of 64; PNG/JPEG/WebP/BMP headers read without Pillow). 20 MB limit.
- **Piper voice upload:** `POST /api/engines/tts/voices/upload` (name + `.onnx.json` validated: JSON object, `audio.sample_rate`, non-empty `phoneme_id_map`, `num_speakers`), `PUT …/upload/{id}?offset=` chunks (ONNX `ir_version` header checked on the first chunk), `POST …/{id}/finish` (`activate`), `DELETE …/upload/{id}`; `DELETE /api/engines/tts/voices/{id}` for local voices. Built-in voice names are protected; existing names need *Replace*. Multi-codepoint phoneme keys are stripped (Piper 1.2).
- **Generated content:** `backend/media/generated.py` — `GET /api/media/generated`, `/generated/recent`, `/generated/{category}/{name}`, `POST /generated/clear`, `/generated/purge`. Max age then size limit (oldest first), after every save and hourly (`LLM_DASH_GENERATED_PURGE=0` disables the loop). Image/TTS test boxes and `/v1` images/speech are saved when enabled.
- **Docs:** `docs/MEDIA.md` (prompt modes, img2img API, voice upload, audiobooks, voice training).
- **Downloads:** verified the v1.5.5 parallel resumable downloader (8 default, 1–16, `.part` + piece map resume, single-stream fallback, cancel) — no change needed.

## v1.5.6a

- Renamed the update rollback buttons: "Rollback llama.cpp" and "Rollback Anvil-LLM to vX".

## v1.5.6

- **MoE options (LLM servers, `[M]` models only):** `--cpu-moe`, `--n-cpu-moe N`, `--moe-cache-mib N`, `--moe-cache-cpu-share F`, checked against llama.cpp `b12774` (`common/arg.cpp`). Support is detected from `llama-server --help` (cached per binary); unsupported flags are disabled with a hint and never passed. The cache flags are skipped on CPU-only hosts. A flag typed in Extra flags wins. Servers with no MoE settings get exactly the same command as before, so re-attach still matches.
- **Tune MoE cache:** bundles llama.cpp's `scripts/moe-cache-tune.py` (unmodified, from `b12774`, MIT) under `backend/vendor/llama_cpp/`. `POST /api/moe/tune/{id}` runs it as a background job (6 llama-server runs, cancellable) and parses `recommended: --moe-cache-mib N --moe-cache-cpu-share S`; the UI shows it with Apply. Refuses while the server is running and on hosts without a GPU.
- **Update channels:** `GET/POST /api/updates/channels`. llama.cpp Stable/Nightly (newest `bNNNN` prerelease with a host asset) and Anvil Stable (`main`) / Beta (`beta`). `parse_version` understands `X.Y.Z-beta.N` (sorts below `X.Y.Z`); plain versions keep the old tuple shape. Missing beta branch → "No Beta builds are published yet". Switching channel clears the cached check.
- **Zero-downtime updates:** apply/rollback broadcast a `restarting` event on the telemetry WebSocket; the new `reconnect.js` banner polls `/api/health` and reloads on the new version. Updater restarts write a short-lived hand-off file so servers that were running (including diffusion servers) come back even with auto-restore off; a plain restart still honours the toggle. New `frontend/anvil-restarting.html` and an nginx `error_page 502 504` rule (manual nginx step; the updater does not change nginx).
- **Image Generation settings** are disabled with "Images are being served by <server>" while a diffusion server is running.
- **Diffusion component downloads:** `GET /api/diffusion/components` and `POST /api/diffusion/components/download` from a verified Hugging Face catalogue (Qwen-Image VAE, Qwen2.5-VL encoder, Flux `ae`, CLIP-L, CLIP-G, T5-XXL, UMT5-XXL, Wan VAE, Qwen3-4B), sizes checked with HEAD requests. Uses the Marketplace download engine (parallel, resumable, dedupes double taps) with `.safetensors` allowed for this path only; the public Marketplace stays GGUF-only. Files land in `<models>/diffusion/vae` or `/text_encoders` and are wired into the server card. HiDream's Llama-3.1 encoder is not in the catalogue yet (no verified source).
- **Diffusion server Test:** no longer calls the llama-server HTTP health check. Preflight returns 409 `diffusion_missing_components` listing what is missing; otherwise a 256×256, 4-step render is shown, or sd.cpp's stderr (up to 2000 chars). Start uses the same preflight, so "Ready" means the server can actually render. UMT5 files no longer count as T5-XXL.

## v1.5.5a

- **Server model picker was empty after the v1.5.5 upgrade** except for a raw model id marked "(unavailable)", even while the server was still running. After upgrading, `/api/models` re-read every GGUF header to add context-length metadata. On a NAS library that request could stall or fail; the Library loads models first and only then the configured-folder list, so both the picker and the folder table stayed blank (Marketplace destination folders were unaffected because they call `/api/models/folders` only). The current model is stored as a 16-character id, which then appeared as an orphan option.
- **Fix:** reuse the existing header cache (do not re-read every file on first listing), keep listing other models if one file fails, load configured folders even if the model scan fails, and resolve the current model by id or path so the dropdown shows its real name and every LLM GGUF (with favourite / capability markers). Diffusion models stay filtered out of llama-server pickers.
- **Update/rollback restart no longer hangs the dashboard:** after a successful rollback to v1.5.4m, uvicorn logged "Shutting down / Waiting for background tasks to complete" and never exited, so systemd never restarted the service and nginx returned 502. The updater now sends SIGTERM, then SIGKILL after 8 seconds (on a thread, so a frozen event loop cannot block it). Lifespan shutdown hooks are time-boxed and cancel long-lived background tasks (scheduler, MQTT, telemetry, auto-restore, downloads) so they cannot stall the restart; llama-server processes are still detached first (`KillMode=process`). A systemd drop-in (`deploy/llm-dash.service.d/graceful-shutdown.conf`) sets `TimeoutStopSec=15`. Used backup tarballs (`*.restored.tar.gz`) are ignored when choosing the next rollback archive.

## v1.5.5

Stage 4c-1 (fixes) + Stage 4c-2 (quick UX wins) in one release.

### Fixes (4c-1)
- **Download button feedback + no duplicates:** tapping Download switches the button to a spinning **Starting…** state and locks it (then **Downloading N%** while it runs). The server de-duplicates too: a second start for the same source/repo/file/folder — whether the first is still in its GGUF-Radar pre-flight or already downloading — returns the existing job (`"deduplicated": true`) instead of starting another copy.
- **"hooks.api is not a function" in the Download To / Save To pickers:** opening or reloading the dashboard on `#marketplace` ran the Marketplace's folder/source loaders before `initMarketplace()` had wired its API hook, so the folder picker showed the TypeError and stayed disabled. Marketplace API calls now wait for init, the picker reloads when a quant drawer opens with no folders, and a missing folder no longer blocks a download silently.
- **Marketplace mobile pass:** single-column cards, 44 px tap targets, 16 px inputs (no iOS focus zoom), `touch-action: manipulation`, Check/Download as a two-column row, long names wrap, quieter search (400 ms debounce, identical searches skipped, open quant drawers stay open, keyboard closes on Search), and the progress strip updates rows in place so a tap on Cancel is never lost to the 1-second poll.
- **"Download finished" only once:** each finished (or failed) download is acknowledged on the host (`POST /api/marketplace/downloads/{id}/ack`, shared by every device) and in `localStorage`, so reloads no longer replay the notice, the blocking "finalising" overlay is gone and the library refresh runs in the background.
- **Model RAM readout:** telemetry now counts llama-server processes re-attached after a zero-downtime update (the "Model mmap 0.0 GB" bug) and reports total resident memory (`model_rss_gb`) so `--no-mmap` / `--mlock` models show **Model RAM** instead of 0.
- **Cache-busting tied to the version:** HTML shells get `?v=<version>` on every CSS/JS reference at serve time (an outdated `?v=` is corrected), and ES modules under `/js` are served with version-stamped relative imports, so the whole module graph refreshes after an update and every module resolves to one URL. Strong ETags keep revalidation cheap.
- **Create Server uses the full settings panel:** the Add Server drawer now renders the same settings component as editing a server (model, preset, port, GPU, context + max pill, layers, threads, temperature, vision projector, thinking, power limit, extra flags, LAN bind, standby, Parallel Slots and RoPE/YaRN), so the two forms cannot drift.

### Quick UX wins (4c-2)
- **★ Favourite models:** a star on every Library row; favourites are stored on the host (`PUT /api/models/{id}/favourite`, `GET /api/models/favourites`), listed first in the Library and every model dropdown, and marked `[★]`.
- **Capability markers in model dropdowns:** `[T]` Thinking, `[#]` Code, `[V]` Vision, `[#%$]` Uncensored, `[C]` Chat, `[⚙]` Tools, `[E]` Embedding, `[M]` MoE, `[P]` Projector (from `detect_capabilities` and the paired mmproj).
- **Context length follows the model:** the slider cap is the model's trained context from the GGUF (`<arch>.context_length`) instead of a fixed 32,768, rising to `orig × scale` with RoPE scaling. A pill next to **Context Length** shows the max, and a warning appears when model + f16 KV cache (estimated from the GGUF's layers / KV heads / head size) would exceed the host's memory.
- **RoPE / YaRN settings:** RoPE scaling (model default / none / linear / YaRN), scale factor, YaRN original context and RoPE freq base in Advanced & GPU Settings. Picking YaRN fills the original context from the GGUF and sets scale = target ctx / native ctx. Values are validated numbers / a fixed word list passed as argv (`--rope-scaling`, `--rope-scale`, `--yarn-orig-ctx`, `--rope-freq-base`); a flag already in Extra flags wins.
- **Parallel Slots:** a dedicated `--parallel` setting with a hint showing the per-slot context.
- **Parallel multi-connection downloads:** the Marketplace downloader probes with a Range request, then fetches 32 MB pieces over 8 connections by default (Marketplace → **Connections**, 1–16, `download_connections` setting) written straight into the `.part` file. Pieces retry and resume after a dropped connection, signed CDN redirects are re-resolved when they expire, an interrupted download resumes its finished pieces when started again (even after a dashboard restart), and servers without Range support fall back to a single stream. Progress, ETA and Cancel work as before; the strip shows the connection count.
- The `/v1` memory guard uses the model's real KV-cache size per token when its header reports it.

### Image generation as a regular server
- **Diffusion servers in the Servers list:** Add Server has a **Server type** (LLM · llama-server / Image · Stable Diffusion). An image server has the same model dropdown, Start/Stop, rename/delete and settings drawer as an LLM server, with image defaults (steps, CFG scale, width/height, sampler, seed, negative prompt, weights type) and companion pickers (VAE, CLIP-L, CLIP-G, T5-XXL/UMT5, LLM text encoder such as Qwen2.5-VL). stable-diffusion.cpp still runs per request, so Start checks the binary and files and marks the server Ready; it binds no port, is saved and auto-restored like any server, and is never used for chat routing.
- **`/v1/images/generations` unchanged for clients:** requests go to the running image server (matched by `model` if given, else the first one) and use its model, companions and defaults when the request leaves them out. With no image server running, the old Image Generation engine settings are used exactly as before, so existing callers keep working. The response shape (`created`, `data`) is the same.
- **Diffusion models live in the main models folder:** the Library and pickers now also list `.safetensors` / `.ckpt` diffusion weights (HF transformer shards are skipped) and detect diffusion GGUFs (by `general.architecture` such as `flux` / `qwen_image`, or the file name), with a **DIFFUSION** pill and a `[D]` dropdown marker. Diffusion models are offered only to image servers and LLMs only to llama servers (also in **Load into**).
- **Old image-model folder still works:** files in `<data>/engines/image/models` are still listed. A **Move to main models folder** button (Library) moves them into `<models>/diffusion` when you click it — name clashes are skipped, never overwritten — and rewrites the Image Generation setting and saved image servers to the new paths (`GET /api/models/diffusion/legacy`, `POST /api/models/diffusion/migrate`).
- **Architecture + required components:** each diffusion model shows its architecture (SD1.5, SD2, SDXL, SD3, Flux, Chroma, Qwen-Image, Z-Image, HiDream, Wan) and the companions it needs (e.g. Flux: `ae` VAE + CLIP-L + T5-XXL; Qwen-Image: Qwen-Image VAE + Qwen2.5-VL), each marked ✓ present / ✗ missing in your models folders — in the Library, the image server's settings (missing companions are listed in the model dropdown, present ones are auto-filled), and on Marketplace cards for diffusion repos (`GET /api/models/diffusion/requirements?name=`).

## v1.5.4m

- **Kokoro TTS is installable and works alongside Piper:** Install & Configure with the **Kokoro** backend creates a private venv under `engines/tts/kokoro/venv` (`pip install kokoro-onnx soundfile`; `kokoro-onnx` bundles espeak-ng through `espeakng-loader`, so no system package is needed and it runs CPU-only), writes a `bin/kokoro-tts` launcher (`--model --voices --voice --speed --output`, text from stdin or `--text`), downloads `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the `thewh1teagle/kokoro-onnx` `model-files-v1.0` release and runs a test synthesis before reporting Ready.
- **Per-backend TTS state:** Piper and Kokoro now keep separate binary, model, voices and extra-args settings. Switching **Backend** no longer feeds Piper's binary or voice to Kokoro (the `kokoro failed … Terminated piper` error) or hides the voice dropdown. `can_install_binary` is true for both backends.
- **Kokoro voices:** the Voice dropdown lists UK English (Emma, Alice, Isabella, George, Daniel, Lewis) and US English (Heart, Bella, Sarah, Michael, Adam) voices. `POST /api/engines/tts/voice` saves the Kokoro voice instantly without switching back to Piper; `/v1/audio/speech` and `/api/engines/tts/test` use the active (or requested) Kokoro voice.
- **Backend dropdown persists immediately** and refreshes the panel, so the Voice list, Install button and path fields always match the selected backend.

## v1.5.4l

- **Piper 1.2.0 compatibility:** curated voice downloads are pinned to the Hugging Face `rhasspy/piper-voices` `v1.0.0` tag instead of `main`. The `main` branch added multi-codepoint diphthong keys (`aɪ`, `aʊ`, …) that Piper 1.2.0 rejects with "Phonemes must be one codepoint".
- **Defensive config sanitizer:** after a voice is downloaded, when a voice is activated, and again just before Piper runs, Anvil-LLM strips any remaining multi-codepoint `phoneme_id_map` keys from the `.onnx.json` sidecar (including already-downloaded `main` voices or user-provided configs) and rewrites the file atomically.
- **Selecting a Piper voice forces the Piper backend:** `POST /api/engines/tts/voice` now always sets TTS `backend` to `"piper"`, so a previously selected Kokoro backend cannot hide the voice dropdown or try to run a Piper voice under Kokoro.

## v1.5.4k

- **Selectable Piper voices:** the Text-to-Speech panel now has a Voice dropdown with a curated UK/US English set (Alan, Northern Male, Alba, Jenny, Lessac, Amy, Ryan, Joe). Installed voices switch instantly; new voices download the `.onnx` and `.onnx.json` from `rhasspy/piper-voices` and become the active model.
- `GET /api/engines` includes `tts.voices` (installed/active flags, plus any extra local `.onnx` files). `GET /api/engines/tts/voices` lists the same catalogue, and `POST /api/engines/tts/voice` with `{ "voice_id": "…" }` switches or downloads. `/v1/audio/speech` honours a requested `voice` when that Piper voice is already installed.

## v1.5.4j

- **glibc-safe Image Generation downloads:** Linux `stable-diffusion.cpp` (and other engine) release assets that embed an Ubuntu version (`Ubuntu-26.04`, `Ubuntu-24.04`, `Ubuntu-22.04`) are matched against the host's Ubuntu `VERSION_ID` from `/etc/os-release`, or the host glibc via `os.confstr("CS_GNU_LIBC_VERSION")`. A build targeting a newer Ubuntu/glibc than the host is rejected, so Ubuntu 24.04 (glibc 2.39) is never handed a 26.04 binary that needs `GLIBC_2.43`.
- **Automatic release fallback:** if `/releases/latest` has no compatible asset, the installer scans `GET /releases?per_page=30` (up to 10 pages) and installs the newest release that does.
- **Install smoke check:** after extracting the archive, Anvil-LLM runs `ldd` and `sd-cli --help` (with the bundled libraries on `LD_LIBRARY_PATH`) and aborts with a clear error if the binary is glibc-incompatible, leaving any previously working engine in place.

## v1.5.4i

- **Speech-to-Text auto-installs build tools:** when `whisper.cpp` is installed and `git`, `cmake` or a C++ compiler is missing, Anvil-LLM tries to install `git`, `cmake` and `build-essential` automatically (`apt-get` as root, or `sudo -n apt-get` otherwise). It only asks you to run `sudo apt install -y git cmake build-essential` if that auto-install fails or passwordless sudo is not available.

## v1.5.4h

- **Image Generation Setup popup:** clicking **Install & Configure**, **Configure**, or **Manage** on the Image Generation engine opens a setup modal to pick a starter model before the install job starts (live progress still shows on the engine card).
- **Unfiltered starter models:** alongside the standard Stable Diffusion v1.5 Q4_0 GGUF (~1.6 GB), the popup offers verified single-file unfiltered checkpoints — Realistic Vision V6.0 B1 Q8_0 GGUF (~1.8 GB), Deliberate v3 safetensors (~2.1 GB), and RealVisXL V4.0 SDXL safetensors (~6.5 GB, best for GPU / 16 GB+ RAM) — plus **Binary only (use my own model)**.
- `GET /api/engines` includes `image.model_presets`, and `GET /api/engines/image/presets` returns the same catalogue. `POST /api/engines/image/install-configure` accepts `{ "model_preset": "<id>" }` (default `standard`; `none` skips the model download). An empty body stays backwards compatible.

## v1.5.4g

- **Upload Model is a collapsible pop-down:** the Upload Model card on the Models / Library page now uses the same accordion as Settings cards (chevron, `.collapsible-card`, `.card-collapse-body`), starts collapsed, and auto-collapses when you leave the page. It stays open while an upload is actively running, and is re-expanded when a new upload starts.
- **Upload progress hidden when idle:** the upload progress bar (`#upload-progress-shell`) is hidden by default and only appears while an upload is in progress. It is hidden again when the upload finishes, is cancelled, resets, or fails (the result still shows as a toast).

## v1.5.4f

- **Settings cards auto-collapse when you leave the page:** opening a Settings popdown and then navigating to Dashboard, Models, Marketplace, Logs, or another view now collapses every Settings card and clears the remembered open-card list, so they stay closed when you come back. Switching between the **General** and **Advanced** sub-tabs does the same. Deep links (`#settings/updates-card` and notification `anvil:open-settings-card` events) still switch to the right tab and expand the target card.
- **Local / Remote labels on Select Model:** each model in the server-settings (and Add Server / standby) picker is tagged `[Local]` or `[Remote]` in the option list, and a styled Local/Remote pill sits beside the control for the currently selected model. Detection reuses the same remote-storage signals as Copy to Local (`can_copy_to_local`, `is_remote`, `storage === "remote"`, NAS/REMOTE location).

## v1.5.4e

- **Zero-downtime Anvil-LLM updates:** `llama-server` now runs in its own session with output going to `data/runtime-logs/`, and its PID, port, model, binary and start time are persisted to `data/runtime_pids.json`. A dashboard restart (including the in-app self-update) no longer kills running servers; on startup auto-restore re-attaches to a live, healthy (or still loading) `llama-server` instead of reloading the model, with a PID/health monitor. Stopping a re-attached server terminates it by PID (SIGTERM, then SIGKILL). Set `ANVIL_STOP_SERVERS_ON_EXIT=1` to stop servers on exit (pytest/emulated servers always stop).
- **llama.cpp core updates** still stop (including re-attached) servers and restart them on the new binary.
- Systemd: `KillMode=process` drop-in (`deploy/llm-dash.service.d/keep-llama.conf`) so systemd leaves the llama-server processes alone when restarting the dashboard.
- Update confirmation/overlay copy mentions servers stay online and re-attach.

## v1.5.4b

- **Uniform full-width Settings cards:** General and Advanced Settings now use a single-column stack (`grid-template-columns: 1fr`), so every card is the same full width whether it is collapsed or expanded — no more staggered half-width / full-width staircase. Applies across all four themes and desktop/mobile.
- **Update-in-progress popout with auto-reload:** starting an Anvil-LLM self-update or rollback opens a non-dismissible overlay that shows live steps (download & backup, apply & restart, waiting to come back online, reloading). It polls `GET /api/health?t=<timestamp>` with `{ cache: "no-store" }` every 1.5s, waits a 3s grace window after the apply call returns (or reloads immediately when the reported version changes), then automatically reloads the fresh UI. A **Reload now** button appears if polling exceeds ~90 seconds, and a clear error plus **Close** is shown if the apply POST itself fails.
- **Inference Mode card removed** from Settings. Anvil-LLM stays in Live mode in production; the `/api/dev-emulator` hook remains for tests. Cache-bust query is `?v=1.5.4b`.
- **Install & Configure 500 fix:** `POST /api/engines/{engine}/install-configure` and `POST /api/engines/{engine}/install` are now `async def`, so `asyncio.create_task(...)` runs on the request event loop instead of failing with `RuntimeError: no running event loop` (HTTP 500) when clicking **Install & Configure** on Image, Speech-to-Text or Text-to-Speech.

## v1.5.4a

- **Visible Multi-Modal Install & Configure buttons:** Image Generation, Speech-to-Text and Text-to-Speech show a clearly styled **Install & Configure** button in each engine panel header as soon as the Multi-Modal Engines card is expanded (or **Configure** / **Manage** when the engine is already installed). `.btn-accent` is now actually defined — the class was used in the HTML but missing from the stylesheet, so the buttons inherited the same `--card-muted` fill as the engine panels and visually disappeared. The engines card body is wrapped in `.card-collapse-body` so expanding the Advanced card reliably reveals the full panel, including those buttons. Stage 4 addon JS is initialised on load and again when opening Settings / Advanced. Cache-bust query is `?v=1.5.4a`.

## v1.5.4

- **Settings General / Advanced tabs:** General holds License & Tier, Appearance, Access & Security, Inference Mode, Server Persistence, Updates & Core Sync and Backup & Restore. Advanced holds Web Interface, /v1 Router, Inference API Key, Dynamic Model Switching, Storage, GGUF-Radar scanner, Log Management, Home Assistant · MQTT, SSL/TLS, Setup & Danger Zone and the add-on engines. The chosen tab is remembered.
- **Collapsible Settings cards:** Advanced cards and the lower General cards are click-to-expand accordions (collapsed by default). Deep links (`#settings/updates-card`) and notification clicks switch to the right tab and expand the card.
- **GitHub token field hidden** from Auto-Updates; backend token storage and API are unchanged.
- **Live server runtime sync:** status, model and loading progress follow the backend continuously without a refresh.
- **Active Requests accordion:** full-width bar under Token Throughput replaces the small Active box.
- **Header LED pill:** green/red running vs not-running server counts next to FREE/PRO; click opens the Dashboard servers.
- **Cache safety:** `?v=1.5.4` on CSS/JS and `Cache-Control: no-cache` on `.html`/`.js`/`.css`.

## v1.5.3d

- **Unified built-in GGUF-Radar updater:** the Settings → Auto-Updates → GGUF-Radar card no longer shows a separate "Built-in engine" vs "Installed upstream: Not installed (built-in rules in use)" vs "Latest upstream: Update available" trio. The built-in scanner is tracked as the real installed version, starting at **v0.1.8 (built-in)** (the Root0ne/gguf-radar baseline the shipped rules match). **Latest available** shows an **Up to date** badge when installed equals latest, and **Update available** only when latest is a newer semver. The action button is **Update GGUF-Radar** (hidden when already up to date) and updates the built-in rules/engine in place, with an automatic backup of the previous built-in copy (including the shipped baseline) and Rollback. `GET /api/updates/radar` (and page load) returns the current built-in version immediately, without a manual Check. Notifications only emit a GGUF-Radar notice when `update_available` is genuinely true.

## v1.5.3c

- **Notifications Clear and per-item dismiss for update notices:** clicking **Clear** in the Notifications drawer clears Recent Activity and dismisses all currently shown update notices (Anvil-LLM, llama.cpp, GGUF-Radar, and any other component). Active / running Copy to Local transfers (and other in-progress transfers) are left untouched. Each update notice also has a per-item **×** dismiss button. Dismissed notices are persisted in `localStorage` under `llm-dash-dismissed-updates`, keyed by component + target version/tag (e.g. `anvil:1.5.3c`, `llama:b12775`, `radar:1.2.0`), so they stay cleared across refreshes and background polls and automatically reappear when a newer version/tag is detected. The bell badge count updates immediately on Clear or dismiss, with no page refresh required.

## v1.5.3b

- **Strict updater OS / arch / backend matching:** llama.cpp, GGUF-Radar and multi-modal engine installers now pick (or refuse) downloads by host OS (`linux` / `macos` / `windows`), CPU architecture (`x86_64` vs `arm64`) and GPU/CPU backend. A CPU-only Linux x86_64 host no longer installs the Intel OpenVINO llama.cpp build (or CUDA / Vulkan / ROCm / ARM builds) just because that archive is larger or the filename also contains `ubuntu` / `x64`.
- **CPU-safe GPU pinning:** `gpu_env()` returns no device-visibility variables on CPU-only hosts, so `CUDA_VISIBLE_DEVICES=0` is no longer set when no GPU is present.
- **Copy to Local:** Models on remote / NAS storage (CIFS, NFS, virtiofs, 9p, and other network filesystems) get a **Copy to Local** action. A confirmation popup shows size, source, a writable local destination (never `/mnt/models`), free disk space, and an option to also copy a matching vision projector (`mmproj`). The copy runs in the background with a live progress bar in the Notifications drawer (`%`, copied / total, MB/s, current file, Cancel). The original file on the NAS is never deleted.
- **Longer llama-server start timeout:** the health-check timeout defaults to 10 minutes (600s) and can be overridden with `LLM_DASH_LLAMA_START_TIMEOUT` (clamped to 60–3600 seconds) so large NAS + vision (`mmproj`) models can finish loading on a 1 Gb link.

## v1.5.3a

- Stage 4a: dynamic model switching, Home Assistant MQTT, unlimited instances + failover + multi-GPU + custom presets, in-flight requests dropdown, SSL/TLS, GGUF-Radar updater, update rollback, and per-engine Install & Configure.

## v1.5.2

- **Server bar accordion:** click anywhere on a server bar to open/close its settings (buttons and capability icons keep their own actions); the `Settings` button is replaced by a rotating chevron after `Stop` / `Start`.
- **Library pills:** the `Folder` column is gone; the GGUF-Radar verdict sits at the end of the capability pills, followed by a `LOCAL` / `NAS` pill (full path on hover).
- **Updates:** checks both the llama.cpp core and Anvil-LLM itself (git checkout or GitHub, with a token option for the private repo); available updates appear in the notifications dropdown with **Info** (What's Changed popup) and **Update** buttons. **Auto-Updates** (off by default) run on a chosen day/time, back up `llm_dash.db` first and keep rollback for both components.
- **Telemetry History:** click any sparkline (CPU, GPU, VRAM, RAM, `pp tok/s`, `tg tok/s`) for a 5m / 15m / 1h / 2h chart with min/avg/max/current (`GET /api/telemetry/history`).
- **Network drives:** mount SMB/CIFS or NFS shares from Settings → Storage (read-only by default, guest or 0600 credentials file, auto-added to the Library). System mounts such as `/mnt/models` are shown as system-managed and never touched.
- **Backup & Restore:** single JSON export (`GET /api/backup/export`) and validated restore (`POST /api/backup/restore`) with an automatic pre-restore DB snapshot; secrets are never exported.
- **First-Run Setup Wizard** (fresh installs only, or Settings → Re-run) and **Factory Reset** (type `RESET`; optional local-model removal that never touches `/mnt` or network/read-only mounts).
- **Multi-modal engines:** `/v1/embeddings` (embedding models launch with `--embedding`), `/v1/images/generations` (stable-diffusion.cpp), `/v1/audio/transcriptions` (whisper.cpp) and `/v1/audio/speech` (Piper / Kokoro), with status, path config, download helpers and built-in testers in Settings.

## v1.5.1

- **Vision projectors (`mmproj`):** projector GGUFs get a `Projector` badge, a matching `mmproj*.gguf` in the model's folder is auto-paired (size-checked) and passed with `--mmproj`; per-server *Vision Projector* selector (Auto / None / a specific file).
- **Capability badges** detected from GGUF metadata, the chat template and the filename: `Chat`, `Vision`, `Tools`, `Thinking`, `Code`, `Embedding`, `MoE`, `Uncensored`.
- **Thinking / Reasoning toggle** per server (off passes `--reasoning-budget 0`).
- **Test Server** button (`POST /api/servers/{id}/test`): health, latency, `pp tok/s` and `tg tok/s`; Dashboard shows **Prompt Processing (`pp tok/s`)** above Token Throughput.
- **RAM card breakdown** (Used / Cached / Model mmap / Available) and a **download ETA** on Marketplace downloads.
- **Built-in presets:** Coding, Creative, Low VRAM / Fast.
- Library table rows keep one continuous divider under the Actions buttons.

## v1.5.0

- **GGUF-Radar** static scanner (ported from [Root0ne/gguf-radar](https://github.com/Root0ne/gguf-radar), MIT): pre-download HTTP Range header check (CLEAN / WARNING / MALICIOUS, malicious downloads blocked unless overridden), Library scan with a SQLite cache, and one-click Sanitize for writable local folders only (read-only mounts such as `/mnt/models` are never touched).
- **Server persistence:** server cards live in SQLite and sync across devices; servers that were running come back after a service restart (Settings → Auto-restore).
- **Crash auto-restart** with 3s / 6s / 10s backoff and a configurable limit (default 3).
- **CORS** on `/v1/*` for browser-based OpenAI clients; optional per-server LAN bind.
