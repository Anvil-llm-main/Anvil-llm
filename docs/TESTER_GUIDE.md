# Anvil-LLM v2.0 tester guide

Plain checks for v2.0. Each item has steps and the result you should see. Items marked **hardware** need a real GPU, Strata install, or a second PC.

## v2.0.1e beta fixes

These retests roll up into v2.0. The beta build shows 2.0.1e.

1. **Per-server chat time.** Start a chat server and send `POST /api/servers/{id}/v1/chat/completions` with a question about the current time. Expected: the model can answer with the local time. The same request with `anvil_time_context: false` skips the line. An embedding server is unchanged.

## v2.0.1d beta fixes

These retests roll up into v2.0. The beta build shows 2.0.1d.

1. **Chat time.** Open Settings → General → Chat time. Expected: the switch is on, and the time zone is this server's zone or UTC. Set a zone and send a dashboard chat that asks for the current time. Expected: the model can answer with that zone's local time. Turn the switch off and send again. Expected: Anvil does not add the time line. A `/v1/chat/completions` request with `anvil_time_context: false` also skips the line. An embedding request is unchanged.
2. **q4-lite VRAM reserve — hardware.** On a host with both the default and q4-lite Strata builds, open the q4-lite server's settings. Expected: the per-GPU reserve fields stay disabled, the later-GPU field stays hidden, and the note says q4-lite takes one reserve.
3. **Server cards at 1024, 1280, and 1440.** Open Servers with one running card and several stopped cards, including a Strata card. Expected: on the running card, the Running pill, Delete, Test, Restart, and Stop do not cover each other or the CLEAN badge. Rename stays readable. The Strata card shows the KV slot. A model pill shows the model name or filename, not a hash. A card whose model is only a hash shows no model pill.

## v2.0.1c beta fixes

These retests roll up into v2.0. The beta build shows 2.0.1c.

1. **Chat model list.** Start a chat server and an embedding server such as bge-m3. Open Chat. Expected: the Model dropdown lists `default` and the chat model, and does not list bge-m3. Swap or stop the chat server, or start a different chat model, without reloading the page. Expected: the dropdown updates. If the selected model is still loaded, it stays selected. If it is gone, the dropdown falls back to `default`.
2. **Server settings Model section.** Open settings on a stopped llama.cpp server, then on a Strata server. Also open Add server. Expected: each panel starts with the Model section: Server type, Inference engine, and the model picker. You can change the engine and the model.
3. **Server card headers.** On a wide window, open Servers with several long names, one running server, and one Strata server. Expected: names use the free space and are not cut short while the middle is empty. A truncated name shows the full name on hover. Stopped servers show the configured model filename. Capability icons sit close together and line up across cards. The Strata card shows a greyed KV icon, and Rename lines up with the other cards. Stats is a small button before the chevron. Press Test on the running server. Expected: the result pill shows the tick and the timing text, not only a tiny tick.
4. **Chat model swap target — hardware.** Run the CPU embedding server and leave the Muse server stopped. Send `/v1/chat/completions` with the Muse model name. Expected: Anvil starts the Muse server. The embedding server keeps bge-m3. If no suitable server exists, the reply says so and does not replace the embedding model.
5. **Strata tensor parallel.** Open a Strata server's settings. Expected: Tensor parallel is visible, with Off, Auto, and 2. The default is Off.
6. **q4-lite VRAM reserve — hardware.** Open a q4-lite Strata server on a host with two GPUs. Expected: the per-GPU reserve fields are disabled, and the note says q4-lite takes one reserve.

## v2.0.1b beta fixes

These retests roll up into v2.0. The beta build shows 2.0.1b.

1. **Drag strip.** Open Servers. Expected: each card has a slim grip strip inside the left edge, the same height as the whole card. Drag a card, or focus the strip and use the arrow keys. Expected: the order changes and stays after reload. A card with settings open does not drag. The strip uses the accent colour only while dragging.
2. **Live stats.** Start a server. Expected: the running card is one row, the same height as a stopped card, with a Stats label. Click the header, not a button, or click Stats. Expected: the stats panel opens inside the same card, and the drag strip covers it. Reload. Expected: that server's stats stay open. Click again to close them.
3. **Card columns.** Put two servers with different names and capabilities on the Dashboard. Expected: the capability icons, CLEAN badge, KV icon, and Rename line up vertically. A missing capability leaves an empty slot in the same place on every card.
4. **Advanced stays open.** Open a server's settings, open Advanced, and leave it open while the server is running. Type in a field and leave the cursor there. Expected: Advanced stays open across the status poll. The typed text, cursor, and scroll position stay. The same check applies to the sections inside Advanced, and to Stats.
5. **Memory fit — hardware.** On the 2x T4 host, switch to the Muse payload that uses ctx 262144, `-ctk q8_0 -ctv q8_0`, split 20,12, and the projector on the CPU. Expected: the load is not refused while both cards are empty. If Anvil still refuses, the message shows the real free and needed memory on each GPU, not a made-up free figure.
6. **Strata tensor parallel — hardware.** Open a Strata server. Expected: Tensor parallel is Off by default, with a note linking Strata issue 12824. Start the Qwen3.6 q4-lite server that failed on v0.2.48. Expected: it starts. The engine command includes `--tp 1` when `strata --help` lists `--tp`. Auto and 2 are available when you want tensor parallel.
7. **Strata rollback — hardware.** After a Strata update, if a server fails to start and the previous version is still on disk, the card shows Roll back Strata to that version. Expected: the button restores the previous version. A failed startup check right after the update keeps the previous version active.
8. **Strata Vision — hardware.** Open a Strata server whose install has `strata-vision`. Expected: Vision is available only if the helper starts. A missing `libcublas` no longer leaves Vision marked available.
9. **q4-lite VRAM reserve — hardware.** On a q4-lite Strata server, set different reserves per GPU. Expected: the per-card fields are disabled, the page says q4-lite uses one reserve, and the applied value is the largest one saved.
10. **Embeddings in Active Requests.** Send `/v1/embeddings` and use the embeddings test. Expected: the request leaves Active Requests when it finishes. It does not stay there for several minutes.

## v2.0.1a beta fixes

These retests roll up into v2.0. The beta build shows 2.0.1a.

1. **Plugins tab.** Open Settings so the Plugins badge is visible. Expected: the tab text and badge sit on one line.
2. **Strata on an AVX-only CPU — hardware.** On the Xeon without AVX2, build or update Strata v0.2.48 or newer, then run the built engine with `--version`. Expected: it prints a version and does not crash. The build log says the AVX2 lookup table was patched, or that the patch was skipped because the pattern was absent. If the update fails, the previous Strata version is still the installed one.
3. **Default chat model.** Run a chat server and a CPU embedding server. Send a plugin or `/v1` chat with model `default`. Expected: the chat server answers. Stop every chat server and repeat. Expected: "No chat model is running".
4. **Auto-restore — hardware.** Save a server with llama device `test`, restart Anvil. Expected: it starts with the saved context, layers, temperature, and the matching test build. If start settings cannot be restored, the card shows the error and the saved settings stay saved.
5. **Prepared model size.** Open Models after preparing a large Strata model. Expected: the size is the real data size, not about 1.6 KB.
6. **Strata VRAM reserve — hardware.** Set different reserves for GPU 0 and GPU 1 and start a non-q4-lite Strata server. Expected: the engine command uses the first-card value and the later-card value. On q4-lite, the later-GPU field is hidden.
7. **Memory fit — hardware.** Fill the GPUs, leave system RAM free, and switch to a GPU model that does not fit in VRAM. Expected: Anvil evicts an idle GPU server or refuses the load. The embedding server stays running.
8. **Paused download.** Pause a large download. Expected: the percent matches the bytes written, not 100%. Restart Anvil and check the paused row again.
9. **Dynamic switch.** Turn Thinking off, then switch the model. Expected: Thinking stays off.
10. **KV cache label.** Start a vision server with a projector, with KV cache files on. Expected: the capability row shows a dimmed KV icon before Rename, with a tooltip that the cache is not supported with a vision projector. A normal llama.cpp server shows the icon in the accent colour when the cache is ready. The old KV text pill is gone.
11. **Finished download.** Finish a download and dismiss the notice. Expected: it does not stay in the download list.
12. **Embedding length.** Set an embedding server context and ubatch above 2048 and send an input longer than 2048 tokens. Expected: the request succeeds.
13. **Drag handle and collapsed card.** Open Servers. Expected: each card has a full-height grip strip on the left, with a gap before the status dot. On a desktop width the collapsed card is one row: name, port, icons, and Rename stay on that row, and a long name ends in an ellipsis. Expand the card and narrow the window. Expected: the strip still spans the whole card, and the content wraps without covering the strip. A stopped vision server shows KV skipped, not KV ready.

## Strata think-tag patch — hardware

1. Install or update Strata from Anvil on a machine whose Strata `serve/frontend.py` is the known v0.2.42 file.
2. Start a thinking model and send a prompt that produces a think block.

Expected: the reply is split into thinking and answer. The original file is kept beside it as a backup. A Strata file that is already patched is left alone. A different Strata version is skipped with a warning, and the install still finishes.

## CPU and embedding servers survive eviction — hardware

1. Run an embedding server (for example bge-m3) and a CPU-only server (0 GPU layers).
2. Start GPU models until Anvil has to free VRAM.

Expected: the embedding server and the CPU-only server stay running. Only GPU servers are stopped to free VRAM.

## Evicted servers stay stopped after restart — hardware

1. Let Anvil stop a GPU server for eviction or idle unload.
2. Restart Anvil.

Expected: that server stays stopped. It does not start again and collide with the other GPU server.

## Test llama.cpp build — hardware

1. Put a `llama-server` in `llama-core/test-mmproj-vram-swap/` (or another `llama-core/test-*` folder).
2. Open server settings and choose that build. Set a projector if you have one.
3. Start the server. Then update the normal llama.cpp core.

Expected: the option appears only when the binary exists. The server starts that binary. With a projector, the command includes `--mmproj-vram-swap`, and `--no-mmproj-offload` if it was not already there. Saved extra flags are unchanged. The test folder is still there after the core update. Servers that did not pick the test build are unchanged.

## Strata Vision on a CPU without AVX2 — hardware

1. On a machine such as a Xeon E5-2630 v2, build Strata from source in Anvil.
2. Open a Strata server that has an mmproj file. Leave Vision off, then tick Vision and restart the server.
3. Send a picture.

Expected: the source build also produces `strata-vision`. Vision is off by default. The tick box says it uses extra VRAM and applies after a restart. If Vision cannot run, the setting says why. With Vision on and a working helper, the model can read the picture.

## Prepared Strata models

1. Prepare a Strata model.
2. Open Models. Note the disk size. Delete the pack while no server is using it.
3. Start a Strata server on a pack and try to delete that pack.

Expected: the prepared pack is listed with its size. Delete asks first. Delete is refused while a running Strata server uses the pack.

## Per-card Strata VRAM reserve — hardware

1. Leave the per-card reserve unchanged and start a q4-lite Strata server.
2. Give one GPU a larger reserve and restart.

Expected: unchanged setups behave as before. After a change, that GPU keeps the reserve you set. q4-lite does not show the later-GPU reserve.

## Engine options keep saved values

1. Set llama.cpp options, switch the server to Strata, then switch back.
2. Look at the settings and the server card.

Expected: options the chosen engine does not use are hidden. Switching back shows the values you saved. Empty sections are hidden. The card summary matches the engine.

## KV cache label — hardware

1. Turn KV cache files on.
2. Use a llama.cpp chat until the cache saves, then continue the chat.

Expected: the server card shows ready, saving, saved, or loaded. Hover shows the last action time and size.

## Active Requests

1. Send one request that uses several slots, for example an embedding call.
2. Look at the header and the request list.

Expected: the header shows busy slots and client requests side by side, each labelled. One client request is not counted as several client requests.

## Drag servers to reorder

1. Drag a server by the handle to a new place. Also move one with the handle focused and the arrow keys. Try a touch drag.
2. Open a server's settings and try to drag it.
3. Note the Primary server, then reorder.

Expected: the new order is saved and is still there after a reload. A server whose settings are open does not move. The Primary server stays the same server. The default model choice does not silently change.

## Pause and resume a download

1. Start a model download and press Pause.
2. Press Resume.
3. Pause, restart Anvil, and press Resume.
4. If you can, resume from a server that does not support HTTP Range.

Expected: the row shows Paused. Resume continues from the bytes already saved. After an Anvil restart the paused download is still listed. If the server cannot resume, Anvil says so and starts the download again.

## Worker setup replaces an old worker

1. Leave an older worker running so it holds port 50070.
2. Run worker setup again.
3. Separately, put some other program on port 50070 or 50052 and run setup.

Expected: setup stops the old Anvil worker and starts the new one. If a port is held by something else, setup says which port is busy and does not pretend the start succeeded.

## Removed worker stops

1. Join a worker, then remove it on the master.
2. Open the worker status page.

Expected: rpc-server stops. The status page says "Removed, run setup again." The worker does not keep serving in the background.
