# Anvil-LLM

A self-contained control panel for running and managing local `llama.cpp` / `llama-server` inference instances: live telemetry, server control, model library and downloads, a unified OpenAI-compatible `/v1` router, image / speech services, cluster (RPC) workers, sign-in, self-update, and (from v1.6.0) plugins.

Free covers one llama server on one GPU. Pro (licence key, checked offline) adds more servers, standby models, failover, multi-GPU placement, dynamic switching and Cluster Control.

## Requirements

- Python 3.11+
- Linux host (Proxmox VM or bare metal)
- `git`, `cmake` and `build-essential` for Speech-to-Text (`whisper.cpp` source builds); Anvil-LLM installs these automatically on Debian/Ubuntu during **Install & Configure** when possible

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn
# from the repository root:
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8080
```

Then open [http://127.0.0.1:8080](http://127.0.0.1:8080).

`GET /api/health` should return `{"status": "ok", "version": "1.7.0b"}` (the version of the build you are running).

### systemd

When Anvil-LLM runs as a systemd service it installs its drop-ins at startup if it can write to `/etc/systemd/system/<unit>.d/` (it usually runs as root): `keep-llama.conf` (llama-server keeps running across restarts), `graceful-shutdown.conf` (stop waits at most 15 seconds) and `anvil-name.conf` (the service is described as "Anvil-LLM" instead of "LLM Dash"). If it can't, the log says so; run `sudo bash deploy/install-systemd-dropins.sh` (default unit `llm-dash.service`, or pass the unit name) from the install folder instead. The unit file name stays `llm-dash.service`.

## v1.6.1 highlights

- **Plugins:** auto-update (signed updates, held for review when tier, trust or permissions change), an update badge, Marketplace-style catalogue cards, toggle sliders, a tidier MCP panel, and a firewall helper for plugin ports (LAN subnet only, `deploy/anvil-plugin-port.sh`).
- **LoRAs for image generation:** picker with strengths, info cards with trigger words, upload, Civitai and Hugging Face links, an optional download proxy, and clip skip. There are also 4K and social media image sizes.
- **Speed options per server:** op offload (Auto passes `--no-op-offload` for partial offload over RPC), `-ot` tensor overrides, and n-gram lookup decoding.
- **Engine switch:** llama.cpp or Basalt (NVIDIA Blackwell, `.basalt` models), with a host check and one-click install.
- **Cluster:** workers update rpc-server to the master's llama.cpp build, Telemetry can show any worker, and **Copy model** sends a model to a worker with progress.
- **Token usage:** prompt and completion tokens are recorded locally. Pro shows them per day and per model.

## v1.6.0 highlights

- **Plugins.** Plugins live in `data/plugins/<id>/` and are managed in **Settings → Plugins**: turn them on or off, edit their settings, read their logs, open their panel, uninstall. The **catalogue** lists plugins from the Anvil plugins repository; only plugins signed by Anvil are listed. Every plugin's signature (`plugin.sig`, Ed25519 over a SHA-256 list of its files) is checked when it is installed and every time Anvil-LLM starts. A plugin you install by hand from a zip (`<id>_free.zip` or `<id>_pro.zip`) that is not signed, or whose files no longer match its signature, can still be installed after a large "Not approved by Anvil" warning, and always runs as Free. Pro plugins need a Pro licence; plugins signed by anyone other than Anvil are Free only. A plugin that crashes is stopped and marked Failed without taking Anvil-LLM down. Plugin web routes are served under `/api/plugins/<id>/`.
- **MCP (built-in plugin).** Anvil-LLM can connect to MCP servers, by URL (streamable HTTP or SSE) or as a local command on the Anvil host (stdio), and offer their tools to models. In **Settings → Plugins**, turn on **MCP** and add servers in its panel. Tools are offered on `/v1/chat/completions` when the request has `"anvil_tools": true` or the header `X-Anvil-Tools: on` (or always, in **Plugin tools** settings). Anvil runs the tool calls and returns the final answer. Tools that change things only run if you allow them.
- **Settings tabs.** Settings is split into General, Security, Updates, Servers & API, Engines, Plugins and Advanced.
- **Licence checks.** Pro features are now also enforced by the server, not just the UI: standby models, failover and multi-GPU placement are ignored on Free, and Free can create only one llama server. The licence expiry is checked in the background (offline). You get a warning 14, 7, 3 and 1 days before it ends; when it ends, servers beyond the Free allowance stop gracefully (the primary keeps running, nothing is deleted) and they start again when you add a renewed key.

## v1.5.9p highlights

- **RPC model cache on the worker.** `rpc-server` is started with `-c` and `LLAMA_CACHE` under the worker install (`%LOCALAPPDATA%\Anvil-Worker\rpc-cache` on Windows). After the first load, later loads reuse the local tensor copy. The worker status page shows the cache path and size.
- **In use, not down.** llama.cpp's RPC server takes one client. While the master is connected, the worker's own probe no longer reports the rpc-server as down / starting. It shows **in use** (with the master's IP when known), stays running, and the Cluster card treats that as healthy. The Test button says "in use" instead of "did not answer".
- **Larger image sizes** in the test generator: 1024×1536, 1536×1024, 1280×1280, 1536×1536, and 2048×2048 (marked slow on CPU). Init images can also scale up to 2048 on the long edge.
- **Auto Pony quality tags.** If the image model name contains "pony" (for example CyberRealistic Pony) and the setting is on (default), Anvil prepends `score_9, score_8_up, score_7_up` and appends the usual negative score tags when they are not already in the prompt. This applies to the API, the Settings test box, Open WebUI and OpenBot. Toggle: **Auto-add Pony quality tags**.
- **Worker failover.** If a ticked worker goes offline, or llama-server dies / logs an RPC failure / loses `/health` while that worker is gone, the master restarts the same model without the unreachable workers (they stay ticked). The server row shows **degraded: running without the worker**. Unreachable or version-mismatched workers are skipped at start. When the worker comes back, a **Worker back: restart to use it** button appears — it does not restart mid-request. Optional per-server **Auto-rejoin workers when idle**. Failover and rejoin send an Anvil notification. At most 3 automatic restarts in 5 minutes.

## v1.5.9o highlights

- **Workers match the master's running llama.cpp build.** The Cluster tab reports the core actually in use under `llama-core/current` (not a newer tag sitting in the updater cache). Setup downloads that exact tag for RPC (CUDA, then Vulkan, then CPU). A version mismatch is shown as `RPC version mismatch: master bNNNN, worker bMMMM` rather than Online, and a failed RPC handshake from the master's llama-server log is surfaced on the card.

## v1.5.9n highlights

- **Worker-hosted llama-server.** A cluster worker can run its own `llama-server` (from the same llama.cpp download as rpc-server) and advertise it to the master as a model. On the worker: menu option 5, or `anvil-worker server --model D:\models\x.gguf`. Defaults: 99 GPU layers, context 8192, port 8081, optional `--flash-attn auto`. When `GET /health` is OK, the master lists it under `/v1/models` and routes chat to `http://<worker-ip>:<port>`. A random API key protects the LAN port. The Cluster workers table shows the hosted model and URL (read-only). After updating Aibackend, re-run `anvil-worker.bat` so the new agent is fetched, then choose option 5. Warning: running this and an RPC split on the same GPU at once will compete for VRAM.

## v1.5.9m highlights

- **Flash Attention** is a per-server Auto / On / Off setting (Auto is the default and does not pass a flag). On start, Anvil maps it to the form your llama.cpp build supports: newer cores get `-fa on|off`, older ones a bare `--flash-attn`.
- **Active Requests** on the telemetry page now includes in-flight image jobs, with the image model name plus size and steps when they are known.
- **Inline negative prompts** in the image API: add `-negative_prompt …` (or `--negative_prompt`, `-negative-prompt`, `--neg`, or `negative_prompt:`) to the prompt. An explicit `negative_prompt` field still wins. This applies to `/v1/images`, the Settings test generator, Open WebUI and OpenBot.
- **Windows / newer llama.cpp workers:** rpc-server is also recognised as `ggml-rpc-server` (the name in current CUDA builds such as b12977). A successful download now records `llama_build` and `rpc_server` in the worker config. After updating Aibackend, re-run worker setup so the new agent is fetched — the already-downloaded files are reused.

## v1.5.9l highlights

- **Windows worker fixes.** The Cluster tab has a native PowerShell command (paste into PowerShell) and a separate Command Prompt command. The Add a worker card wraps and uses full-width command boxes. The master reports the real llama.cpp build (never `b1`), and workers download a current nightly if that tag is missing, with a clear error if rpc-server still cannot be installed.

## v1.5.9k highlights

- **Windows cluster worker.** A Windows 11 PC can join the master as a worker: copy the Windows command from the Cluster tab into PowerShell, or download `anvil-worker.bat` and double-click it. It installs into `%LOCALAPPDATA%\Anvil-Worker`, adds firewall rules, downloads the official llama.cpp CUDA 12 `rpc-server` (plus cudart) and reports the GPU in telemetry. Setup asks whether it should start at logon (a scheduled task, not a Windows service); the default is No, and `anvil-worker autostart on|off|status` changes it later.

## v1.5.9j highlights

- **Settings sections start collapsed**, and **Clear closes the notifications box**. Licence, Appearance and Access & Security were opening fully; every section now starts closed on page load. Deep links still open the target section.

## v1.5.9i highlights

- **Stop all jobs** on the Servers page (Inference Instances). A red button cancels in-flight image renders (including leftover `sd-cli` processes after a restart) and aborts tracked `/v1` chat requests. Loaded llama servers stay running.

## v1.5.9h highlights

- **Architecture-aware image defaults.** Flux dev now uses CFG 1 and the euler sampler (schnell: CFG 1, euler, 4 steps) instead of the stock CFG 7, which doubled the work and hurt quality. SD3, Chroma, Z-Image, Qwen-Image and Lightning/Turbo checkpoints get the values from the sd.cpp docs when you haven't set your own. The Image Generation tab shows a hint such as "Flux: CFG 1 and euler applied automatically", and a CFG field.

## v1.5.9g highlights

- **Configurable image generation timeout.** In Image Generation settings you can set how long the tab waits for a picture (default 1800 seconds / 30 minutes, up to 2 hours, or 0 to wait as long as it takes). If the wait still runs out, the engine keeps going and the tab shows the picture when it finishes (and saves it to Generated content).

## v1.5.9f highlights

- **Version switcher on the Image Model card.** The Flux / T5-XXL dropdown now appears on the built-in Image Model picker (not only on a server card). Pick an already-downloaded version and it is wired into the engine straight away; pick a missing one and Download appears. **Download all missing** uses the version chosen on each row. The previous file stays, with **Delete unused** (asks first).

## v1.5.9e highlights

- **Switch T5-XXL (and other) versions after one is already installed.** If a component has more than one variant (for example T5-XXL fp16 and Q8_0), the picker keeps a version dropdown on the green present row. Pick an already-downloaded file and it is wired to the server straight away; pick a missing one and Download appears. The previous file stays on disk, with an optional **Delete unused** link (asks first).

## v1.5.9d highlights

- **T5-XXL Q8_0 for Flux (and SD3 / Chroma).** The image-model picker offers the 5.06 GB GGUF (`city96/t5-v1_1-xxl-encoder-Q8_0.gguf`) next to the full 9.79 GB `t5xxl_fp16.safetensors`. Q8 is marked as the lighter option recommended for CPU, and is the default for **Download all missing**. Either file fills the `--t5xxl` slot.

## v1.5.9c highlights

- **Fix: image component downloads.** The Download buttons (and **Download all missing**) for a Flux or Qwen-Image VAE, CLIP-L and T5-XXL text encoder failed with "Only .gguf model files can be uploaded." They now download `.safetensors` files properly, and the error messages name the formats that are allowed.
- **Upload Model accepts `.safetensors`** (image models and components) as well as `.gguf`, with a header check for each.

## v1.5.9b highlights

- **Fix: switching an image server to another model.** Files left over from the previous model (for example a Wan VAE and UMT5 encoder after switching to SD1.5) are no longer passed to stable-diffusion.cpp, which made Test and image generation fail with "get sd version from file failed". They are ignored with a short notice, and cleared when you change the model in the server editor. SD 1.5 / SDXL models always load as full checkpoints.

## v1.5.9a highlights

- **Downloads: a clear finishing step.** Once every byte of a download is in, it shows **Finishing… (verifying and moving into place)** with no speed, instead of sitting at "4.36 GB / 4.36 GB · 72 KB/s", and it is marked done as soon as the file is in place. The "Download finished" notice still appears once.
- **Image companions are found right away.** A VAE or text encoder fetched with a Download button (for example the Qwen2.5-VL 7B encoder for Qwen-Image) is used for the next image straight away, even if the model was picked before the download finished.

## v1.5.9 highlights

- **Cluster Control (Pro):** add other machines as workers with the `anvil-worker` agent, see their health and telemetry on the new **Cluster** tab, and split big models across them with llama.cpp RPC. Workers that drop out are handled automatically (restart without them, or stop and fail over). Workers can also offer their own models through the `/v1` router. On Free the Cluster tab shows a "Pro feature" notice. See **Cluster Control** below.
- **Fix: video models are not image models.** Wan 2.x (T2V / I2V / TI2V), LTX-Video, HunyuanVideo and other video-only diffusion models are now shown as "Video model, not supported for images" and can't be picked for images or image servers. If one was already picked, images use your best image model instead and tell you so.
- **Fix: Clear notifications now stays cleared.** Cleared items no longer come back after a page reload (finished Copy to Local jobs used to be announced again on every load), the list itself survives a reload, and a repeated message shows a count instead of new rows.

## v1.5.8 highlights

- **Licensing (Free and Pro):** Settings → Licence shows your machine code (with Copy), lets you paste a licence key, remove it, or **Deregister this machine** (gives a code to send to the seller when you move to new hardware). Keys are checked offline; no account or internet needed. **Free is fully usable**: with no key, an expired trial or a key for another machine you simply stay on Free and nothing is deleted. Pro unlocks running several servers at once, standby/fallback models and failover, multi-GPU pinning and tensor split, and dynamic model switching. Trial keys show "Trial, N days left" and fall back to Free when they end. The media features from v1.5.7 are all Free. The old Free/Pro test switch is gone. See `docs/LICENSING-PLAN.md`.

## v1.5.7 highlights

- **Image prompt modes** (Settings → Multi-Modal Engines → Image Generation): **Original** sends your prompt unchanged (default), **Enhanced** has the loaded chat model expand it into a detailed Stable Diffusion prompt, **Advanced** shows the rewritten prompt so you can edit it before generating. One switch turns enhancement off entirely. The API (`/v1/images/generations`, `/v1/images/edits`) has its own *API prompt mode*, default **Original**, so Boris and other callers are unaffected; a request can also send `"prompt_mode": "enhanced"`.
- **Image model picker** for the built-in engine: lists every diffusion model in your library with its architecture and the companion files it needs (✓ found / ✗ missing). Missing VAEs and text encoders get the same **Download** buttons as image servers and are wired in automatically, so **Qwen-Image-2512 Q3_K_M** works with its Qwen-Image VAE + Qwen2.5-VL encoder. Generating with a missing companion now says exactly what is missing.
- **img2img:** pick a source picture and a strength in the test box, or call `POST /v1/images/edits` (OpenAI-style multipart `image` + `prompt` + `strength`, or JSON with a base64 / data-URL `image`). Uses stable-diffusion.cpp `--init-img` / `--strength`; edit models (Qwen-Image-Edit, Kontext) use `--ref-image`.
- **Upload your own Piper voices** (`.onnx` + `.onnx.json`) in Text-to-Speech, chunked so 100 MB+ "high" voices get past nginx. The ONNX header and the config (sample rate, phoneme map) are checked before anything is installed; uploaded voices can be deleted again. New in-app guide (and `docs/MEDIA.md`) on making audiobooks and training your own voice.
- **Generated Content** (Settings → Advanced): images and speech you make are kept under `data/generated/` (images, audio, scripts, files) with per-type **Clear**, **Clear all**, a size limit (default 2 GB) and auto-delete after N days (default 30). Auto-purge runs after every save and hourly. Saving API output can be switched off.
- **Parallel downloads checked:** the 8–16 connection resumable downloads from v1.5.5 are present and tested (configurable in Marketplace → Connections; resume from `.part` + piece map; progress, ETA and cancel unchanged).

## Cluster Control (Stage 4c-5, Pro)

Run one Anvil-LLM as the **master** and add other machines as **workers** that lend their CPU/GPU over llama.cpp RPC. **Pro feature**: the master needs a Pro licence (1 Pro key = 1 master, unlimited workers); workers are free and need no key. On Free the Cluster tab shows a "Pro feature" notice.

**Add a worker**

1. On the master open the **Cluster** tab. There is a **Linux command** and a **Windows command**.
2. **Linux (Debian/Ubuntu):** press **Copy command** and paste it on the worker as a user with sudo. It looks like:
   `curl -fsSL -k https://<master>/cluster/anvil-worker.sh | sudo bash -s -- --master https://<master> --token anvj_… --insecure`
   It installs Python if needed, joins the master, downloads the same llama.cpp build as the master, starts `rpc-server` (port 50052) and installs the `anvil-worker` systemd service.
3. **Windows 11:** press **Copy command** next to **Windows PowerShell** and paste it in PowerShell, or use the **Windows Command Prompt** command in cmd.exe, or download `anvil-worker.bat` from the Cluster tab and double-click it. It asks for the master address and join token if they were not already in the command, installs a portable Python if needed, downloads the official llama.cpp Windows **CUDA 12** `rpc-server` plus its cudart zip, prompts to add Windows Firewall rules for ports 50052 and 50070, and starts the worker in the background for this session. It then asks whether to start the worker automatically at logon (scheduled task `Anvil-Worker`, default No); change that later with menu option 6 or `anvil-worker autostart on|off|status`. Files live in `%LOCALAPPDATA%\Anvil-Worker`.
4. The worker appears in the Cluster tab within ~10 seconds, with its CPU, RAM and GPU (nvidia-smi). To use it, open a server's settings → **Cluster**, tick the worker(s) and start (or restart) the server.

Later, run `sudo anvil-worker` (Linux) or double-click `anvil-worker.bat` (Windows) for the menu: **1** add to a master, **2** remove from the master, **3** uninstall, **4** status, **5** local llama-server, **6** autostart at logon. The worker's own status page is `http://<worker>:50070/`.

`rpc-server` has no password: keep workers on your LAN or Tailscale. Open TCP 50052 (RPC) and 50070 (status page) from the master if the worker has a firewall. Splitting a model over a 1 Gbit LAN is often slow because llama.cpp RPC moves tensors between machines.

## v1.5.6a highlights

- **Clearer rollback buttons:** Settings → Updates now says **Rollback llama.cpp** (engine) and **Rollback Anvil-LLM to vX** (dashboard), instead of two buttons both called Rollback.

## v1.5.6 highlights

- **MoE offload settings:** LLM servers running a Mixture-of-Experts model (`[M]`) get a **Mixture of Experts** section in Advanced settings: *Experts on CPU* (`--cpu-moe`), *Expert layers on CPU* (`--n-cpu-moe N`), *GPU expert cache* (`--moe-cache-mib`) and *CPU share of cache misses* (`--moe-cache-cpu-share`). Flags were checked against llama.cpp `b12774`; Anvil reads `llama-server --help` and disables any flag the installed core does not support, with a hint. The two cache flags need a GPU and are not passed on CPU-only hosts.
- **Tune MoE cache:** runs llama.cpp's own `scripts/moe-cache-tune.py` (bundled, MIT) against the stopped server's model and shows the recommended cache size / CPU share with an **Apply** button. Needs a GPU; on a CPU-only host it explains that it will work once one is installed.
- **Update channels** (Advanced → Update Channels): llama.cpp *Stable* (the `v1.1.x` release line) or *Nightly* (newest `bNNNN` build), and Anvil-LLM *Stable* (`main`) or *Beta* (`beta` branch). Update checks and the updater follow the chosen channel.
- **Zero-downtime updates:** after an update or rollback the browser shows a "Restarting…" banner and reloads itself when the new version answers; running servers (including image servers) are handed over to the new process. Optional nginx page for the restart gap (see `deploy/nginx-llm-dash.conf`).
- **Image Generation settings** are greyed out while an image server is running ("Images are being served by …").
- **Download missing diffusion components:** each missing VAE / text encoder on an image server has a **Download** button (size shown, quant picker where there is a choice) plus **Download all missing**, using the Marketplace engine. Finished files are wired into the server automatically.
- **Test on image servers** no longer calls the llama-server health check (image servers have no port). It checks for missing components first, then renders a tiny 256×256, 4-step image and shows it, or shows sd.cpp's real error output. The status pill reads **Ready**, and Restart becomes **Re-check**.

## Update channels and Beta builds

Anvil-LLM checks one of two channels (Settings → Advanced → Update Channels):

| Channel | Branch | Versions |
|---|---|---|
| Stable (default) | `main` | `1.5.7`, `1.5.8`, `1.5.9`, `1.5.9a`, `1.5.9b`, `1.5.9c`, `1.5.9d` … |
| Beta | `beta` (override with the `anvil_beta_branch` setting or `ANVIL_UPDATE_BRANCH`) | `1.5.9x`, `1.5.9w`, `1.5.9v`, `1.5.9u`, `1.5.9t`, `1.5.9s`, `1.5.9r`, `1.5.9q`, `1.5.9p`, `1.5.9o`, `1.5.9n`, `1.5.9m`, `1.5.9l`, `1.5.9k`, `1.5.9j`, `1.5.9i`, `1.5.9h`, `1.5.9g`, `1.5.9f`, `1.5.9e`, `1.5.9-beta.1`, `1.5.9-beta.2` … |

Publishing a Beta:

1. `git switch beta && git merge --ff-only main` (beta always starts from the current release).
2. Commit the preview work and set `__version__` in `backend/__init__.py` (and `pyproject.toml`) to the *next* version with a beta suffix, e.g. `1.5.9-beta.1`. Add a `## v1.5.9-beta.1` CHANGELOG entry.
3. `git push origin beta`. Beta users see it on their next check; Stable users never do.
4. Promote: when it is ready, set the version to `1.5.9`, then `git switch main && git merge --ff-only beta && git push origin main`.

Rules: never force-push `beta` (the git updater fast-forwards). A beta sorts *below* its final release (`1.5.9-beta.2` < `1.5.9`), so Beta users are offered the final build. A Beta user switching back to Stable is not downgraded; they stay put until Stable passes their version. If the `beta` branch does not exist yet, the Beta channel reports "No Beta builds are published yet".

llama.cpp channels: *Stable* follows the `latest` GitHub release (`v1.1.x`, whose `nightly-tag.txt` names the matching build); *Nightly* picks the newest `bNNNN` prerelease that has an asset for this host.

## v1.5.5a highlights

- **Model picker and Library listing after the v1.5.5 upgrade:** the server model dropdown shows all LLM GGUFs again (and the current model by its real name, not a raw id). The first library load no longer re-reads every GGUF header, which could stall `/api/models` on a NAS and leave the picker and the configured-folder table empty.
- **Update and rollback always come back up:** if uvicorn sits on "Waiting for background tasks" after an apply or rollback, the updater force-kills itself after 8 seconds so systemd (`Restart=always`) starts the new version. llama-server processes stay running.

## v1.5.5 highlights

- **Faster, safer Marketplace downloads:** 8 parallel HTTP range connections by default (1–16, Marketplace → Connections), resumable after a dropped connection or a dashboard restart, with progress/ETA/cancel intact. A double-tapped Download joins the running job instead of starting a duplicate.
- **Marketplace fixes:** instant "Starting…" feedback on Download, no more "hooks.api is not a function" in the folder picker, a mobile layout pass, and "Download finished" shows exactly once.
- **Models:** ★ favourites (listed first, shared across devices) and capability markers such as `[T]` `[#]` `[V]` `[#%$]` in every model dropdown.
- **Server settings:** the Context Length cap follows the model's GGUF context (pill shows the max) with a KV-cache RAM warning, plus RoPE / YaRN and Parallel Slots settings. Creating a server now uses the same full settings panel as editing one.
- Model RAM readout counts re-attached / `--no-mmap` servers; UI assets are version-stamped so updates never load stale scripts.
- **Image generation is a regular server:** add an **Image · Stable Diffusion** server next to your LLM servers, pick the model from a dropdown, set steps / CFG / size defaults and Start it. Diffusion models (SD/SDXL/Flux/Qwen-Image GGUF or safetensors, plus VAE / text encoders) live in the main models folder with a **DIFFUSION** pill, their architecture, and which companion files are present or missing. Files in the old image-model folder still work, and **Move to main models folder** moves them when you choose.

## v1.5.4m highlights

- **Kokoro and Piper both work in Text-to-Speech:** each backend keeps its own binary, model and extra-args settings, so switching **Backend** never feeds the `piper` binary to Kokoro (or the reverse).
- **One-click Kokoro install:** Install & Configure creates a private Python venv (`kokoro-onnx` + `soundfile`, CPU only), writes a `kokoro-tts` launcher and downloads `kokoro-v1.0.onnx` (~310 MB) and `voices-v1.0.bin` (~27 MB) into `engines/tts/kokoro/`.
- **Kokoro voice dropdown:** 6 UK and 5 US English voices, switched instantly with no extra downloads.

## v1.5.4l highlights

- **Piper voices stay compatible with Piper 1.2.0:** downloads use the `v1.0.0` catalogue (not `main`), and any already-downloaded voice JSON is sanitized to remove multi-codepoint phoneme keys before Piper runs.
- Selecting a Piper voice in Text-to-Speech settings also switches the TTS backend back to Piper, so the voice dropdown stays usable.

## v1.5.4k highlights

- **Piper voice dropdown** in Text-to-Speech settings: pick UK or US English voices (male and female), download them from Hugging Face if needed, and switch instantly when already installed.
- `/v1/audio/speech` can use an installed Piper voice via the OpenAI-compatible `voice` field.

## v1.5.4j highlights

- **Compatible Image Generation binaries:** the `stable-diffusion.cpp` installer rejects Linux assets built for a newer Ubuntu/glibc than the host (so Ubuntu 24.04 is never given a 26.04 `GLIBC_2.43` build) and automatically searches recent GitHub releases for a matching CPU zip. A post-extract `sd-cli --help` / `ldd` smoke check catches an incompatible binary before it goes live.

## v1.5.4i highlights

- **Speech-to-Text Install & Configure auto-installs build tools** (`git`, `cmake`, `build-essential`) when they are missing, so `whisper.cpp` can build from source without a manual `apt install`. If auto-install cannot run (for example no passwordless sudo), the existing install hint is still shown.

## v1.5.4h highlights

- **Image Generation Setup popup** lets you pick a Standard, Unfiltered, or bring-your-own starter model when installing `stable-diffusion.cpp`.
- Curated unfiltered single-file checkpoints: Realistic Vision V6.0 B1 (Q8_0 GGUF), Deliberate v3, and RealVisXL V4.0 (SDXL).

## v1.5.4g highlights

- **Upload Model pop-down:** the upload box on the Models page is a Settings-style collapsible card, collapsed by default, that auto-closes when you leave the page (and stays open while an upload is running).
- **Upload progress bar** only appears while an upload is actually in progress.

## v1.5.4f highlights

- **Settings cards auto-collapse when you leave the page:** every Settings popdown closes (and stays closed when you return) if you navigate to another view or switch between General and Advanced. Deep links from notifications still open the target card.
- **Local / Remote labels on Select Model** in server settings and standby pickers, with a storage pill beside the current selection.

## v1.5.4e highlights

- **Zero-downtime Anvil-LLM updates:** running `llama-server` instances survive dashboard restarts and are re-attached on startup (`KillMode=process`); llama.cpp core updates still restart them.
- **Uniform full-width Settings cards** in General and Advanced (single-column stack, identical width collapsed or expanded).
- **Update-in-progress popout** holds the page while Anvil-LLM updates or rolls back, then auto-reloads once `/api/health` reports the new version is back online.
- **Inference Mode Settings card removed**; production stays in Live mode.
- **Install & Configure** on Image, Speech-to-Text and Text-to-Speech no longer returns HTTP 500 (those install endpoints are now async).

## v1.5.4a highlights

- **Visible Multi-Modal Install & Configure buttons** for Image Generation, Speech-to-Text and Text-to-Speech: a styled accent CTA in each engine header, shown as soon as the Multi-Modal Engines card is expanded.

## v1.5.4 highlights

- **Settings split into General and Advanced tabs** with click-to-expand cards (collapsed by default) and deep links from notifications.
- **Live server status:** header LED pill (green running / red not running), always-on runtime sync, and a full-width Active Requests accordion under Token Throughput.
- **GitHub token field hidden** (backend storage unchanged) and **cache-busting** so in-app updates never leave a stale page.

## v1.5.3d highlights

- **Unified built-in GGUF-Radar updater:** the Settings card now shows a single **Installed version** (for example `v0.1.8 (built-in)`) and **Latest available**. The false **Not installed** / **Update available** state is gone when the built-in rules already match upstream. **Update GGUF-Radar** appears only when a newer upstream version is available, and it updates the built-in rules in place with backup and rollback.

## v1.5.3c highlights

- **Notifications Clear and dismiss:** Clear in the Notifications drawer now also dismisses update notices (Anvil-LLM, llama.cpp, GGUF-Radar). Each notice has a per-item × dismiss button. Dismissed notices are remembered in `localStorage` keyed by component + version/tag (for example `anvil:1.5.3c`, `llama:b12775`, `radar:1.2.0`) so they stay cleared across refreshes and background polls, then reappear automatically when a newer version is detected. Active Copy to Local transfers are left running.

## v1.5.3b highlights

- **Updater matching:** llama.cpp, GGUF-Radar and engine installers strictly match the host OS, CPU architecture and GPU/CPU backend, so a CPU-only Linux x86_64 host is never given an OpenVINO, CUDA, Vulkan, ROCm or ARM build.
- **CPU-safe GPU pinning:** device-visibility variables such as `CUDA_VISIBLE_DEVICES` are not set on CPU-only hosts.
- **Copy to Local:** copy a NAS / remote model (and an optional matching `mmproj`) to a writable local folder, with a live progress bar in Notifications. The original on the share is never deleted.
- **llama-server start timeout:** defaults to 10 minutes, overridable with `LLM_DASH_LLAMA_START_TIMEOUT` (60–3600 seconds) for large NAS + vision models.

## v1.5.2 highlights

- **Server bar accordion:** click anywhere on a server bar to open/close its settings (buttons and capability icons keep their own actions); the `Settings` button is replaced by a rotating chevron after `Stop` / `Start`.
- **Library pills:** the `Folder` column is gone; the GGUF-Radar verdict sits at the end of the capability pills, followed by a `LOCAL` / `NAS` pill (full path on hover).
- **Updates:** checks both the llama.cpp core and Anvil-LLM itself (git checkout or GitHub, with a token option for the private repo); available updates appear in the notifications dropdown with **Info** (What's Changed popup) and **Update** buttons. **Auto-Updates** (off by default) run on a chosen day/time, back up `llm_dash.db` first and keep rollback for both components.
- **Telemetry History:** click any sparkline (CPU, GPU, VRAM, RAM, `pp tok/s`, `tg tok/s`) for a 5m / 15m / 1h / 2h chart with min/avg/max/current (`GET /api/telemetry/history`).
- **Network drives:** mount SMB/CIFS or NFS shares from Settings → Storage (read-only by default, guest or 0600 credentials file, auto-added to the Library). System mounts such as `/mnt/models` are shown as system-managed and never touched.
- **Backup & Restore:** single JSON export (`GET /api/backup/export`) and validated restore (`POST /api/backup/restore`) with an automatic pre-restore DB snapshot; secrets are never exported.
- **First-Run Setup Wizard** (fresh installs only, or Settings → Re-run) and **Factory Reset** (type `RESET`; optional local-model removal that never touches `/mnt` or network/read-only mounts).
- **Multi-modal engines:** `/v1/embeddings` (embedding models launch with `--embedding`), `/v1/images/generations` (stable-diffusion.cpp), `/v1/audio/transcriptions` (whisper.cpp) and `/v1/audio/speech` (Piper / Kokoro), with status, path config, download helpers and built-in testers in Settings.

## v1.5.1 highlights

- **Vision projectors (`mmproj`):** projector GGUFs get a `Projector` badge, a matching `mmproj*.gguf` in the model's folder is auto-paired (size-checked) and passed with `--mmproj`; per-server *Vision Projector* selector (Auto / None / a specific file).
- **Capability badges** detected from GGUF metadata, the chat template and the filename: `Chat`, `Vision`, `Tools`, `Thinking`, `Code`, `Embedding`, `MoE`, `Uncensored`.
- **Thinking / Reasoning toggle** per server (off passes `--reasoning-budget 0`).
- **Test Server** button (`POST /api/servers/{id}/test`): health, latency, `pp tok/s` and `tg tok/s`; Dashboard shows **Prompt Processing (`pp tok/s`)** above Token Throughput.
- **RAM card breakdown** (Used / Cached / Model mmap / Available) and a **download ETA** on Marketplace downloads.
- **Built-in presets:** Coding, Creative, Low VRAM / Fast.
- Library table rows keep one continuous divider under the Actions buttons.

## v1.5.0 highlights

- **GGUF-Radar** static scanner (ported from [Root0ne/gguf-radar](https://github.com/Root0ne/gguf-radar), MIT): pre-download HTTP Range header check (CLEAN / WARNING / MALICIOUS, malicious downloads blocked unless overridden), Library scan with a SQLite cache, and one-click Sanitize for writable local folders only (read-only mounts such as `/mnt/models` are never touched).
- **Server persistence:** server cards live in SQLite and sync across devices; servers that were running come back after a service restart (Settings → Auto-restore).
- **Crash auto-restart** with 3s / 6s / 10s backoff and a configurable limit (default 3).
- **CORS** on `/v1/*` for browser-based OpenAI clients; optional per-server LAN bind.

## Stack

- **Backend:** FastAPI + Uvicorn
- **Frontend:** Zero-build vanilla HTML, CSS, and ES modules
- **Theme:** Matte graphite industrial UI with a switchable Copper or Steel accent (Settings)

## Roadmap

| Slice | Focus |
| --- | --- |
| v1.0 | Shell and main layout |
| v1.1 | Live telemetry and gauges |
| v1.2 | Model library and upload |
| v1.3 | Single instance control |
| v1.4 | Live logs and multi-instance |
| v1.5 | GGUF-Radar model scanning, SQLite server sync + auto-restore, crash auto-restart, `/v1` CORS |
| v1.6 | Optional unified `/v1` router |
| v1.7 | Secure auth |
| v1.8 | Dashboard self-update and `llama.cpp` core sync |

(The table above was the original plan. The current release is v1.7.0b: see the highlights above and `CHANGELOG.md`.)
