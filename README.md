<div align="center">
  <img src="frontend/assets/anvil-logo-2-wordmark.png" alt="Anvil-LLM" width="280">

  <h3>A self-hosted control panel for running local AI models with llama.cpp</h3>

  <p>
    <a href="INSTALL.md">Install guide</a> ·
    <a href="CHANGELOG.md">Changelog</a> ·
    <a href="docs/MEDIA.md">Media guide</a> ·
    <a href="docs/Anvil-LLM-User-Manual-v1.9.pdf">User Manual (PDF)</a> ·
    <a href="docs/Anvil-LLM-Plugins-Guide.pdf">Plugins Guide (PDF)</a> ·
    <a href="docs/Anvil-LLM-Plugin-Developer-Guide.pdf">Plugin Developer Guide (PDF)</a>
  </p>
</div>

Anvil-LLM is a web dashboard for running and managing local `llama.cpp` / `llama-server` inference on your own hardware. It brings server control, live telemetry, a model library and downloads, a unified OpenAI-compatible `/v1` API, image and speech engines, cluster (RPC) workers, sign-in, self-update and plugins together in one place.

v1.9 can also run Basalt, Strata and QEngine where the host and model fit. Strata and QEngine support is new. Strata needs a supported MoE family, a Prepare model step, and an NVIDIA GPU for the published CUDA engines. QEngine needs compute capability 8.6 or newer and its own checkpoint layout. Neither engine is a general GGUF runner. Lower-bit quants can be less reliable at tool calling.

## Quick start

On a fresh Ubuntu 22.04 / 24.04 or Debian 12 machine with `sudo`:

```bash
curl -fsSL https://get.anvil-llm.com/install.sh | sudo bash
```

Optional flags:

```bash
# Install the beta branch instead of main
curl -fsSL https://get.anvil-llm.com/beta/install.sh | sudo bash -s -- --beta

# HTTP only: skip nginx/HTTPS and serve directly on port 8080
curl -fsSL https://get.anvil-llm.com/install.sh | sudo bash -s -- --http
```

The installer sets up Anvil-LLM in `/opt/llm-dash` as the `llm-dash` systemd service, with nginx and a local self-signed HTTPS certificate on port 443 (unless you pass `--http`). Then open `https://<your-ip>` (or `http://<your-ip>:8080` with `--http`) and follow the First-Run Setup Wizard.

See **[INSTALL.md](INSTALL.md)** for what the installer sets up, first-run steps and handy service commands.

## Features

- **Server control:** start, stop and configure multiple `llama-server` instances from the browser, with per-server settings for context length, KV-cache quantisation, Flash Attention, MoE offload, speculative decoding and more, plus quick-switch presets and auto-tune for GPU layers.
- **Live telemetry:** CPU, GPU, VRAM and RAM gauges with sparklines and history charts, prompt processing (`pp tok/s`) and token throughput, active requests, and per-GPU rings on multi-GPU machines.
- **Model library and Marketplace:** upload or scan GGUF and safetensors models, download models with resumable parallel connections, copy models from network drives to local storage, and mount SMB/CIFS or NFS shares.
- **GGUF-Radar scanning:** a built-in static scanner checks model files before download and in the Library, and blocks downloads flagged as malicious unless you override it.
- **Vision models:** vision projectors (`mmproj`) are detected and paired automatically, with capability badges such as Chat, Vision, Tools, Thinking, Code, Embedding and MoE.
- **OpenAI-compatible API:** a unified `/v1` router offers `/v1/chat/completions`, `/v1/embeddings`, `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/transcriptions` and `/v1/audio/speech`, with API keys and CORS for browser clients.
- **Image, speech and embeddings:** image generation with stable-diffusion.cpp (including image servers, img2img, LoRAs and Flux / Qwen-Image component downloads), speech-to-text with whisper.cpp, text-to-speech with Piper or Kokoro, and embedding models.
- **Plugins and tools:** install signed plugins from the catalogue or from a zip, manage them from the Plugins page, and connect MCP servers so their tools are offered to models through the `/v1` API.
- **Cluster Control (Pro):** run one Anvil-LLM as a master and add Linux or Windows machines as workers that lend their CPU/GPU over llama.cpp RPC, with worker telemetry, automatic handling of workers that drop out, and workers that can host their own models.
- **Updates:** in-app updates and rollback for Anvil-LLM, the llama.cpp core, and each installed Strata, QEngine or Basalt engine. Check for Updates looks up GitHub releases for installed engines only. An engine update keeps the previous version for Roll back, and it is refused while a server using that engine is running. Scheduled engine updates are off by default.
- **Security and admin:** sign-in, optional HTTPS, backup and restore, a First-Run Setup Wizard and Factory Reset.

### Free and Pro

Free covers one server on one GPU. Pro (a licence key, checked offline) adds more servers, standby models, failover, multi-GPU placement, dynamic switching and Cluster Control. Engine choice itself is not a Pro feature.

## Requirements

- Python 3.11+
- Linux host (Proxmox VM or bare metal); the one-line installer supports Ubuntu 22.04 / 24.04 and Debian 12
- `git`, `cmake` and `build-essential` for Speech-to-Text (`whisper.cpp` source builds); Anvil-LLM installs these automatically on Debian/Ubuntu during **Install & Configure** when possible
- For NVIDIA GPUs, the NVIDIA driver should be installed first (`nvidia-smi` should work)

## Manual run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# from the repository root:
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8080
```

Then open [http://127.0.0.1:8080](http://127.0.0.1:8080).

`GET /api/health` returns `{"status": "ok", "version": "..."}` with the version of the build you are running.

### systemd

When Anvil-LLM runs as a systemd service it installs its drop-ins at startup if it can write to `/etc/systemd/system/<unit>.d/` (it usually runs as root): `keep-llama.conf` (llama-server keeps running across restarts), `graceful-shutdown.conf` (stop waits at most 15 seconds) and `anvil-name.conf` (the service is described as "Anvil-LLM" instead of "LLM Dash"). If it can't, the log says so; run `sudo bash deploy/install-systemd-dropins.sh` (default unit `llm-dash.service`, or pass the unit name) from the install folder instead. The unit file name stays `llm-dash.service`.

## Cluster Control (Pro)

Run one Anvil-LLM as the **master** and add other machines as **workers** that lend their CPU/GPU over llama.cpp RPC. The master needs a Pro licence (1 Pro key = 1 master, unlimited workers); workers are free and need no key. On Free the Cluster tab shows a "Pro feature" notice.

Workers only work with llama.cpp servers. Strata, QEngine and Basalt can't use them yet.

**Add a worker**

1. On the master open the **Cluster** tab. There is a **Linux command** and a **Windows command**.
2. **Linux (Debian/Ubuntu):** press **Copy command** and paste it on the worker as a user with sudo. It looks like:
   Copy the command from the Cluster tab. It downloads the installer, checks its SHA-256, and passes `--fingerprint` so the worker verifies the master's certificate.
   It installs Python if needed, joins the master, downloads the same llama.cpp build as the master, starts `rpc-server` (port 50052) and installs the `anvil-worker` systemd service.
3. **Windows 11:** press **Copy command** next to **Windows PowerShell** and paste it in PowerShell, or use the **Windows Command Prompt** command in cmd.exe, or download `anvil-worker.bat` from the Cluster tab and double-click it. It asks for the master address and join token if they were not already in the command, installs a portable Python if needed, downloads the official llama.cpp Windows **CUDA 12** `rpc-server` plus its cudart zip, prompts to add Windows Firewall rules for ports 50052 and 50070, and starts the worker in the background for this session. It then asks whether to start the worker automatically at logon (scheduled task `Anvil-Worker`, default No); change that later with menu option 6 or `anvil-worker autostart on|off|status`. Files live in `%USERPROFILE%\Anvil-Worker` (the folder that command downloads into). Older installs used `%LOCALAPPDATA%\Anvil-Worker`.
4. The worker appears in the Cluster tab within ~10 seconds, with its CPU, RAM and GPU (nvidia-smi). To use it, open a server's settings → **Cluster**, tick the worker(s) and start (or restart) the server.

Later, run `sudo anvil-worker` (Linux) or double-click `anvil-worker.bat` (Windows) for the menu: **1** add to a master, **2** remove from the master, **3** uninstall, **4** status, **5** local llama-server, **6** autostart at logon. The worker's own status page is `http://<worker>:50070/`.

`rpc-server` has no password: keep workers on your LAN or Tailscale. Open TCP 50052 (RPC) and 50070 (status page) from the master if the worker has a firewall. Splitting a model over a 1 Gbit LAN is often slow because llama.cpp RPC moves tensors between machines.

## Updating

Use the in-app **Update** button in Settings. Anvil-LLM checks one of two channels (Settings → Advanced → Update Channels):

| Channel | Branch |
|---|---|
| Stable (default) | `main` |
| Beta | `beta` (override with the `anvil_beta_branch` setting or `ANVIL_UPDATE_BRANCH`) |

A Beta user switching back to Stable is not downgraded; they stay put until Stable passes their version. If the `beta` branch does not exist, the Beta channel reports "No Beta builds are published yet". Never force-push `beta`, because the git updater fast-forwards.

llama.cpp channels: *Stable* follows the `latest` GitHub release (`v1.1.x`, whose `nightly-tag.txt` names the matching build); *Nightly* picks the newest `bNNNN` prerelease that has an asset for this host.

## Architecture

- **Backend:** FastAPI + Uvicorn
- **Frontend:** Zero-build vanilla HTML, CSS, and ES modules
- **Theme:** Matte graphite industrial UI with a switchable Copper or Steel accent (Settings)

## Changelog

See **[CHANGELOG.md](CHANGELOG.md)** for the full version history.
