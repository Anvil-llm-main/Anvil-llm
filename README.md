# Anvil-LLM

A self-contained control panel for running and managing local `llama.cpp` / `llama-server` inference instances.

v1.0 is the application shell and main layout only. Live telemetry, process control, model scanning, auth, and updates arrive in later slices.

## Requirements

- Python 3.11+
- Linux host (Proxmox VM or bare metal)

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn
# from the repository root:
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8080
```

Then open [http://127.0.0.1:8080](http://127.0.0.1:8080).

`GET /api/health` should return `{"status": "ok", "version": "1.0.0"}`.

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
