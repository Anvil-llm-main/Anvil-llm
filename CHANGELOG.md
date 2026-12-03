# Changelog

All notable changes to Anvil-LLM are documented here.

## v1.5.3c

- **Notifications Clear and per-item dismiss for update notices:** clicking **Clear** in the Notifications drawer clears Recent Activity and dismisses all currently shown update notices (Anvil-LLM, llama.cpp, GGUF-Radar, and any other component). Active / running Copy to Local transfers (and other in-progress transfers) are left untouched. Each update notice also has a per-item **×** dismiss button. Dismissed notices are persisted in `localStorage` under `llm-dash-dismissed-updates`, keyed by component + target version/tag (e.g. `anvil:1.5.3c`, `llama:b12775`, `radar:1.2.0`), so they stay cleared across refreshes and background polls and automatically reappear when a newer version/tag is detected. The bell badge count updates immediately on Clear or dismiss, with no page refresh required.

## v1.5.3b

- **Strict updater OS / arch / backend matching:** llama.cpp, GGUF-Radar and multi-modal engine installers now pick (or refuse) downloads by host OS (`linux` / `macos` / `windows`), CPU architecture (`x86_64` vs `arm64`) and GPU/CPU backend. A CPU-only Linux x86_64 host no longer installs the Intel OpenVINO llama.cpp build (or CUDA / Vulkan / ROCm / ARM builds) just because that archive is larger or the filename also contains `ubuntu` / `x64`.
- **CPU-safe GPU pinning:** `gpu_env()` returns no device-visibility variables on CPU-only hosts, so `CUDA_VISIBLE_DEVICES=0` is no longer set when no GPU is present.
- **Copy to Local:** Models on remote / NAS storage (CIFS, NFS, virtiofs, 9p, and other network filesystems) get a **Copy to Local** action. A confirmation popup shows size, source, a writable local destination (never `/mnt/models`), free disk space, and an option to also copy a matching vision projector (`mmproj`). The copy runs in the background with a live progress bar in the Notifications drawer (`%`, copied / total, MB/s, current file, Cancel). The original file on the NAS is never deleted.
- **Longer llama-server start timeout:** the health-check timeout defaults to 10 minutes (600s) and can be overridden with `LLM_DASH_LLAMA_START_TIMEOUT` (clamped to 60–3600 seconds) so large NAS + vision (`mmproj`) models can finish loading on a 1 Gb link.

## v1.5.3a

- Stage 4a: dynamic model switching, Home Assistant MQTT, unlimited instances + failover + multi-GPU + custom presets, in-flight requests dropdown, SSL/TLS, GGUF-Radar updater, update rollback, and per-engine Install & Configure.
