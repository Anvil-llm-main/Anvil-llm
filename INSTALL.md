# Anvil-LLM Quick Install Guide (Ubuntu / Debian)

## 1. One-Line Install

On a fresh Ubuntu 22.04 / 24.04 (or Debian 12) VM with `sudo`:

```bash
curl -fsSL https://raw.githubusercontent.com/Anvil-llm-main/Anvil-llm/main/install.sh | sudo bash
```

### Optional flags
- **Install from `beta` branch:**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/Anvil-llm-main/Anvil-llm/main/install.sh | sudo bash -s -- --beta
  ```
- **HTTP only (skip nginx/HTTPS, run directly on port 8080):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/Anvil-llm-main/Anvil-llm/main/install.sh | sudo bash -s -- --http
  ```

## 2. What It Sets Up
- Installs Python 3 venv, build tools (`git`, `cmake`, `build-essential`), and `bubblewrap` (plus Ubuntu 24.04 AppArmor `bwrap` profile for Programmatic Tool Calling).
- Clones Anvil-LLM into `/opt/llm-dash`, installs Python dependencies in `/opt/llm-dash/.venv`, and downloads the latest matching `llama.cpp` build (auto-detecting CUDA, ROCm, Vulkan, or CPU; pass `--skip-llama` (skip llama.cpp) and `--skip-radar` (skip GGUF Radar) to skip).
- Creates and starts the `llm-dash` systemd service (with Anvil drop-ins so running `llama-server` processes survive restarts).
- Sets up nginx on port 443 with a local self-signed TLS certificate (unless `--http` is passed).

## 3. First Run
1. Open `https://<VM-IP>` in your browser (or `http://<VM-IP>:8080` if you used `--http`).
2. Accept the local self-signed certificate warning.
3. Follow the **First-Run Setup Wizard** to create your account and download a starter model.
4. Under **Settings**, use **Install & Configure** to install `llama.cpp` (and optional Image / Speech engines).
   - For NVIDIA GPUs, make sure the NVIDIA driver is installed first (`nvidia-smi` should work before starting GPU inference).

## 4. Handy Commands
- **Check status:** `sudo systemctl status llm-dash`
- **Restart:** `sudo systemctl restart llm-dash`
- **Live logs:** `sudo journalctl -u llm-dash -f`
- **Updates:** Use the in-app **Update** button in Anvil's Settings.
