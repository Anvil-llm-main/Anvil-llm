#!/usr/bin/env bash
# Anvil-LLM Ubuntu/Debian one-line installer
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Anvil-llm-main/Anvil-llm/main/install.sh | sudo bash
#   curl -fsSL https://raw.githubusercontent.com/Anvil-llm-main/Anvil-llm/main/install.sh | sudo bash -s -- --beta
#   curl -fsSL https://raw.githubusercontent.com/Anvil-llm-main/Anvil-llm/main/install.sh | sudo bash -s -- --http
set -euo pipefail

REPO_URL="https://github.com/Anvil-llm-main/Anvil-llm.git"
BRANCH="main"
INSTALL_DIR="/opt/llm-dash"
USE_HTTPS=1
SKIP_LLAMA=0
SKIP_RADAR=0
RUN_USER="${SUDO_USER:-$(id -un)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --beta) BRANCH="beta"; shift ;;
    --http) USE_HTTPS=0; shift ;;
    --https) USE_HTTPS=1; shift ;;
    --skip-llama) SKIP_LLAMA=1; shift ;;
    --skip-radar) SKIP_RADAR=1; shift ;;
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --user) RUN_USER="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: sudo bash install.sh [--beta] [--http|--https] [--skip-llama] [--skip-radar] [--dir /opt/llm-dash] [--user <user>]"
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ $EUID -ne 0 ]]; then
  echo "Please run with sudo: sudo bash install.sh" >&2
  exit 1
fi

if [[ "$RUN_USER" == "root" ]] && id -u ubuntu >/dev/null 2>&1; then
  RUN_USER="ubuntu"
fi
RUN_GROUP="$(id -gn "$RUN_USER")"

echo "==> Installing Anvil-LLM (branch: $BRANCH) into $INSTALL_DIR as user $RUN_USER"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
PKGS=(git curl ca-certificates python3 python3-venv python3-pip build-essential cmake openssl ffmpeg espeak-ng cifs-utils nfs-common pciutils iproute2 unzip)
if [[ $USE_HTTPS -eq 1 ]]; then
  PKGS+=(nginx)
fi
apt-get install -y -qq "${PKGS[@]}"

# Best-effort NVIDIA CUDA toolkit (nvcc) so stable-diffusion.cpp can be built with CUDA.
if command -v nvcc >/dev/null 2>&1; then
  echo "==> nvcc already present; skipping nvidia-cuda-toolkit"
elif command -v nvidia-smi >/dev/null 2>&1 || lspci 2>/dev/null | grep -qi nvidia; then
  echo "==> NVIDIA GPU detected; attempting best-effort install of nvidia-cuda-toolkit"
  if apt-get install -y -qq nvidia-cuda-toolkit; then
    echo "==> installed nvidia-cuda-toolkit"
  else
    echo "Note: nvidia-cuda-toolkit install failed or is unavailable (non-fatal)."
  fi
else
  echo "==> no NVIDIA GPU detected; skipping nvidia-cuda-toolkit"
fi

# Best-effort bubblewrap + Ubuntu AppArmor userns profile (for Programmatic Tool Calling).
# A missing package must not fail the install.
if apt-get install -y -qq bubblewrap >/dev/null 2>&1; then
  echo "==> bubblewrap installed"
  if [[ "$(sysctl -n kernel.apparmor_restrict_unprivileged_userns 2>/dev/null || echo 0)" == "1" ]] \
     && command -v apparmor_parser >/dev/null 2>&1; then
    echo "==> AppArmor restricts unprivileged user namespaces; writing /etc/apparmor.d/bwrap"
    cat <<'AA' > /etc/apparmor.d/bwrap
abi <abi/4.0>,
include <tunables/global>

profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,

  include if exists <local/bwrap>
}
AA
    apparmor_parser -r /etc/apparmor.d/bwrap || echo "Warning: could not reload the bwrap AppArmor profile (non-fatal)."
  fi
else
  echo "Note: bubblewrap is not available from apt; continuing without it (optional sandbox)."
fi

# Clone or update repo
if [[ -d "$INSTALL_DIR/.git" ]]; then
  echo "==> Updating existing checkout in $INSTALL_DIR"
  sudo -u "$RUN_USER" git -C "$INSTALL_DIR" fetch origin "$BRANCH"
  sudo -u "$RUN_USER" git -C "$INSTALL_DIR" checkout "$BRANCH"
  sudo -u "$RUN_USER" git -C "$INSTALL_DIR" pull --ff-only origin "$BRANCH"
else
  mkdir -p "$INSTALL_DIR"
  chown "$RUN_USER:$RUN_GROUP" "$INSTALL_DIR"
  sudo -u "$RUN_USER" git clone --branch "$BRANCH" "$REPO_URL" "$INSTALL_DIR"
fi

# Python venv & dependencies
echo "==> Setting up Python virtual environment"
if [[ ! -x "$INSTALL_DIR/.venv/bin/python" ]]; then
  sudo -u "$RUN_USER" python3 -m venv "$INSTALL_DIR/.venv"
fi
sudo -u "$RUN_USER" "$INSTALL_DIR/.venv/bin/pip" install --upgrade -q pip
sudo -u "$RUN_USER" "$INSTALL_DIR/.venv/bin/pip" install -q -r "$INSTALL_DIR/requirements.txt"

# Pull latest compatible llama.cpp build (auto-detects CUDA / ROCm / Vulkan / CPU)
if [[ $SKIP_LLAMA -eq 0 ]]; then
  echo "==> Downloading latest compatible llama.cpp build (auto-detecting CUDA / ROCm / Vulkan / CPU)"
  sudo -u "$RUN_USER" env INSTALL_DIR="$INSTALL_DIR" "$INSTALL_DIR/.venv/bin/python" - <<'PYEOF' || \
    echo "Warning: automatic llama.cpp install skipped/failed — you can install it from Settings in Anvil."
import asyncio, os, sys
os.chdir(os.environ["INSTALL_DIR"])
sys.path.insert(0, os.environ["INSTALL_DIR"])
from backend.updater.anvil import apply_core
res = asyncio.run(apply_core(restart_servers=False))
print("llama.cpp ready:", res.get("installed_version") or res.get("ok"))
PYEOF
fi

# Pull latest GGUF Radar rules/engine from upstream
if [[ $SKIP_RADAR -eq 0 ]]; then
  echo "==> Downloading latest GGUF Radar"
  sudo -u "$RUN_USER" env INSTALL_DIR="$INSTALL_DIR" "$INSTALL_DIR/.venv/bin/python" - <<'PYEOF' || \
    echo "Warning: automatic GGUF Radar update skipped/failed — built-in rules remain active and you can update from Settings in Anvil."
import asyncio, os, sys
os.chdir(os.environ["INSTALL_DIR"])
sys.path.insert(0, os.environ["INSTALL_DIR"])
from backend.updater import radar
res = asyncio.run(radar.apply())
print("GGUF Radar ready:", (res.get("installed") or {}).get("version") or res.get("ok"))
PYEOF
fi

# systemd service
BIND_HOST="127.0.0.1"
[[ $USE_HTTPS -eq 0 ]] && BIND_HOST="0.0.0.0"

cat <<UNIT > /etc/systemd/system/llm-dash.service
[Unit]
Description=Anvil-LLM local inference control panel
After=network.target

[Service]
Type=simple
User=$RUN_USER
Group=$RUN_GROUP
WorkingDirectory=$INSTALL_DIR
ExecStart=$INSTALL_DIR/.venv/bin/uvicorn backend.main:app --host $BIND_HOST --port 8080
Restart=always
RestartSec=3
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
UNIT

if [[ -x "$INSTALL_DIR/deploy/install-systemd-dropins.sh" ]]; then
  bash "$INSTALL_DIR/deploy/install-systemd-dropins.sh" llm-dash.service || true
fi

systemctl daemon-reload
systemctl enable --now llm-dash.service

# Optional HTTPS via nginx with self-signed cert
HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
[[ -z "$HOST_IP" ]] && HOST_IP="127.0.0.1"

if [[ $USE_HTTPS -eq 1 ]]; then
  echo "==> Configuring nginx HTTPS reverse proxy"
  CERT_DIR="/etc/ssl/anvil-llm"
  mkdir -p "$CERT_DIR"
  if [[ ! -f "$CERT_DIR/anvil.crt" || ! -f "$CERT_DIR/anvil.key" ]]; then
    openssl req -x509 -nodes -newkey rsa:2048 -days 3650 \
      -keyout "$CERT_DIR/anvil.key" -out "$CERT_DIR/anvil.crt" \
      -subj "/CN=Anvil-LLM" \
      -addext "subjectAltName=IP:$HOST_IP,IP:127.0.0.1,DNS:localhost" >/dev/null 2>&1
    chmod 600 "$CERT_DIR/anvil.key"
  fi
  cat <<NGX > /etc/nginx/sites-available/anvil-llm
server {
    listen 80 default_server;
    listen [::]:80 default_server;
    return 301 https://\$host\$request_uri;
}

server {
    listen 443 ssl default_server;
    listen [::]:443 ssl default_server;

    ssl_certificate     $CERT_DIR/anvil.crt;
    ssl_certificate_key $CERT_DIR/anvil.key;

    client_max_body_size 0;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto https;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_buffering off;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }
}
NGX
  rm -f /etc/nginx/sites-enabled/default
  ln -sf /etc/nginx/sites-available/anvil-llm /etc/nginx/sites-enabled/anvil-llm
  nginx -t
  systemctl enable --now nginx
  systemctl reload nginx
fi

# Wait briefly for health endpoint
HEALTH_URL="http://127.0.0.1:8080/api/health"
for _ in $(seq 1 15); do
  if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo ""
echo "============================================"
echo " Anvil-LLM installed!"
if [[ $USE_HTTPS -eq 1 ]]; then
  echo " Open: https://$HOST_IP"
  echo " (Accept the self-signed browser certificate)"
else
  echo " Open: http://$HOST_IP:8080"
fi
echo " Anvil-LLM service: sudo systemctl status llm-dash"
echo " Anvil-LLM logs:    sudo journalctl -u llm-dash -f"
echo "============================================"
