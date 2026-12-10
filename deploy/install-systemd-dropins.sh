#!/usr/bin/env bash
# Anvil-LLM v1.6.0: install the systemd drop-ins for the dashboard service.
#   sudo bash deploy/install-systemd-dropins.sh [unit-name]     (default: llm-dash.service)
# Installs graceful-shutdown.conf (TimeoutStopSec=15), keep-llama.conf (KillMode=process) and
# anvil-name.conf (Description=Anvil-LLM), then reloads systemd. Safe to run more than once.
# The installer runs this; Anvil also does it by itself at start when it is allowed to.
set -euo pipefail
UNIT="${1:-llm-dash.service}"
case "$UNIT" in *.service) ;; *) UNIT="$UNIT.service" ;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/llm-dash.service.d"
DEST="/etc/systemd/system/$UNIT.d"
if [ "$(id -u)" -ne 0 ]; then
  echo "Please run with sudo." >&2
  exit 1
fi
mkdir -p "$DEST"
for f in graceful-shutdown.conf keep-llama.conf anvil-name.conf; do
  install -m 0644 "$SRC/$f" "$DEST/$f"
  echo "installed $DEST/$f"
done
systemctl daemon-reload
echo "Done. The new stop timeout and name apply from the next restart: sudo systemctl restart $UNIT"
