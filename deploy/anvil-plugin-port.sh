#!/usr/bin/env bash
# Anvil-LLM v1.6.1: open a plugin's port in ufw to the local subnet only (never from Anywhere).
#   sudo bash deploy/anvil-plugin-port.sh PORT [tcp|udp] [SUBNET]
# SUBNET defaults to the network of the interface that holds the default route (e.g. 10.0.0.0/24).
# Anvil does this by itself when a plugin with its own port is enabled, if it runs as root or has
# passwordless sudo for ufw; otherwise Settings -> Plugins shows this command.
set -euo pipefail
PORT="${1:-}"
PROTO="${2:-tcp}"
SUBNET="${3:-}"
if [ "$(id -u)" -ne 0 ]; then echo "Please run with sudo." >&2; exit 1; fi
case "$PORT" in ''|*[!0-9]*) echo "Usage: $0 PORT [tcp|udp] [SUBNET]" >&2; exit 2 ;; esac
if [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then echo "Bad port" >&2; exit 2; fi
case "$PROTO" in tcp|udp) ;; *) echo "Protocol must be tcp or udp" >&2; exit 2 ;; esac
if ! command -v ufw >/dev/null 2>&1; then echo "ufw is not installed; nothing to do."; exit 0; fi
if [ -z "$SUBNET" ]; then
  IFACE="$(ip -4 route show default 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}')"
  [ -n "$IFACE" ] && SUBNET="$(ip -4 route show dev "$IFACE" scope link 2>/dev/null | awk '$1 ~ /\// {print $1; exit}')"
fi
case "$SUBNET" in
  ''|0.0.0.0/0|any|Anywhere) echo "Could not detect the local subnet. Pass it as the third argument (e.g. 10.0.0.0/24)." >&2; exit 3 ;;
esac
ufw allow from "$SUBNET" to any port "$PORT" proto "$PROTO" comment "Anvil-LLM plugin"
echo "Allowed $PROTO/$PORT from $SUBNET."
