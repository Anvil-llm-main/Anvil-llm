#!/usr/bin/env bash
# Anvil-LLM cluster worker installer (Stage 4c-5).
#
#   curl -fsSL -k https://<master>/cluster/anvil-worker.sh | sudo bash -s -- \
#        --master https://<master> --token <join token> --insecure
#
# Installs Python 3 if needed, fetches the anvil-worker agent from the master, then runs its
# guided setup (join, download the matching llama.cpp rpc-server, install the systemd service).
# With no --master/--token it asks for them. Afterwards run `anvil-worker` for the menu:
#   1) Add worker to master  2) Remove worker  3) Uninstall  4) Status
set -euo pipefail

MASTER=""
INSECURE=""
ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --master) MASTER="${2:-}"; shift 2 ;;
    --master=*) MASTER="${1#*=}"; shift ;;
    --insecure) INSECURE="-k"; shift ;;
    *) shift ;;
  esac
done

if [[ $(id -u) -ne 0 ]]; then
  echo "Please run as root (sudo) so the worker can be installed as a service." >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "Installing python3 …"
  if command -v apt-get >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3 ca-certificates curl
  elif command -v dnf >/dev/null 2>&1; then
    dnf install -y python3 ca-certificates curl
  else
    echo "Python 3 is required; install it and run this again." >&2
    exit 1
  fi
fi

if [[ -z "$MASTER" ]]; then
  read -r -p "Master address (e.g. https://192.168.1.143): " MASTER </dev/tty
  [[ "$MASTER" == http* ]] || MASTER="https://$MASTER"
  ARGS+=(--master "$MASTER")
  if [[ "$MASTER" == https://* && -z "$INSECURE" ]]; then INSECURE="-k"; ARGS+=(--insecure); fi
fi

mkdir -p /opt/anvil-worker
TMP="$(mktemp)"
curl -fsSL $INSECURE "${MASTER%/}/cluster/anvil_worker.py" -o "$TMP"
install -m 0755 "$TMP" /opt/anvil-worker/anvil_worker.py
rm -f "$TMP"

if [[ -e /dev/tty ]] && { : </dev/tty; } 2>/dev/null; then
  exec python3 /opt/anvil-worker/anvil_worker.py setup "${ARGS[@]}" </dev/tty
else
  exec python3 /opt/anvil-worker/anvil_worker.py setup "${ARGS[@]}"
fi
