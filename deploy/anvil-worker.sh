#!/usr/bin/env bash
# Anvil-LLM cluster worker installer (Stage 4c-5).
#
#   Download the script, check its SHA-256 against the Cluster tab command, then:
#   sudo bash anvil-worker.sh --master https://<master> --token <join token> --fingerprint <SHA-256>
#
# Installs Python 3 if needed, fetches the anvil-worker agent from the master, then runs its
# guided setup (join, download the matching llama.cpp rpc-server, install the systemd service).
# HTTPS masters must present the certificate fingerprint from the Cluster tab (or a CA file).
# With no --master/--token it asks for them. Afterwards run `anvil-worker` for the menu:
#   1) Add worker to master  2) Remove worker  3) Uninstall  4) Status
set -euo pipefail

MASTER=""
INSECURE=""
FINGERPRINT=""
CA_FILE=""
ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --master) MASTER="${2:-}"; shift 2 ;;
    --master=*) MASTER="${1#*=}"; shift ;;
    --insecure) INSECURE="-k"; shift ;;
    --fingerprint) FINGERPRINT="${2:-}"; shift 2 ;;
    --fingerprint=*) FINGERPRINT="${1#*=}"; shift ;;
    --ca-file) CA_FILE="${2:-}"; shift 2 ;;
    --ca-file=*) CA_FILE="${1#*=}"; shift ;;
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
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3 ca-certificates curl openssl
  elif command -v dnf >/dev/null 2>&1; then
    dnf install -y python3 ca-certificates curl openssl
  else
    echo "Python 3 is required; install it and run this again." >&2
    exit 1
  fi
fi

if [[ -z "$MASTER" ]]; then
  read -r -p "Master address (e.g. https://192.168.1.143): " MASTER </dev/tty
  [[ "$MASTER" == http* ]] || MASTER="https://$MASTER"
  ARGS+=(--master "$MASTER")
fi

normalize_fp() {
  echo "$1" | tr -d ':[:space:]' | tr '[:lower:]' '[:upper:]'
}

verify_master_cert() {
  local hostport host port pem got want
  hostport="${MASTER#https://}"
  hostport="${hostport%%/*}"
  host="${hostport%%:*}"
  port="${hostport##*:}"
  [[ "$port" == "$host" ]] && port=443
  if ! command -v openssl >/dev/null 2>&1; then
    echo "openssl is required to verify the master's certificate fingerprint." >&2
    exit 1
  fi
  pem="$(mktemp)"
  echo | openssl s_client -connect "${host}:${port}" -servername "$host" 2>/dev/null | openssl x509 -out "$pem"
  got="$(normalize_fp "$(openssl x509 -in "$pem" -noout -fingerprint -sha256 | cut -d= -f2)")"
  want="$(normalize_fp "$FINGERPRINT")"
  if [[ -z "$got" || "$got" != "$want" ]]; then
    echo "Master certificate fingerprint did not match. Refusing to continue." >&2
    echo "  expected: $FINGERPRINT" >&2
    echo "  got:      $(openssl x509 -in "$pem" -noout -fingerprint -sha256 | cut -d= -f2)" >&2
    rm -f "$pem"
    exit 1
  fi
  CA_FILE="/opt/anvil-worker/master.pem"
  mkdir -p /opt/anvil-worker
  mv "$pem" "$CA_FILE"
  ARGS+=(--ca-file "$CA_FILE" --fingerprint "$FINGERPRINT")
}

CURL_TLS=()
if [[ "$MASTER" == https://* ]]; then
  if [[ -n "$FINGERPRINT" ]]; then
    verify_master_cert
    CURL_TLS=(--cacert "$CA_FILE")
  elif [[ -n "$CA_FILE" ]]; then
    CURL_TLS=(--cacert "$CA_FILE")
    ARGS+=(--ca-file "$CA_FILE")
  elif [[ -n "$INSECURE" ]]; then
    echo "Refusing --insecure: pass --fingerprint from the master's Cluster tab so the join can verify the server." >&2
    exit 1
  else
    if [[ -e /dev/tty ]]; then
      read -r -p "Master certificate SHA-256 fingerprint (from the Cluster tab): " FINGERPRINT </dev/tty
    fi
    if [[ -z "$FINGERPRINT" ]]; then
      echo "HTTPS join needs --fingerprint from the master's Cluster tab." >&2
      exit 1
    fi
    verify_master_cert
    CURL_TLS=(--cacert "$CA_FILE")
  fi
fi

mkdir -p /opt/anvil-worker
TMP="$(mktemp)"
curl -fsSL "${CURL_TLS[@]}" "${MASTER%/}/cluster/anvil_worker.py" -o "$TMP"
install -m 0755 "$TMP" /opt/anvil-worker/anvil_worker.py
rm -f "$TMP"

if [[ -e /dev/tty ]] && { : </dev/tty; } 2>/dev/null; then
  exec python3 /opt/anvil-worker/anvil_worker.py setup "${ARGS[@]}" </dev/tty
else
  exec python3 /opt/anvil-worker/anvil_worker.py setup "${ARGS[@]}"
fi
