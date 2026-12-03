"""v1.5.3a: SSL/TLS certificate management (Settings → SSL / TLS).

* Auto-generates a local Anvil-LLM CA plus a server certificate (SANs for every hostname
  and IP) under ``<data>/tls`` — keys are 0600, the folder 0700.
* Regenerate with custom hostnames / IPs and validity, upload a custom cert + key (the
  pair is checked before saving), and download the CA (to trust on phones / PCs) or the
  server certificate.
* ``Apply to web server`` copies the active pair to nginx's ``/etc/llm-dash/certs`` when
  that folder is writable by the service user; otherwise it explains the one command to run.

Everything shells out to ``openssl`` with list arguments (no shell) and validates input.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from backend import config

router = APIRouter(prefix="/api/tls", tags=["tls"])

CA_DAYS = 3650
DEFAULT_DAYS = 825  # Apple's maximum for TLS server certificates
MAX_UPLOAD = 64 * 1024
OPENSSL_TIMEOUT = 30
_HOST_RE = re.compile(r"^(?=.{1,253}$)(\*\.)?[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$")
_PEM_CERT = re.compile(rb"-----BEGIN CERTIFICATE-----[A-Za-z0-9+/=\r\n]+-----END CERTIFICATE-----")
_PEM_KEY = re.compile(rb"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----[A-Za-z0-9+/=\r\n]+-----END (?:RSA |EC )?PRIVATE KEY-----")


def tls_dir() -> Path:
    path = config.DATA_DIR / "tls"
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def install_dir() -> Path:
    return Path(os.environ.get("LLM_DASH_TLS_INSTALL_DIR", "/etc/llm-dash/certs"))


def paths() -> dict[str, Path]:
    root = tls_dir()
    return {
        "cert": root / "cert.pem",
        "key": root / "key.pem",
        "chain": root / "fullchain.pem",
        "ca_cert": root / "anvil-ca.pem",
        "ca_key": root / "anvil-ca.key",
        "meta": root / "meta.json",
    }


def openssl() -> str:
    found = shutil.which("openssl")
    if not found:
        raise HTTPException(status_code=503, detail="openssl is not installed on this host (apt install openssl).")
    return found


def _run(args: list[str], *, input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([openssl(), *args], input=input_bytes, capture_output=True, timeout=OPENSSL_TIMEOUT, check=False)


def _write_secret(path: Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.chmod(path, 0o600)


def _write_public(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    os.chmod(path, 0o644)


# --------------------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------------------
def clean_hosts(values: list[str] | str | None) -> tuple[list[str], list[str]]:
    """Split user input into (DNS names, IP addresses); raises ValueError on anything else."""
    if isinstance(values, str):
        values = re.split(r"[\s,]+", values)
    dns: list[str] = []
    ips: list[str] = []
    for raw in values or []:
        text = str(raw or "").strip().lower()
        if not text:
            continue
        try:
            ip = str(ipaddress.ip_address(text))
            if ip not in ips:
                ips.append(ip)
            continue
        except ValueError:
            pass
        if not _HOST_RE.match(text):
            raise ValueError(f"{text[:60]!r} is not a valid hostname or IP address.")
        if text not in dns:
            dns.append(text)
    if len(dns) + len(ips) > 50:
        raise ValueError("At most 50 hostnames / IPs.")
    return dns, ips


def default_hosts() -> tuple[list[str], list[str]]:
    dns = ["localhost"]
    ips = ["127.0.0.1"]
    try:
        name = socket.gethostname().strip().lower()
        if name and _HOST_RE.match(name):
            dns += [name, f"{name}.local"]
    except OSError:
        pass
    try:
        import psutil

        for addrs in psutil.net_if_addrs().values():
            for addr in addrs:
                if addr.family == socket.AF_INET:
                    ip = ipaddress.ip_address(addr.address)
                    if not ip.is_loopback and not ip.is_link_local and str(ip) not in ips:
                        ips.append(str(ip))
    except Exception:  # noqa: BLE001
        pass
    return list(dict.fromkeys(dns)), ips[:20]


# --------------------------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------------------------
def describe_pem(pem: bytes) -> dict[str, Any]:
    proc = _run(["x509", "-noout", "-subject", "-issuer", "-startdate", "-enddate", "-serial", "-fingerprint", "-sha256", "-ext", "subjectAltName,basicConstraints", "-nameopt", "RFC2253"], input_bytes=pem)
    if proc.returncode != 0:
        raise ValueError("Not a valid PEM certificate.")
    out = proc.stdout.decode("utf-8", "replace")
    info: dict[str, Any] = {"sans": [], "is_ca": False}
    lines = out.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("subject="):
            info["subject"] = line.split("=", 1)[1].strip()
        elif line.startswith("issuer="):
            info["issuer"] = line.split("=", 1)[1].strip()
        elif line.startswith("notBefore="):
            info["not_before"] = line.split("=", 1)[1].strip()
        elif line.startswith("notAfter="):
            info["not_after"] = line.split("=", 1)[1].strip()
        elif line.startswith("serial="):
            info["serial"] = line.split("=", 1)[1].strip()
        elif "Fingerprint=" in line:
            info["fingerprint_sha256"] = line.split("=", 1)[1].strip()
        elif "Subject Alternative Name" in line and index + 1 < len(lines):
            info["sans"] = [item.strip() for item in lines[index + 1].split(",") if item.strip()]
        elif "CA:TRUE" in line:
            info["is_ca"] = True
    expiry = info.get("not_after")
    if expiry:
        try:
            stamp = time.mktime(time.strptime(expiry.replace(" GMT", ""), "%b %d %H:%M:%S %Y")) - time.timezone
            info["expires_ts"] = stamp
            info["days_left"] = int((stamp - time.time()) // 86400)
        except ValueError:
            pass
    info["self_signed"] = bool(info.get("subject") and info.get("subject") == info.get("issuer"))
    return info


def _pubkey_of_cert(pem: bytes) -> bytes:
    proc = _run(["x509", "-noout", "-pubkey"], input_bytes=pem)
    if proc.returncode != 0:
        raise ValueError("Could not read the certificate's public key.")
    return proc.stdout.strip()


def _pubkey_of_key(pem: bytes) -> bytes:
    with tempfile.TemporaryDirectory(prefix="anvil-tls-") as tmp:
        key_path = Path(tmp) / "key.pem"
        _write_secret(key_path, pem)
        proc = _run(["pkey", "-in", str(key_path), "-pubout", "-passin", "pass:"])
    if proc.returncode != 0:
        raise ValueError("The private key could not be read (encrypted keys are not supported).")
    return proc.stdout.strip()


def keys_match(cert_pem: bytes, key_pem: bytes) -> bool:
    return _pubkey_of_cert(cert_pem) == _pubkey_of_key(key_pem)


# --------------------------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------------------------
def _ensure_ca(regenerate: bool = False) -> None:
    p = paths()
    if p["ca_cert"].is_file() and p["ca_key"].is_file() and not regenerate:
        return
    with tempfile.TemporaryDirectory(prefix="anvil-tls-") as tmp:
        key = Path(tmp) / "ca.key"
        cert = Path(tmp) / "ca.pem"
        gen = _run(["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(key)])
        if gen.returncode != 0:
            raise HTTPException(status_code=500, detail="openssl could not create the CA key.")
        req = _run([
            "req", "-x509", "-new", "-key", str(key), "-sha256", "-days", str(CA_DAYS), "-out", str(cert),
            "-subj", f"/O=Anvil-LLM/CN=Anvil-LLM Local CA ({socket.gethostname()[:40] or 'host'})",
            "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign",
            "-addext", "subjectKeyIdentifier=hash",
        ])
        if req.returncode != 0:
            raise HTTPException(status_code=500, detail=f"openssl could not create the CA: {req.stderr.decode('utf-8', 'replace')[:200]}")
        _write_secret(p["ca_key"], key.read_bytes())
        _write_public(p["ca_cert"], cert.read_bytes())


def generate(hosts: list[str] | str | None = None, *, days: int = DEFAULT_DAYS, new_ca: bool = False) -> dict[str, Any]:
    """Issue a server certificate (signed by the local Anvil-LLM CA) for hostnames + IPs."""
    if not 1 <= int(days) <= 3650:
        raise ValueError("Validity must be between 1 and 3650 days.")
    dns, ips = clean_hosts(hosts) if hosts else default_hosts()
    if not dns and not ips:
        dns, ips = default_hosts()
    _ensure_ca(regenerate=new_ca)
    p = paths()
    san = ",".join([f"DNS:{name}" for name in dns] + [f"IP:{ip}" for ip in ips])
    common = (dns or ips)[0]
    with tempfile.TemporaryDirectory(prefix="anvil-tls-") as tmp:
        tmpdir = Path(tmp)
        key = tmpdir / "key.pem"
        csr = tmpdir / "req.csr"
        cert = tmpdir / "cert.pem"
        ext = tmpdir / "ext.cnf"
        ext.write_text(
            "basicConstraints=critical,CA:FALSE\n"
            "keyUsage=critical,digitalSignature,keyEncipherment\n"
            "extendedKeyUsage=serverAuth\n"
            "subjectKeyIdentifier=hash\n"
            "authorityKeyIdentifier=keyid,issuer\n"
            f"subjectAltName={san}\n",
            encoding="utf-8",
        )
        if _run(["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(key)]).returncode != 0:
            raise HTTPException(status_code=500, detail="openssl could not create the server key.")
        req = _run(["req", "-new", "-key", str(key), "-out", str(csr), "-subj", f"/O=Anvil-LLM/CN={common}"])
        if req.returncode != 0:
            raise HTTPException(status_code=500, detail="openssl could not create the certificate request.")
        sign = _run([
            "x509", "-req", "-in", str(csr), "-CA", str(p["ca_cert"]), "-CAkey", str(p["ca_key"]), "-CAcreateserial",
            "-out", str(cert), "-days", str(int(days)), "-sha256", "-extfile", str(ext),
        ])
        if sign.returncode != 0:
            raise HTTPException(status_code=500, detail=f"openssl could not sign the certificate: {sign.stderr.decode('utf-8', 'replace')[:200]}")
        cert_pem = cert.read_bytes()
        _write_secret(p["key"], key.read_bytes())
    _write_public(p["cert"], cert_pem)
    _write_public(p["chain"], cert_pem + b"\n" + p["ca_cert"].read_bytes())
    for leftover in tls_dir().glob("*.srl"):
        leftover.unlink(missing_ok=True)
    meta = {"source": "generated", "hosts": dns, "ips": ips, "days": int(days), "updated_at": time.time()}
    p["meta"].write_text(json.dumps(meta), encoding="utf-8")
    return status()


def save_upload(cert_pem: bytes, key_pem: bytes, chain_pem: bytes = b"") -> dict[str, Any]:
    if len(cert_pem) > MAX_UPLOAD or len(key_pem) > MAX_UPLOAD or len(chain_pem) > MAX_UPLOAD:
        raise ValueError("Certificate files must be under 64 KB.")
    certs = _PEM_CERT.findall(cert_pem)
    keys = _PEM_KEY.findall(key_pem)
    if not certs:
        raise ValueError("The certificate file has no PEM certificate (.crt / .pem).")
    if len(keys) != 1:
        raise ValueError("The key file must contain exactly one unencrypted PEM private key.")
    leaf = certs[0] + b"\n"
    key = keys[0] + b"\n"
    describe_pem(leaf)
    if not keys_match(leaf, key):
        raise ValueError("The private key does not match the certificate.")
    extra = b"".join(c + b"\n" for c in certs[1:]) + b"".join(c + b"\n" for c in _PEM_CERT.findall(chain_pem))
    p = paths()
    _write_secret(p["key"], key)
    _write_public(p["cert"], leaf)
    _write_public(p["chain"], leaf + extra)
    p["meta"].write_text(json.dumps({"source": "uploaded", "updated_at": time.time()}), encoding="utf-8")
    return status()


def ensure_certificate() -> bool:
    """First run: make sure a certificate exists (fast EC keys; never raises)."""
    p = paths()
    if p["cert"].is_file() and p["key"].is_file():
        return False
    try:
        if not shutil.which("openssl"):
            return False
        generate(None)
        return True
    except Exception:  # noqa: BLE001
        return False


def apply_to_webserver() -> dict[str, Any]:
    p = paths()
    if not (p["chain"].is_file() and p["key"].is_file()):
        raise HTTPException(status_code=400, detail="Generate or upload a certificate first.")
    target = install_dir()
    crt, key = target / "llm-dash.crt", target / "llm-dash.key"
    command = f"sudo install -m 0644 {p['chain']} {crt} && sudo install -m 0600 {p['key']} {key} && sudo systemctl reload nginx"
    if not target.is_dir() or not os.access(target, os.W_OK):
        return {"ok": False, "applied": False, "target": str(target), "manual_command": command,
                "message": f"{target} is not writable by the Anvil-LLM service. Run the command below once (as root) to install it."}
    try:
        tmp_crt = target / ".llm-dash.crt.new"
        _write_public(tmp_crt, p["chain"].read_bytes())
        tmp_crt.replace(crt)
        tmp_key = target / ".llm-dash.key.new"
        _write_secret(tmp_key, p["key"].read_bytes())
        tmp_key.replace(key)
    except OSError as exc:
        return {"ok": False, "applied": False, "target": str(target), "manual_command": command, "message": f"Could not write certificates: {exc.strerror}"}
    return {"ok": True, "applied": True, "target": str(target), "reload_command": "sudo systemctl reload nginx",
            "message": "Installed for nginx. Reload nginx (sudo systemctl reload nginx) to start serving it."}


def status() -> dict[str, Any]:
    p = paths()
    out: dict[str, Any] = {"present": p["cert"].is_file() and p["key"].is_file(), "openssl": bool(shutil.which("openssl"))}
    try:
        out["meta"] = json.loads(p["meta"].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        out["meta"] = {}
    if out["present"] and out["openssl"]:
        try:
            out["certificate"] = describe_pem(p["cert"].read_bytes())
        except ValueError as exc:
            out["certificate_error"] = str(exc)
    if p["ca_cert"].is_file() and out["openssl"]:
        try:
            out["ca"] = describe_pem(p["ca_cert"].read_bytes())
        except ValueError:
            out["ca"] = None
    live = install_dir() / "llm-dash.crt"
    out["webserver"] = {"path": str(live), "readable": os.access(live, os.R_OK), "writable_dir": os.access(install_dir(), os.W_OK)}
    if out["webserver"]["readable"] and out["openssl"]:
        try:
            out["webserver"]["certificate"] = describe_pem(live.read_bytes())
            mine = out.get("certificate") or {}
            out["webserver"]["matches"] = bool(mine) and mine.get("fingerprint_sha256") == out["webserver"]["certificate"].get("fingerprint_sha256")
        except (OSError, ValueError):
            pass
    out["default_hosts"] = dict(zip(("hosts", "ips"), default_hosts()))
    out["key_mode"] = oct(p["key"].stat().st_mode & 0o777) if p["key"].is_file() else None
    return out


# --------------------------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------------------------
class GenerateBody(BaseModel):
    hosts: list[str] | str | None = None
    days: int = Field(default=DEFAULT_DAYS, ge=1, le=3650)
    new_ca: bool = False


@router.get("")
def read_tls() -> dict[str, Any]:
    return status()


@router.post("/generate")
def generate_endpoint(body: GenerateBody) -> dict[str, Any]:
    try:
        return generate(body.hosts, days=body.days, new_ca=body.new_ca)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class UploadBody(BaseModel):
    cert: str = Field(..., min_length=20, max_length=MAX_UPLOAD)
    key: str = Field(..., min_length=20, max_length=MAX_UPLOAD)
    chain: str = Field(default="", max_length=MAX_UPLOAD)


@router.post("/upload")
def upload_endpoint(body: UploadBody) -> dict[str, Any]:
    try:
        return save_upload(body.cert.encode("utf-8"), body.key.encode("utf-8"), body.chain.encode("utf-8"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/apply")
def apply_endpoint() -> dict[str, Any]:
    return apply_to_webserver()


@router.get("/download/{which}")
def download(which: str, request: Request) -> Response:
    p = paths()
    files = {"ca": (p["ca_cert"], "anvil-llm-ca.crt"), "cert": (p["cert"], "anvil-llm.crt"), "fullchain": (p["chain"], "anvil-llm-fullchain.pem")}
    if which not in files:
        raise HTTPException(status_code=404, detail="Unknown certificate.")
    path, name = files[which]
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No certificate yet. Generate one first.")
    return Response(
        content=path.read_bytes(),
        media_type="application/x-x509-ca-cert",
        headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"},
    )
