"""OAuth 2.1 sign-in for remote MCP servers. Tokens stay on the Anvil host."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urljoin, urlparse

import httpx

REFRESH_SKEW_SECONDS = 60


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def pkce_pair() -> tuple[str, str]:
    verifier = _b64url(secrets.token_bytes(32))
    challenge = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


class TokenStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        os.replace(tmp, self.path)
        os.chmod(self.path, 0o600)

    def get(self, server_id: str) -> dict[str, Any]:
        item = self._read().get(server_id)
        return dict(item) if isinstance(item, dict) else {}

    def put(self, server_id: str, item: dict[str, Any]) -> None:
        data = self._read()
        data[server_id] = item
        self._write(data)

    def drop(self, server_id: str) -> None:
        data = self._read()
        if server_id in data:
            data.pop(server_id, None)
            self._write(data)


def _first_header_value(value: Any) -> str:
    return str(value or "").split(",")[0].strip()


def _forwarded_params(header: Any) -> dict[str, str]:
    """Parse the first Forwarded element (RFC 7239). Later hops are ignored."""
    first = _first_header_value(header)
    out: dict[str, str] = {}
    for item in first.split(";"):
        if "=" not in item:
            continue
        key, _, raw = item.partition("=")
        out[key.strip().lower()] = raw.strip().strip('"')
    return out


def redirect_uri(request: Any, public_url: str = "") -> str:
    base = str(public_url or "").strip().rstrip("/")
    if not base and request is not None:
        headers = getattr(request, "headers", {}) or {}
        forwarded = _forwarded_params(headers.get("forwarded"))
        proto = (
            _first_header_value(headers.get("x-forwarded-proto"))
            or forwarded.get("proto")
            or str(getattr(getattr(request, "url", None), "scheme", "") or "http")
        )
        host = (
            _first_header_value(headers.get("x-forwarded-host"))
            or forwarded.get("host")
            or str(getattr(getattr(request, "url", None), "netloc", "") or headers.get("host") or "")
        )
        base = f"{proto}://{host}".rstrip("/")
    return f"{base}/api/mcp/oauth/callback"


def resource_metadata_url(www_authenticate: str, server_url: str) -> str:
    text = www_authenticate or ""
    marker = "resource_metadata="
    lower = text.lower()
    if marker in lower:
        start = lower.index(marker) + len(marker)
        value = text[start:].strip()
        if value.startswith('"'):
            value = value[1:].split('"', 1)[0]
        else:
            value = value.split(",", 1)[0].strip()
        if value:
            return value
    parsed = urlparse(server_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path.rstrip("/")
    if path:
        return f"{origin}/.well-known/oauth-protected-resource{path}"
    return f"{origin}/.well-known/oauth-protected-resource"


async def _get_json(client: httpx.AsyncClient, url: str) -> dict[str, Any] | None:
    try:
        response = await client.get(url, headers={"Accept": "application/json"}, timeout=15)
    except httpx.HTTPError:
        return None
    if response.status_code >= 400:
        return None
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


async def discover(client: httpx.AsyncClient, server_url: str, www_authenticate: str = "") -> dict[str, Any]:
    parsed = urlparse(server_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    resource = await _get_json(client, resource_metadata_url(www_authenticate, server_url))
    if resource is None:
        resource = await _get_json(client, f"{origin}/.well-known/oauth-protected-resource")
    issuer = ""
    scopes: list[str] = []
    if resource:
        servers = resource.get("authorization_servers") or []
        if isinstance(servers, list) and servers:
            issuer = str(servers[0]).rstrip("/")
        raw_scopes = resource.get("scopes_supported") or []
        if isinstance(raw_scopes, list):
            scopes = [str(item) for item in raw_scopes if item]
    if not issuer:
        issuer = origin
    meta = await _get_json(client, f"{issuer}/.well-known/oauth-authorization-server")
    if meta is None:
        meta = await _get_json(client, f"{issuer}/.well-known/openid-configuration")
    if not meta or not meta.get("authorization_endpoint") or not meta.get("token_endpoint"):
        raise RuntimeError("The MCP server did not publish OAuth authorization metadata.")
    return {"resource": resource or {}, "issuer": issuer, "metadata": meta, "scopes": scopes, "resource_id": str((resource or {}).get("resource") or server_url)}


async def ensure_client(client: httpx.AsyncClient, discovered: dict[str, Any], cfg: dict[str, Any], callback: str) -> dict[str, str]:
    client_id = str(cfg.get("oauth_client_id") or "").strip()
    client_secret = str(cfg.get("oauth_client_secret") or "").strip()
    if client_id:
        return {"client_id": client_id, "client_secret": client_secret}
    endpoint = str((discovered.get("metadata") or {}).get("registration_endpoint") or "")
    if not endpoint:
        raise RuntimeError("This server has no client registration. Enter a client id.")
    payload = {
        "client_name": "Anvil-LLM",
        "redirect_uris": [callback],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }
    response = await client.post(endpoint, json=payload, timeout=20)
    if response.status_code >= 400:
        raise RuntimeError("Client registration failed.")
    data = response.json()
    client_id = str(data.get("client_id") or "")
    if not client_id:
        raise RuntimeError("Client registration did not return a client id.")
    return {"client_id": client_id, "client_secret": str(data.get("client_secret") or "")}


def authorization_url(discovered: dict[str, Any], *, client_id: str, callback: str, state: str, challenge: str, scope: str, resource: str) -> str:
    endpoint = str(discovered["metadata"]["authorization_endpoint"])
    query = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": callback,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "resource": resource,
    }
    if scope:
        query["scope"] = scope
    joiner = "&" if "?" in endpoint else "?"
    return f"{endpoint}{joiner}{urlencode(query)}"


async def exchange_code(client: httpx.AsyncClient, token_endpoint: str, *, code: str, callback: str, verifier: str, client_id: str, client_secret: str, resource: str) -> dict[str, Any]:
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": callback,
        "client_id": client_id,
        "code_verifier": verifier,
        "resource": resource,
    }
    if client_secret:
        data["client_secret"] = client_secret
    response = await client.post(token_endpoint, data=data, timeout=20)
    if response.status_code >= 400:
        raise RuntimeError(token_error_reason(response, "The sign-in code could not be exchanged."))
    payload = response.json()
    if not isinstance(payload, dict) or not payload.get("access_token"):
        raise RuntimeError("The token response had no access token.")
    return payload


def token_error_reason(response: Any, fallback: str) -> str:
    """Short token-endpoint failure text. Never includes tokens or secrets."""
    try:
        data = response.json()
    except Exception:  # noqa: BLE001
        data = None
    if isinstance(data, dict):
        err = str(data.get("error") or "").strip()
        desc = str(data.get("error_description") or "").strip()
        text = ": ".join(part for part in (err, desc) if part)
        if text:
            return text[:180]
    status = getattr(response, "status_code", None)
    return f"{fallback} HTTP {status}" if status else fallback


async def refresh_token(client: httpx.AsyncClient, token_endpoint: str, *, refresh: str, client_id: str, client_secret: str, resource: str) -> dict[str, Any]:
    data = {
        "grant_type": "refresh_token",
        "refresh_token": refresh,
        "client_id": client_id,
        "resource": resource,
    }
    if client_secret:
        data["client_secret"] = client_secret
    response = await client.post(token_endpoint, data=data, timeout=20)
    if response.status_code >= 400:
        raise RuntimeError("The saved sign-in could not be refreshed.")
    payload = response.json()
    if not isinstance(payload, dict) or not payload.get("access_token"):
        raise RuntimeError("The refresh response had no access token.")
    return payload


def token_record(payload: dict[str, Any], previous: dict[str, Any] | None = None) -> dict[str, Any]:
    previous = previous or {}
    expires_in = payload.get("expires_in")
    try:
        expires_at = time.time() + float(expires_in) if expires_in is not None else 0
    except (TypeError, ValueError):
        expires_at = 0
    return {
        "access_token": str(payload.get("access_token") or ""),
        "refresh_token": str(payload.get("refresh_token") or previous.get("refresh_token") or ""),
        "expires_at": expires_at,
        "token_type": str(payload.get("token_type") or "Bearer"),
        "client_id": previous.get("client_id") or "",
        "client_secret": previous.get("client_secret") or "",
        "token_endpoint": previous.get("token_endpoint") or "",
        "resource": previous.get("resource") or "",
    }


def public_status(record: dict[str, Any]) -> dict[str, Any]:
    if not record.get("access_token"):
        return {"oauth_status": "needs_sign_in", "oauth_expires_at": None}
    expires = float(record.get("expires_at") or 0)
    if expires and expires <= time.time():
        return {"oauth_status": "needs_sign_in", "oauth_expires_at": expires}
    return {"oauth_status": "connected", "oauth_expires_at": expires or None}


def needs_refresh(record: dict[str, Any]) -> bool:
    expires = float(record.get("expires_at") or 0)
    return bool(record.get("refresh_token")) and bool(expires) and expires <= time.time() + REFRESH_SKEW_SECONDS
