"""Anvil-LLM admin authentication, sessions, and login-required guard."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse, RedirectResponse, Response as StarletteResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.config import _init_schema, connect, get_setting, set_setting
from backend.inference_key import inference_key_allows
from backend.status_key import status_key_allows

COOKIE_NAME = "anvilllm_session"
# v1.5.10j: "Stay signed in for" (Settings → Access & Security). Default 7 days.
SESSION_LENGTH_SETTING = "session_length"
SESSION_LENGTH_DAYS = {"1": 1, "7": 7, "30": 30, "90": 90, "never": 3650}  # never = 10 years
DEFAULT_SESSION_LENGTH = "7"
# Browsers cap cookie lifetime (Chrome: 400 days); sliding renewal keeps refreshing it.
COOKIE_MAX_AGE_CAP = 400 * 24 * 60 * 60
PBKDF2_ROUNDS = 200_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{3,32}$")
RECOVERY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
LOGIN_SETTING = "login_required"
ROUTER_SETTING = "unified_router_enabled"
LOGIN_WINDOW = 60.0
LOGIN_MAX_ATTEMPTS = 5

AUTH_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    recovery_key_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
"""

PUBLIC_API_PATHS = {
    "/api/health",
    "/api/auth/status",
    "/api/auth/login",
    "/api/auth/setup",
    "/api/auth/reset-password",
    # Stage 4c-5: cluster worker agent endpoints (authenticated by join token / worker secret).
    "/api/cluster/join",
    "/api/cluster/heartbeat",
    "/api/cluster/leave",
    "/cluster/anvil-worker.sh",
    "/cluster/anvil_worker.py",
    "/cluster/anvil-worker.ps1",
    "/cluster/anvil-worker.bat",
    # Bundled user manual and plugins guide. Public so first-run setup can download them before sign-in.
    "/manual.pdf",
    "/plugins-guide.pdf",
}

PUBLIC_PAGE_PATHS = {"/login"}
PUBLIC_ASSET_PREFIXES = ("/css/", "/assets/")
PUBLIC_JS_PATHS = {"/js/login.js"}
LOGIN_REDIRECT_PATHS = {"/", "/index.html", "/licenses", "/licenses.html"}

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self'; "
        "img-src 'self' data:; "
        "font-src 'self'; "
        "connect-src 'self' ws: wss:; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none'"
    ),
}

router = APIRouter(prefix="/api/auth", tags=["auth"])
_LOGIN_ATTEMPTS: dict[str, list[float]] = {}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now().strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(value: str) -> datetime:
    text = (value or "").replace("Z", "+00:00")
    return datetime.fromisoformat(text)


def init_auth_schema(conn=None) -> None:
    if conn is not None:
        conn.executescript(AUTH_SCHEMA)
        return
    with connect() as owned:
        _init_schema(owned)
        owned.executescript(AUTH_SCHEMA)


def _coerce_bool(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def login_is_required() -> bool:
    return _coerce_bool(get_setting(LOGIN_SETTING, "false"), False)


def set_login_required(enabled: bool) -> bool:
    set_setting(LOGIN_SETTING, "true" if enabled else "false")
    return enabled


def hash_secret(raw: str, *, rounds: int = PBKDF2_ROUNDS) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", raw.encode("utf-8"), salt, rounds)
    return f"pbkdf2$sha256${rounds}${salt.hex()}${digest.hex()}"


def verify_secret(raw: str, stored: str) -> bool:
    try:
        scheme, algo, rounds_s, salt_hex, digest_hex = (stored or "").split("$", 4)
        if scheme != "pbkdf2" or algo != "sha256":
            return False
        rounds = int(rounds_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", raw.encode("utf-8"), salt, rounds)
    return hmac.compare_digest(actual, expected)


def generate_recovery_key() -> str:
    parts = ["".join(secrets.choice(RECOVERY_ALPHABET) for _ in range(4)) for _ in range(4)]
    return "ANVIL-" + "-".join(parts)


def normalize_recovery_key(raw: str) -> str:
    compact = re.sub(r"[^A-Za-z0-9]", "", raw or "").upper()
    if compact.startswith("ANVIL"):
        compact = compact[5:]
    if len(compact) != 16:
        raise ValueError("Recovery key is not valid.")
    chunks = [compact[i : i + 4] for i in range(0, 16, 4)]
    return "ANVIL-" + "-".join(chunks)


def validate_username(raw: str) -> str:
    username = str(raw or "").strip()
    if not USERNAME_RE.fullmatch(username):
        raise ValueError("Username must be 3–32 letters, numbers, dots, underscores, or hyphens.")
    return username


def validate_password(raw: str) -> str:
    password = str(raw or "")
    if len(password) < 8 or len(password) > 128:
        raise ValueError("Password must be between 8 and 128 characters.")
    return password


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def has_account() -> bool:
    with connect() as conn:
        init_auth_schema(conn)
        row = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()
    return int(row["n"] if row else 0) > 0


def get_user_by_username(username: str) -> dict[str, Any] | None:
    with connect() as conn:
        init_auth_schema(conn)
        row = conn.execute(
            "SELECT id, username, password_hash, recovery_key_hash, created_at, updated_at FROM users WHERE username = ? COLLATE NOCASE",
            (username,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        init_auth_schema(conn)
        row = conn.execute(
            "SELECT id, username, password_hash, recovery_key_hash, created_at, updated_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def create_admin(username: str, password: str) -> tuple[dict[str, Any], str]:
    if has_account():
        raise ValueError("An admin account already exists.")
    name = validate_username(username)
    secret = validate_password(password)
    recovery = generate_recovery_key()
    now = _now_iso()
    with connect() as conn:
        init_auth_schema(conn)
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, recovery_key_hash, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (name, hash_secret(secret), hash_secret(normalize_recovery_key(recovery)), now, now),
        )
        user_id = int(cur.lastrowid)
    user = get_user_by_id(user_id)
    if not user:
        raise RuntimeError("Could not create the admin account.")
    return user, recovery


def update_password(user_id: int, password: str) -> None:
    secret = validate_password(password)
    with connect() as conn:
        init_auth_schema(conn)
        conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (hash_secret(secret), _now_iso(), user_id),
        )


def rotate_recovery_key(user_id: int) -> str:
    recovery = generate_recovery_key()
    with connect() as conn:
        init_auth_schema(conn)
        conn.execute(
            "UPDATE users SET recovery_key_hash = ?, updated_at = ? WHERE id = ?",
            (hash_secret(normalize_recovery_key(recovery)), _now_iso(), user_id),
        )
    return recovery


def session_length_choice() -> str:
    raw = str(get_setting(SESSION_LENGTH_SETTING, DEFAULT_SESSION_LENGTH) or DEFAULT_SESSION_LENGTH).strip().lower()
    return raw if raw in SESSION_LENGTH_DAYS else DEFAULT_SESSION_LENGTH


def set_session_length_choice(choice: str) -> str:
    clean = str(choice or "").strip().lower()
    if clean not in SESSION_LENGTH_DAYS:
        raise ValueError("Stay signed in for must be 1, 7, 30, 90 or never.")
    set_setting(SESSION_LENGTH_SETTING, clean)
    return clean


def session_lifetime() -> timedelta:
    return timedelta(days=SESSION_LENGTH_DAYS[session_length_choice()])


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    expires = _iso(_now() + session_lifetime())
    with connect() as conn:
        init_auth_schema(conn)
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (_hash_token(token), user_id, expires, _now_iso()),
        )
    return token


def revoke_session(token: str | None) -> None:
    if not token:
        return
    with connect() as conn:
        init_auth_schema(conn)
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))


def revoke_user_sessions(user_id: int, *, keep_token: str | None = None) -> None:
    with connect() as conn:
        init_auth_schema(conn)
        if keep_token:
            conn.execute(
                "DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                (user_id, _hash_token(keep_token)),
            )
        else:
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


def user_from_token(token: str | None) -> dict[str, Any] | None:
    if not token:
        return None
    with connect() as conn:
        init_auth_schema(conn)
        row = conn.execute(
            "SELECT s.token_hash, s.expires_at, u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token_hash = ?",
            (_hash_token(token),),
        ).fetchone()
        if not row:
            return None
        try:
            expires = _parse_iso(row["expires_at"])
        except ValueError:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (row["token_hash"],))
            return None
        if expires <= _now():
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (row["token_hash"],))
            return None
    return {"id": row["id"], "username": row["username"]}


def renew_session_if_due(token: str | None) -> int | None:
    """v1.5.10j: sliding sessions. When a valid session has less than (lifetime - renewal gap) left,
    push expires_at to now + lifetime (the current "Stay signed in for" setting). The gap is one day,
    or half the lifetime for short sessions, so the database is written at most about once a day per
    session (once per half day for 1-day sessions), never on every request. Existing sessions are never
    shortened. Returns the new remaining lifetime in seconds when the session was renewed (so the
    cookie can be refreshed), else None."""
    if not token:
        return None
    # Read the setting before opening the DB connection: the DB connection holds a non-reentrant lock.
    lifetime = session_lifetime()
    gap = min(timedelta(days=1), lifetime / 2)
    token_hash = _hash_token(token)
    now = _now()
    with connect() as conn:
        init_auth_schema(conn)
        row = conn.execute("SELECT expires_at FROM sessions WHERE token_hash = ?", (token_hash,)).fetchone()
        if not row:
            return None
        try:
            expires = _parse_iso(row["expires_at"])
        except ValueError:
            return None
        if expires <= now:
            return None
        if expires - now >= lifetime - gap:
            return None
        new_expires = now + lifetime
        if new_expires <= expires:
            return None
        conn.execute(
            "UPDATE sessions SET expires_at = ? WHERE token_hash = ? AND expires_at = ?",
            (_iso(new_expires), token_hash, row["expires_at"]),
        )
    return int((new_expires - now).total_seconds())


def token_from_request(request: Request) -> str | None:
    return request.cookies.get(COOKIE_NAME)


def user_from_request(request: Request) -> dict[str, Any] | None:
    return user_from_token(token_from_request(request))


def request_is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
    return proto.split(",")[0].strip().lower() == "https"


def cookie_max_age(seconds: float | None = None) -> int:
    if seconds is None:
        seconds = session_lifetime().total_seconds()
    return max(1, min(int(seconds), COOKIE_MAX_AGE_CAP))


def set_session_cookie(response: Response, request: Request, token: str, max_age: int | None = None) -> None:
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=cookie_max_age(max_age),
        httponly=True,
        samesite="lax",
        secure=request_is_https(request),
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(COOKIE_NAME, path="/")


def _peer_ip(request: Request) -> str:
    return (request.client.host if request.client else "") or "local"


def _is_loopback(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip).is_loopback
    except ValueError:
        return ip in {"localhost", "local"}


def _trusted_proxy_networks() -> list:
    raw = (get_setting("trusted_proxies", "") or "").strip()
    nets = []
    for part in raw.replace(";", ",").split(","):
        text = part.strip()
        if not text:
            continue
        try:
            nets.append(ipaddress.ip_network(text, strict=False))
        except ValueError:
            continue
    return nets


def _proxy_is_trusted(ip: str) -> bool:
    if _is_loopback(ip):
        return True
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(addr in net for net in _trusted_proxy_networks())


def _client_ip(request: Request) -> str:
    peer = _peer_ip(request)
    if not _proxy_is_trusted(peer):
        return peer
    forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    real_ip = (request.headers.get("x-real-ip") or "").strip()
    candidate = forwarded or real_ip
    if candidate:
        try:
            ipaddress.ip_address(candidate)
            return candidate
        except ValueError:
            pass
    return peer


def _rate_keys(request: Request, username: str = "") -> list[str]:
    ip = _client_ip(request)
    user = username.strip().lower()
    keys = [f"ip:{ip}"]
    if user:
        keys.append(f"user:{user}")
        keys.append(f"{ip}:{user}")
    return keys


def _prune_attempts(key: str, now: float) -> list[float]:
    return [item for item in _LOGIN_ATTEMPTS.get(key, []) if now - item < LOGIN_WINDOW]


def check_login_rate(request: Request, username: str = "") -> None:
    now = time.time()
    keys = _rate_keys(request, username)
    for key in keys:
        stamps = _prune_attempts(key, now)
        if len(stamps) >= LOGIN_MAX_ATTEMPTS:
            raise HTTPException(status_code=429, detail="Too many sign-in attempts. Try again in a minute.")
    for key in keys:
        stamps = _prune_attempts(key, now)
        stamps.append(now)
        _LOGIN_ATTEMPTS[key] = stamps


def clear_login_rate(request: Request, username: str = "") -> None:
    for key in _rate_keys(request, username):
        _LOGIN_ATTEMPTS.pop(key, None)


def is_public_path(path: str) -> bool:
    if path in PUBLIC_API_PATHS or path in PUBLIC_PAGE_PATHS or path in PUBLIC_JS_PATHS:
        return True
    if path == "/api/health":
        return True
    if path.startswith("/v1/") or path == "/v1":
        return True
    if path.startswith(PUBLIC_ASSET_PREFIXES):
        return True
    if path.startswith("/favicon"):
        return True
    if re.fullmatch(r"/api/cluster/model-copy/[A-Za-z0-9]{1,40}/\d{1,3}", path):
        # v1.6.1: model file stream for a worker; the route checks the worker secret itself.
        return True
    if path.startswith("/api/plugins/") and "/public" in path:
        # v1.6.0: a running plugin's ctx.public_route() routes (permission routes.public).
        try:
            from backend.plugins import is_public_plugin_path

            return is_public_plugin_path(path)
        except Exception:  # noqa: BLE001
            return False
    return False


def is_html_redirect_path(path: str) -> bool:
    if path in LOGIN_REDIRECT_PATHS:
        return True
    if path.startswith("/api/") or path.startswith("/ws/") or path.startswith("/js/") or path.startswith("/css/") or path.startswith("/v1"):
        return False
    if path.startswith("/favicon") or path in PUBLIC_PAGE_PATHS or path in {"/manual.pdf", "/plugins-guide.pdf"}:
        return False
    return True


def _secure_response(response: StarletteResponse) -> StarletteResponse:
    for key, value in _SECURITY_HEADERS.items():
        response.headers.setdefault(key, value)
    return response


def should_serve_login_page(user: dict | None = None) -> bool:
    if user:
        return False
    if login_is_required():
        return True
    return not has_account()


def auth_status(request: Request | None = None, user: dict[str, Any] | None = None) -> dict[str, Any]:
    current = user if user is not None else (user_from_request(request) if request is not None else None)
    return {
        "login_required": login_is_required(),
        "has_account": has_account(),
        "authenticated": bool(current),
        "username": current["username"] if current else None,
    }


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


class SetupBody(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=8, max_length=128)
    login_required: bool | None = None


class LoginBody(BaseModel):
    username: str = Field(..., min_length=1, max_length=32)
    password: str = Field(..., min_length=1, max_length=128)


class ChangePasswordBody(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class ResetPasswordBody(BaseModel):
    username: str = Field(..., min_length=1, max_length=32)
    recovery_key: str = Field(..., min_length=8, max_length=80)
    new_password: str = Field(..., min_length=8, max_length=128)


@router.get("/status")
def read_auth_status(request: Request) -> dict:
    return auth_status(request)


@router.post("/setup")
def setup_admin(body: SetupBody, request: Request, response: Response) -> dict:
    try:
        user, recovery = create_admin(body.username, body.password)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    if body.login_required is True:
        set_login_required(True)
    token = create_session(user["id"])
    set_session_cookie(response, request, token)
    return {
        **auth_status(user=user),
        "recovery_key": recovery,
        "ok": True,
    }


@router.post("/login")
def login(body: LoginBody, request: Request, response: Response) -> dict:
    check_login_rate(request, body.username)
    user = get_user_by_username(body.username)
    if not user or not verify_secret(body.password, user["password_hash"]):
        raise _http_error(401, "Username or password is incorrect.")
    clear_login_rate(request, body.username)
    token = create_session(user["id"])
    set_session_cookie(response, request, token)
    return {**auth_status(user=user), "ok": True}


@router.post("/logout")
def logout(request: Request, response: Response) -> dict:
    revoke_session(token_from_request(request))
    clear_session_cookie(response)
    return {"ok": True, "authenticated": False, "login_required": login_is_required(), "has_account": has_account()}


def _require_user(request: Request) -> dict[str, Any]:
    user = user_from_request(request)
    if not user:
        raise _http_error(401, "Authentication required.")
    return user


@router.post("/change-password")
def change_password(body: ChangePasswordBody, request: Request) -> dict:
    user_row = _require_user(request)
    record = get_user_by_id(user_row["id"])
    if not record or not verify_secret(body.current_password, record["password_hash"]):
        raise _http_error(400, "Current password is incorrect.")
    try:
        update_password(record["id"], body.new_password)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    return {"ok": True}


@router.post("/regenerate-recovery-key")
def regenerate_recovery_key(request: Request) -> dict:
    user = _require_user(request)
    recovery = rotate_recovery_key(user["id"])
    return {"ok": True, "recovery_key": recovery}


@router.post("/reset-password")
def reset_password(body: ResetPasswordBody, request: Request, response: Response) -> dict:
    check_login_rate(request, body.username)
    user = get_user_by_username(body.username)
    try:
        key = normalize_recovery_key(body.recovery_key)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    if not user or not verify_secret(key, user["recovery_key_hash"]):
        raise _http_error(401, "Username or recovery key is incorrect.")
    try:
        update_password(user["id"], body.new_password)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    recovery = rotate_recovery_key(user["id"])
    revoke_user_sessions(user["id"])
    token = create_session(user["id"])
    set_session_cookie(response, request, token)
    clear_login_rate(request, body.username)
    return {**auth_status(user=user), "ok": True, "recovery_key": recovery}


def _renewed_cookie_header(request: Request, token: str, remaining_seconds: int) -> str:
    tmp = Response()
    set_session_cookie(tmp, request, token, max_age=remaining_seconds)
    return tmp.headers["set-cookie"]


class AuthGuardMiddleware:
    """Gate the dashboard and APIs when login is required; serve /login instead."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path") or ""
        request = Request(scope, receive)
        user = user_from_request(request)

        if path == "/login" and not should_serve_login_page(user):
            await _secure_response(RedirectResponse("/", status_code=302))(scope, receive, send)
            return

        if login_is_required() and not user and not is_public_path(path):
            if status_key_allows(request, path) or inference_key_allows(request, path):
                await self.app(scope, receive, send)
                return
            if is_html_redirect_path(path):
                response = _secure_response(RedirectResponse("/login", status_code=302))
            else:
                response = _secure_response(JSONResponse({"detail": "Authentication required."}, status_code=401))
            await response(scope, receive, send)
            return
        # v1.5.10j: sliding sessions — renew at most about once a day and refresh the cookie.
        renewed = None
        token = token_from_request(request)
        if user and token and path != "/api/auth/logout":
            try:
                renewed = renew_session_if_due(token)
            except Exception:  # never block a request because a renewal write failed
                renewed = None
        if renewed is None:
            await self.app(scope, receive, send)
            return
        cookie = _renewed_cookie_header(request, token, renewed)

        async def send_with_cookie(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                already = any(k.lower() == b"set-cookie" and v.startswith(COOKIE_NAME.encode() + b"=") for k, v in headers)
                if not already:
                    headers.append((b"set-cookie", cookie.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_cookie)
