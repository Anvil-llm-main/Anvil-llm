"""Persistent SQLite configuration for Anvil-LLM."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

REPO_ROOT = Path(__file__).resolve().parent.parent
_LOCK = Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS folders (
    path TEXT PRIMARY KEY,
    recursive INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS marketplace_sources (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
"""


def default_data_dir() -> Path:
    override = os.environ.get("LLM_DASH_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if Path("/opt/llm-dash").is_dir():
        return Path("/opt/llm-dash/data")
    return REPO_ROOT / "data"


def default_models_dir() -> Path:
    if Path("/opt/llm-dash").is_dir():
        return Path("/opt/llm-dash/models")
    return REPO_ROOT / "models"


DATA_DIR = default_data_dir()
DB_PATH = DATA_DIR / "llm_dash.db"
LEGACY_JSON = DATA_DIR / "config.json"
DEFAULT_MODELS_DIR = default_models_dir()


def _secure_db_files() -> None:
    if not DB_PATH.exists():
        return
    for path in (DB_PATH, Path(f"{DB_PATH}-wal"), Path(f"{DB_PATH}-shm")):
        if path.exists():
            os.chmod(path, 0o600)


@contextmanager
def connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        conn = sqlite3.connect(str(DB_PATH), timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
            _secure_db_files()


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def normalize_folders(raw_folders: object) -> list[dict]:
    folders: list[dict] = []
    seen: set[str] = set()
    if not isinstance(raw_folders, list):
        return folders
    for item in raw_folders:
        if isinstance(item, str):
            path = item.strip()
            recursive = True
        elif isinstance(item, dict):
            path = str(item.get("path") or "").strip()
            recursive = bool(item.get("recursive", True))
        else:
            continue
        if not path:
            continue
        key = str(Path(path).expanduser())
        if key in seen:
            continue
        seen.add(key)
        folders.append({"path": key, "recursive": recursive})
    return folders


def _rows_to_folders(rows: list[sqlite3.Row]) -> list[dict]:
    return [{"path": row["path"], "recursive": bool(row["recursive"])} for row in rows]


def get_folders() -> list[dict]:
    with connect() as conn:
        _init_schema(conn)
        rows = conn.execute(
            "SELECT path, recursive FROM folders ORDER BY path COLLATE NOCASE"
        ).fetchall()
    return _rows_to_folders(rows)


def set_folders(folders: list[dict]) -> list[dict]:
    normalized = normalize_folders(folders)
    with connect() as conn:
        _init_schema(conn)
        conn.execute("DELETE FROM folders")
        conn.executemany(
            "INSERT INTO folders (path, recursive) VALUES (?, ?)",
            [(item["path"], 1 if item["recursive"] else 0) for item in normalized],
        )
        rows = conn.execute(
            "SELECT path, recursive FROM folders ORDER BY path COLLATE NOCASE"
        ).fetchall()
    return _rows_to_folders(rows)


def _migrate_legacy_json(conn: sqlite3.Connection) -> None:
    if not LEGACY_JSON.exists():
        return
    import json

    try:
        raw = json.loads(LEGACY_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    folders = normalize_folders(raw.get("folders") if isinstance(raw, dict) else [])
    if not folders:
        return
    existing = conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0]
    if existing:
        return
    conn.executemany(
        "INSERT INTO folders (path, recursive) VALUES (?, ?)",
        [(item["path"], 1 if item["recursive"] else 0) for item in folders],
    )


def _table_count(conn: sqlite3.Connection, table: str) -> int:
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    except sqlite3.Error:
        return 0


def _existing_install(conn: sqlite3.Connection) -> bool:
    """True when this database already belongs to a configured Anvil-LLM install.

    v1.5.2 First-Run Wizard guard: an install that already has a tier/settings row, saved
    server cards, or dashboard users is never treated as a fresh install.
    """
    if conn.execute("SELECT 1 FROM settings WHERE key = ?", ("tier",)).fetchone() is not None:
        return True
    return _table_count(conn, "server_configs") > 0 or _table_count(conn, "users") > 0


def _migrate_setup_flag(conn: sqlite3.Connection, existing: bool) -> None:
    if conn.execute("SELECT 1 FROM settings WHERE key = ?", (SETUP_COMPLETED_KEY,)).fetchone() is not None:
        return
    existing = existing or _table_count(conn, "server_configs") > 0 or _table_count(conn, "users") > 0
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?)",
        (SETUP_COMPLETED_KEY, "true" if existing else "false"),
    )


def ensure_layout() -> list[dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    default_models_dir().mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        _init_schema(conn)
        pre_existing = _existing_install(conn)
        _migrate_legacy_json(conn)
        # "tier" is only a legacy marker (used by the first-run wizard guard). It no longer picks Free/Pro:
        # the tier comes from the licence key, see backend/licensing.
        if conn.execute("SELECT value FROM settings WHERE key = ?", ("tier",)).fetchone() is None:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?)",
                ("tier", "free"),
            )
        from backend.auth import init_auth_schema

        init_auth_schema(conn)
        for key, value in DEFAULT_APP_SETTINGS.items():
            if conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone() is None:
                conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?)",
                    (key, value),
                )
        _migrate_setup_flag(conn, pre_existing)
        count = conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0]
        if count == 0:
            models = default_models_dir().resolve()
            models.mkdir(parents=True, exist_ok=True)
            conn.execute(
                "INSERT INTO folders (path, recursive) VALUES (?, ?)",
                (str(models), 1),
            )
        rows = conn.execute(
            "SELECT path, recursive FROM folders ORDER BY path COLLATE NOCASE"
        ).fetchall()
    _secure_db_files()
    return _rows_to_folders(rows)


SESSION_LENGTH_CHOICES = ("1", "7", "30", "90", "never")


def _session_length_setting() -> str:
    value = str(get_setting("session_length", "7") or "7").strip().lower()
    return value if value in SESSION_LENGTH_CHOICES else "7"


def get_setting(key: str, default: str | None = None) -> str | None:
    with connect() as conn:
        _init_schema(conn)
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(key: str, value: str) -> str:
    with connect() as conn:
        _init_schema(conn)
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
    return value


def get_license() -> dict:
    """Current tier + feature map, from the licence key (backend.licensing is the single feature gate)."""
    from backend.licensing import license_payload

    return license_payload()


DEFAULT_APP_SETTINGS = {
    "web_protocol": "https",
    "web_port": "443",
    "gpu_backend": "auto",
    "primary_gpu_index": "0",
    "login_required": "false",
    "unified_router_enabled": "false",
    "auto_restore_enabled": "true",
    "auto_restart_enabled": "true",
    "max_auto_restarts": "3",
    "radar_predownload_enabled": "true",
    "download_connections": "8",
    "primary_server_id": "",
    "trusted_proxies": "",
}
SETUP_COMPLETED_KEY = "setup_completed"
MAX_AUTO_RESTARTS_LIMIT = 20
VALID_PROTOCOLS = {"http", "https"}
VALID_BACKENDS = {"auto", "cuda", "vulkan", "rocm", "cpu"}


def _coerce_port(value: object, default: int = 443) -> int:
    try:
        port = int(value)
    except (TypeError, ValueError):
        return default
    if 1 <= port <= 65535:
        return port
    return default


def _coerce_index(value: object, default: int = 0) -> int:
    try:
        index = int(value)
    except (TypeError, ValueError):
        return default
    return index if index >= 0 else default


def _as_bool(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _coerce_restarts(value: object, default: int = 3) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError):
        return default
    return count if 0 <= count <= MAX_AUTO_RESTARTS_LIMIT else default


DOWNLOAD_CONNECTIONS_MIN = 1
DOWNLOAD_CONNECTIONS_MAX = 16


def _coerce_connections(value: object, default: int = 8) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError):
        return default
    return count if DOWNLOAD_CONNECTIONS_MIN <= count <= DOWNLOAD_CONNECTIONS_MAX else default


# v1.6.2i: how long a non-streamed /v1 request may wait for the running instance.
NONSTREAM_TIMEOUT_DEFAULT = 600
NONSTREAM_TIMEOUT_MIN = 30
NONSTREAM_TIMEOUT_MAX = 86400


def _strata_gpu_release_wait_seconds() -> int:
    try:
        value = int(float(get_setting("strata_gpu_release_wait_seconds", "30") or 30))
    except (TypeError, ValueError):
        value = 30
    return max(5, min(120, value))


def _before_chat_timeout_seconds() -> int:
    try:
        from backend.plugins.hooks import before_chat_timeout

        return int(before_chat_timeout())
    except Exception:  # noqa: BLE001
        return 45


def _preset_start_timeout_seconds() -> int:
    try:
        value = int(float(get_setting("preset_start_timeout_seconds", "600") or 600))
    except (TypeError, ValueError):
        value = 600
    return max(30, min(3600, value))


def nonstream_timeout_seconds() -> int:
    """Read on every request, so a change applies without a restart."""
    try:
        value = int(float(get_setting("nonstream_timeout_seconds", str(NONSTREAM_TIMEOUT_DEFAULT)) or NONSTREAM_TIMEOUT_DEFAULT))
    except (TypeError, ValueError):
        return NONSTREAM_TIMEOUT_DEFAULT
    if not NONSTREAM_TIMEOUT_MIN <= value <= NONSTREAM_TIMEOUT_MAX:
        return NONSTREAM_TIMEOUT_DEFAULT
    return value


def get_app_settings_light() -> dict:
    """Process-supervision settings (no hardware detection; cheap to call often)."""
    return {
        "auto_restore_enabled": _as_bool(get_setting("auto_restore_enabled", "true"), True),
        "auto_restart_enabled": _as_bool(get_setting("auto_restart_enabled", "true"), True),
        "max_auto_restarts": _coerce_restarts(get_setting("max_auto_restarts", "3"), 3),
        "radar_predownload_enabled": _as_bool(get_setting("radar_predownload_enabled", "true"), True),
        "download_connections": _coerce_connections(get_setting("download_connections", "8"), 8),
        "nonstream_timeout_seconds": nonstream_timeout_seconds(),
        "preset_start_timeout_seconds": _preset_start_timeout_seconds(),
        "before_chat_timeout_seconds": _before_chat_timeout_seconds(),
        "strata_gpu_release_wait_seconds": _strata_gpu_release_wait_seconds(),
        "primary_server_id": get_setting("primary_server_id", "") or "",
        "trusted_proxies": get_setting("trusted_proxies", "") or "",
        "chat_time_context_enabled": _as_bool(get_setting("chat_time_context_enabled", "true"), True),
        "chat_timezone": _chat_timezone_setting(),
        "chat_timezone_detected": _chat_timezone_detected(),
    }


def _chat_timezone_detected() -> str:
    from backend.time_context import detect_server_timezone

    return detect_server_timezone()


def _chat_timezone_setting() -> str:
    from backend.time_context import saved_timezone

    return saved_timezone()


def get_app_settings() -> dict:
    from backend.system import detect_backend

    protocol = get_setting("web_protocol", "https") or "https"
    if protocol not in VALID_PROTOCOLS:
        protocol = "https"
    default_port = 443 if protocol == "https" else 80
    port = _coerce_port(get_setting("web_port", str(default_port)), default_port)
    backend = get_setting("gpu_backend", "auto") or "auto"
    if backend not in VALID_BACKENDS:
        backend = "auto"
    primary = _coerce_index(get_setting("primary_gpu_index", "0"), 0)
    detection = detect_backend()
    return {
        "web_protocol": protocol,
        "web_port": port,
        "gpu_backend": backend,
        "primary_gpu_index": primary,
        "login_required": _as_bool(get_setting("login_required", "false"), False),
        # v1.5.10j: "Stay signed in for" — 1, 7 (default), 30, 90 or never (10 years).
        "session_length": _session_length_setting(),
        "unified_router_enabled": _as_bool(get_setting("unified_router_enabled", "false"), False),
        "inference_api_key_enabled": _as_bool(get_setting("inference_api_key_enabled", "false"), False),
        "status_api_key_enabled": _as_bool(get_setting("status_api_key_enabled", "false"), False),
        **get_app_settings_light(),
        **detection,
    }


def update_app_settings(patch: dict) -> dict:
    if "web_protocol" in patch:
        protocol = str(patch["web_protocol"]).strip().lower()
        if protocol not in VALID_PROTOCOLS:
            raise ValueError("web_protocol must be 'http' or 'https'.")
        set_setting("web_protocol", protocol)
        current_port = _coerce_port(get_setting("web_port", "443"), 443)
        if "web_port" not in patch:
            if protocol == "https" and current_port == 80:
                set_setting("web_port", "443")
            elif protocol == "http" and current_port == 443:
                set_setting("web_port", "80")
    if "web_port" in patch:
        port = _coerce_port(patch["web_port"], 0)
        if not 1 <= port <= 65535:
            raise ValueError("web_port must be between 1 and 65535.")
        set_setting("web_port", str(port))
    if "gpu_backend" in patch:
        backend = str(patch["gpu_backend"]).strip().lower()
        if backend not in VALID_BACKENDS:
            raise ValueError("gpu_backend must be auto, cuda, vulkan, rocm, or cpu.")
        set_setting("gpu_backend", backend)
    if "primary_gpu_index" in patch:
        index = _coerce_index(patch["primary_gpu_index"], -1)
        if index < 0:
            raise ValueError("primary_gpu_index must be a non-negative integer.")
        set_setting("primary_gpu_index", str(index))
    if "login_required" in patch:
        set_setting("login_required", "true" if _as_bool(patch["login_required"]) else "false")
    if "session_length" in patch:
        choice = str(patch["session_length"] or "").strip().lower()
        if choice not in SESSION_LENGTH_CHOICES:
            raise ValueError("session_length must be 1, 7, 30, 90 or never.")
        set_setting("session_length", choice)
    if "unified_router_enabled" in patch:
        set_setting("unified_router_enabled", "true" if _as_bool(patch["unified_router_enabled"]) else "false")
    for key in ("auto_restore_enabled", "auto_restart_enabled", "radar_predownload_enabled"):
        if key in patch:
            set_setting(key, "true" if _as_bool(patch[key]) else "false")
    if "max_auto_restarts" in patch:
        try:
            count = int(patch["max_auto_restarts"])
        except (TypeError, ValueError):
            count = -1
        if not 0 <= count <= MAX_AUTO_RESTARTS_LIMIT:
            raise ValueError(f"max_auto_restarts must be between 0 and {MAX_AUTO_RESTARTS_LIMIT}.")
        set_setting("max_auto_restarts", str(count))
    if "download_connections" in patch:
        count = _coerce_connections(patch["download_connections"], -1)
        if count < 0:
            raise ValueError(f"download_connections must be between {DOWNLOAD_CONNECTIONS_MIN} and {DOWNLOAD_CONNECTIONS_MAX}.")
        set_setting("download_connections", str(count))
    if "primary_server_id" in patch:
        text = str(patch["primary_server_id"] or "").strip()[:80]
        if text and any(ch.isspace() for ch in text):
            raise ValueError("primary_server_id is not a server id.")
        if text:
            from backend.servers_store import get_config

            if get_config(text) is None:
                raise ValueError("primary_server_id does not match a saved server.")
        set_setting("primary_server_id", text)
    if "trusted_proxies" in patch:
        text = str(patch["trusted_proxies"] or "").strip()[:500]
        set_setting("trusted_proxies", text)
    if "nonstream_timeout_seconds" in patch:
        raw = patch["nonstream_timeout_seconds"]
        try:
            if isinstance(raw, bool):
                raise ValueError
            value = float(raw)
        except (TypeError, ValueError):
            value = -1.0
        if not value.is_integer() or not NONSTREAM_TIMEOUT_MIN <= value <= NONSTREAM_TIMEOUT_MAX:
            raise ValueError(f"nonstream_timeout_seconds must be a whole number between {NONSTREAM_TIMEOUT_MIN} and {NONSTREAM_TIMEOUT_MAX}.")
        set_setting("nonstream_timeout_seconds", str(int(value)))
    if "preset_start_timeout_seconds" in patch:
        raw = patch["preset_start_timeout_seconds"]
        try:
            if isinstance(raw, bool):
                raise ValueError
            value = float(raw)
        except (TypeError, ValueError):
            value = -1.0
        if not value.is_integer() or not 30 <= value <= 3600:
            raise ValueError("preset_start_timeout_seconds must be a whole number between 30 and 3600.")
        set_setting("preset_start_timeout_seconds", str(int(value)))
    if "before_chat_timeout_seconds" in patch:
        raw = patch["before_chat_timeout_seconds"]
        try:
            if isinstance(raw, bool):
                raise ValueError
            value = float(raw)
        except (TypeError, ValueError):
            value = -1.0
        if not value.is_integer() or not 5 <= value <= 900:
            raise ValueError("before_chat_timeout_seconds must be a whole number between 5 and 900.")
        set_setting("before_chat_timeout_seconds", str(int(value)))
    if "strata_gpu_release_wait_seconds" in patch:
        raw = patch["strata_gpu_release_wait_seconds"]
        try:
            if isinstance(raw, bool):
                raise ValueError
            value = float(raw)
        except (TypeError, ValueError):
            value = -1.0
        if not value.is_integer() or not 5 <= value <= 120:
            raise ValueError("strata_gpu_release_wait_seconds must be a whole number between 5 and 120.")
        set_setting("strata_gpu_release_wait_seconds", str(int(value)))
    if "chat_time_context_enabled" in patch:
        set_setting("chat_time_context_enabled", "true" if _as_bool(patch["chat_time_context_enabled"], True) else "false")
    if "chat_timezone" in patch:
        from backend.time_context import valid_timezone

        text = str(patch["chat_timezone"] or "").strip()
        if text and not valid_timezone(text):
            raise ValueError("chat_timezone must be an IANA time zone name.")
        set_setting("chat_timezone", text)
    return get_app_settings()
