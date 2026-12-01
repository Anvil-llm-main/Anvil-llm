"""Persistent SQLite configuration for LLM Dash."""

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


def ensure_layout() -> list[dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    default_models_dir().mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        _init_schema(conn)
        _migrate_legacy_json(conn)
        if conn.execute("SELECT value FROM settings WHERE key = ?", ("tier",)).fetchone() is None:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?)",
                ("tier", "free"),
            )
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


VALID_TIERS = {"free", "pro"}
TIER_FEATURES = {
    "free": {"multi_server": False, "standby_models": False, "multi_gpu": False},
    "pro": {"multi_server": True, "standby_models": True, "multi_gpu": True},
}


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


def license_payload(tier: str) -> dict:
    resolved = "pro" if tier == "pro" else "free"
    return {
        "tier": resolved,
        "features": dict(TIER_FEATURES[resolved]),
        "mode": "dev-toggle",
    }


def get_license() -> dict:
    return license_payload(get_setting("tier", "free") or "free")


def set_tier(tier: str) -> dict:
    if tier not in VALID_TIERS:
        raise ValueError("tier must be 'free' or 'pro'.")
    set_setting("tier", tier)
    return get_license()
