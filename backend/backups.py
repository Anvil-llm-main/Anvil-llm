"""v1.5.2: SQLite snapshots plus single-file Backup & Restore (Free & Pro)."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from backend import __version__
from backend import config

router = APIRouter(prefix="/api/backup", tags=["backup"])

BACKUP_FORMAT = "anvil-llm-backup"
BACKUP_SCHEMA_VERSION = 1
MAX_BACKUP_BYTES = 8 * 1024 * 1024

# Never exported or restored: raw secrets, password/session material, per-install state.
SENSITIVE_SETTING_KEYS = {
    "inference_api_key",
    "status_api_key",
    "auth_secret",
    "session_secret",
    "github_token",
    "switch_webhooks",  # v1.5.3a: webhook URLs can embed tokens
}
_SENSITIVE_PATTERN = re.compile(r"(secret|token|password|passwd|hash|credential|private)", re.I)
# Install-local markers that must not be copied between machines.
LOCAL_ONLY_SETTING_KEYS = {
    "servers_localstorage_migrated",
    "auto_update_last_run",
    "setup_completed",
}

SERVER_COLUMNS = (
    "id", "position", "name", "port", "model", "standby_model", "ctx_size", "gpu_layers", "threads",
    "temp", "extra_flags", "lan_bind", "enabled_capabilities", "desired_running", "card", "start_payload",
    "updated_at", "mmproj", "thinking_enabled", "preset",
)

# v1.8.1h: selective Backup & Restore categories. Missing / empty filter = every category.
BACKUP_CATEGORIES = (
    "backend",       # Backend / General settings
    "media",         # Image / Media settings
    "servers",       # Server configs
    "presets",       # Custom presets
    "storage",       # Model folders & storage mounts
    "marketplace",   # Marketplace sources
    "switching",     # Per-client switching defaults
    "chat_history",  # Built-in Chat history for the signed-in user only
)
MEDIA_SETTING_PREFIXES = (
    "media_", "image_", "engine_image", "tts_", "stt_", "voice_", "kokoro_", "piper_", "civitai",
)


def backups_dir() -> Path:
    path = config.DATA_DIR / "backups"
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def snapshot_db(label: str, *, dest: Path | None = None) -> Path | None:
    """Consistent copy of llm_dash.db (sqlite online backup API), mode 0600."""
    source = config.DB_PATH
    if not source.exists():
        return None
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-") or "snapshot"
    target = dest or (backups_dir() / f"llm_dash.db.{safe}-{time.strftime('%Y%m%d-%H%M%S')}")
    target.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(str(source), timeout=30)
    try:
        dst = sqlite3.connect(str(target))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    os.chmod(target, 0o600)
    return target


def is_sensitive_setting(key: str) -> bool:
    if key in SENSITIVE_SETTING_KEYS:
        return True
    if key.endswith("_enabled"):
        return False
    return bool(_SENSITIVE_PATTERN.search(key))


def is_media_setting(key: str) -> bool:
    low = str(key or "").strip().lower()
    return any(low.startswith(prefix) for prefix in MEDIA_SETTING_PREFIXES)


def parse_categories(value: Any) -> set[str] | None:
    """Return selected category ids, or None when the caller wants every category."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        items = [part.strip().lower() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = [str(part).strip().lower() for part in value if str(part).strip()]
    else:
        raise ValueError("Backup categories must be a list or comma-separated string.")
    if not items:
        raise ValueError("Select at least one backup category.")
    unknown = [item for item in items if item not in BACKUP_CATEGORIES]
    if unknown:
        label = "categories" if len(unknown) > 1 else "category"
        raise ValueError(f"Unknown backup {label}: {', '.join(unknown)}.")
    return set(items)


def _want(categories: set[str] | None, name: str) -> bool:
    return categories is None or name in categories


def _rows(conn: sqlite3.Connection, sql: str) -> list[dict[str, Any]]:
    try:
        return [dict(row) for row in conn.execute(sql).fetchall()]
    except sqlite3.Error:
        return []


def build_export(categories: Any = None, user: str = "local") -> dict[str, Any]:
    selected = parse_categories(categories)
    from backend.servers_store import init_schema as init_servers
    from backend.storage.mounts import init_schema as init_mounts, public_mount

    with config.connect() as conn:
        config._init_schema(conn)
        init_servers(conn)
        init_mounts(conn)
        settings_rows = _rows(conn, "SELECT key, value FROM settings ORDER BY key")
        folders = _rows(conn, "SELECT path, recursive FROM folders ORDER BY path")
        servers = _rows(conn, f"SELECT {', '.join(SERVER_COLUMNS)} FROM server_configs ORDER BY position")
        sources = _rows(conn, "SELECT id, name, url, enabled, created_at FROM marketplace_sources ORDER BY created_at")
        mounts = _rows(conn, "SELECT * FROM storage_mounts ORDER BY name")
        # v1.5.3a: custom presets + per-client switching defaults.
        from backend.presets import _ensure as init_presets
        from backend.switching import init_schema as init_switching

        init_presets(conn)
        init_switching(conn)
        presets = _rows(conn, "SELECT name, description, values_json FROM custom_presets ORDER BY name")
        client_defaults = _rows(conn, "SELECT match_type, pattern, model, ctx_size, server_id FROM switch_client_defaults ORDER BY id")
    settings: dict[str, str] = {}
    excluded: list[str] = []
    for row in settings_rows:
        key = str(row["key"])
        if is_sensitive_setting(key):
            excluded.append(key)
            continue
        if key in LOCAL_ONLY_SETTING_KEYS:
            continue
        media = is_media_setting(key)
        if media and not _want(selected, "media"):
            continue
        if not media and not _want(selected, "backend"):
            continue
        settings[key] = row["value"]
    for item in servers:
        for key in ("enabled_capabilities", "card", "start_payload"):
            try:
                item[key] = json.loads(item.get(key) or "{}")
            except ValueError:
                item[key] = {}
    payload: dict[str, Any] = {
        "format": BACKUP_FORMAT,
        "schema_version": BACKUP_SCHEMA_VERSION,
        "app": "Anvil-LLM",
        "app_version": __version__,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "categories": sorted(selected) if selected is not None else list(BACKUP_CATEGORIES),
        "excluded": {
            "settings": sorted(excluded),
            "note": (
                "Secrets are never exported: dashboard user accounts and password hashes, sessions, the "
                "inference API key, GitHub tokens, and network-share passwords stay on this machine. "
                "Re-enter share passwords after restoring on a new host."
            ),
        },
    }
    if _want(selected, "backend") or _want(selected, "media"):
        payload["settings"] = settings
    if _want(selected, "storage"):
        payload["folders"] = [{"path": row["path"], "recursive": bool(row["recursive"])} for row in folders]
        payload["mounts"] = [public_mount(row) for row in mounts]
    if _want(selected, "servers"):
        payload["servers"] = servers
    if _want(selected, "marketplace"):
        payload["marketplace_sources"] = sources
    if _want(selected, "presets"):
        payload["custom_presets"] = [
            {"name": row["name"], "description": row["description"], "values": json.loads(row["values_json"] or "{}")} for row in presets
        ]
    if _want(selected, "switching"):
        payload["switch_client_defaults"] = client_defaults
    if _want(selected, "chat_history"):
        from backend.chat_history import load_for

        payload["chat_history"] = {"user": user, "history": load_for(user)}
    return payload


@router.get("/export")
def export_backup(request: Request, categories: str | None = Query(default=None)) -> JSONResponse:
    try:
        from backend.session_key import request_user

        payload = build_export(categories, user=request_user(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return JSONResponse(
        payload,
        headers={"Content-Disposition": f'attachment; filename="anvil-llm-backup-{stamp}.json"'},
    )


def validate_backup(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Backup file must be a JSON object.")
    if data.get("format") != BACKUP_FORMAT:
        raise ValueError("This is not an Anvil-LLM backup file.")
    try:
        schema = int(data.get("schema_version"))
    except (TypeError, ValueError):
        raise ValueError("Backup schema_version is missing.") from None
    if schema < 1 or schema > BACKUP_SCHEMA_VERSION:
        raise ValueError(f"Unsupported backup schema_version {schema}.")
    for key, kind in (("settings", dict), ("folders", list), ("servers", list), ("marketplace_sources", list), ("mounts", list),
                      ("custom_presets", list), ("switch_client_defaults", list)):
        if key in data and not isinstance(data[key], kind):
            raise ValueError(f"Backup field '{key}' has the wrong type.")
    for item in data.get("servers") or []:
        if not isinstance(item, dict) or not str(item.get("id") or "").strip():
            raise ValueError("Every backed-up server needs an id.")
    for item in data.get("folders") or []:
        if not isinstance(item, dict) or not str(item.get("path") or "").startswith("/"):
            raise ValueError("Every backed-up folder needs an absolute path.")
    return data


def _dump(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value if value is not None else {})


def restore_backup(data: dict[str, Any], categories: Any = None) -> dict[str, Any]:
    from backend.servers_store import init_schema as init_servers
    from backend.storage.mounts import init_schema as init_mounts, restore_mount_rows

    validate_backup(data)
    selected = parse_categories(categories if categories is not None else data.get("restore_categories"))
    snapshot = snapshot_db("pre-restore")
    counts = {"settings": 0, "folders": 0, "servers": 0, "marketplace_sources": 0, "mounts": 0}
    with config.connect() as conn:
        config._init_schema(conn)
        init_servers(conn)
        init_mounts(conn)
        if _want(selected, "backend") or _want(selected, "media"):
            for key, value in (data.get("settings") or {}).items():
                key = str(key)[:120]
                if is_sensitive_setting(key) or key in LOCAL_ONLY_SETTING_KEYS:
                    continue
                media = is_media_setting(key)
                if media and not _want(selected, "media"):
                    continue
                if not media and not _want(selected, "backend"):
                    continue
                conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, str(value)[:4096]),
                )
                counts["settings"] += 1
        if _want(selected, "storage") and "folders" in data:
            folders = config.normalize_folders(data.get("folders"))
            conn.execute("DELETE FROM folders")
            conn.executemany(
                "INSERT INTO folders (path, recursive) VALUES (?, ?)",
                [(item["path"], 1 if item["recursive"] else 0) for item in folders],
            )
            counts["folders"] = len(folders)
        if _want(selected, "servers") and "servers" in data:
            conn.execute("DELETE FROM server_configs")
            for index, item in enumerate(data.get("servers") or []):
                row = {col: item.get(col) for col in SERVER_COLUMNS}
                row["id"] = str(row["id"]).strip()[:80]
                row["position"] = int(row.get("position") if row.get("position") is not None else index)
                row["name"] = str(row.get("name") or "")[:80]
                row["port"] = int(row.get("port") or 1234)
                for col in ("model", "standby_model", "extra_flags", "preset"):
                    row[col] = str(row.get(col) or "")
                row["mmproj"] = str(row.get("mmproj") or "auto")
                for col in ("ctx_size", "gpu_layers", "threads"):
                    row[col] = int(row.get(col) or 0)
                row["temp"] = float(row.get("temp") if row.get("temp") is not None else 0.7)
                row["lan_bind"] = 1 if row.get("lan_bind") else 0
                row["desired_running"] = 1 if row.get("desired_running") else 0
                row["thinking_enabled"] = 0 if row.get("thinking_enabled") in (0, False, "0") else 1
                row["updated_at"] = float(row.get("updated_at") or time.time())
                for col in ("enabled_capabilities", "card", "start_payload"):
                    row[col] = _dump(row.get(col))
                conn.execute(
                    f"INSERT INTO server_configs ({', '.join(SERVER_COLUMNS)}) VALUES ({', '.join(':' + c for c in SERVER_COLUMNS)})",
                    row,
                )
                counts["servers"] += 1
            conn.execute(
                "INSERT INTO settings (key, value) VALUES ('servers_localstorage_migrated', 'true') "
                "ON CONFLICT(key) DO UPDATE SET value = 'true'"
            )
        if _want(selected, "marketplace") and "marketplace_sources" in data:
            conn.execute("DELETE FROM marketplace_sources")
            for item in data.get("marketplace_sources") or []:
                if not isinstance(item, dict) or not item.get("id") or not item.get("url"):
                    continue
                conn.execute(
                    "INSERT OR REPLACE INTO marketplace_sources (id, name, url, enabled, created_at) VALUES (?, ?, ?, ?, ?)",
                    (str(item["id"])[:80], str(item.get("name") or "")[:120], str(item["url"])[:2000],
                     1 if item.get("enabled", True) else 0, str(item.get("created_at") or "")),
                )
                counts["marketplace_sources"] += 1
        if _want(selected, "storage") and "mounts" in data:
            counts["mounts"] = restore_mount_rows(conn, data.get("mounts") or [])
    counts.update(_restore_stage4(data, selected))
    if _want(selected, "chat_history") and isinstance(data.get("chat_history"), dict):
        from backend.chat_history import save_for

        history = data["chat_history"].get("history") if isinstance(data["chat_history"].get("history"), dict) else data["chat_history"]
        # Restore writes only the signed-in user's row. The exported user name is a label.
        save_for(str(data.get("_restore_user") or "local"), history if isinstance(history, dict) else {}, force=True)
    return {
        "ok": True,
        "restored": counts,
        "pre_restore_snapshot": str(snapshot) if snapshot else None,
        "app_version": __version__,
        "backup_version": data.get("app_version"),
    }


def _restore_stage4(data: dict[str, Any], categories: set[str] | None = None) -> dict[str, int]:
    """v1.5.3a: custom presets + client defaults (validated through their own modules)."""
    from backend import presets, switching

    counts = {"custom_presets": 0, "switch_client_defaults": 0}
    if _want(categories, "presets") and "custom_presets" in data:
        with config.connect() as conn:
            presets._ensure(conn)
            conn.execute("DELETE FROM custom_presets")
        for item in data.get("custom_presets") or []:
            try:
                body = presets.PresetBody(name=item.get("name"), description=item.get("description") or "", values=item.get("values") or {})
                presets.save_preset(body)
                counts["custom_presets"] += 1
            except Exception:  # noqa: BLE001
                continue
    if _want(categories, "switching") and "switch_client_defaults" in data:
        with config.connect() as conn:
            switching.init_schema(conn)
            conn.execute("DELETE FROM switch_client_defaults")
        for item in data.get("switch_client_defaults") or []:
            try:
                switching.add_client_default(
                    str(item.get("match_type") or ""), str(item.get("pattern") or ""), str(item.get("model") or ""),
                    int(item.get("ctx_size") or 0), str(item.get("server_id") or ""),
                )
                counts["switch_client_defaults"] += 1
            except Exception:  # noqa: BLE001
                continue
    return counts


@router.post("/restore")
async def restore_endpoint(request: Request) -> dict:
    raw = await request.body()
    if len(raw) > MAX_BACKUP_BYTES:
        raise HTTPException(status_code=413, detail="Backup file is too large.")
    try:
        data = json.loads(raw.decode("utf-8") or "null")
    except (UnicodeDecodeError, ValueError):
        raise HTTPException(status_code=400, detail="Backup file is not valid JSON.") from None
    categories = None
    if isinstance(data, dict) and isinstance(data.get("backup"), dict):
        categories = data.get("restore_categories") or data.get("categories")
        data = data["backup"]
    elif isinstance(data, dict):
        categories = data.get("restore_categories")
    try:
        from backend.session_key import request_user

        if isinstance(data, dict):
            data = {**data, "_restore_user": request_user(request)}
        return restore_backup(data, categories=categories)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/snapshots")
def list_snapshots() -> dict:
    items = []
    for path in sorted(backups_dir().glob("llm_dash.db.*"), reverse=True)[:50]:
        try:
            stat = path.stat()
        except OSError:
            continue
        items.append({"name": path.name, "size": stat.st_size, "mtime": stat.st_mtime})
    return {"snapshots": items, "dir": str(backups_dir())}
