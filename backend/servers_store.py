"""SQLite persistence for configured server cards (cross-device sync + auto-restore)."""

from __future__ import annotations

import json
import time
from typing import Any

from backend.config import _as_bool, connect, get_setting, set_setting

SCHEMA = """
CREATE TABLE IF NOT EXISTS server_configs (
    id TEXT PRIMARY KEY,
    position INTEGER NOT NULL DEFAULT 0,
    name TEXT NOT NULL DEFAULT '',
    port INTEGER NOT NULL DEFAULT 1234,
    model TEXT NOT NULL DEFAULT '',
    standby_model TEXT NOT NULL DEFAULT '',
    ctx_size INTEGER NOT NULL DEFAULT 0,
    gpu_layers INTEGER NOT NULL DEFAULT 0,
    threads INTEGER NOT NULL DEFAULT 0,
    temp REAL NOT NULL DEFAULT 0.7,
    extra_flags TEXT NOT NULL DEFAULT '',
    lan_bind INTEGER NOT NULL DEFAULT 0,
    enabled_capabilities TEXT NOT NULL DEFAULT '{}',
    desired_running INTEGER NOT NULL DEFAULT 0,
    card TEXT NOT NULL DEFAULT '{}',
    start_payload TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL DEFAULT 0
);
"""

# v1.5.1 columns, added in place on existing databases.
_V151_COLUMNS = {
    "mmproj": "TEXT NOT NULL DEFAULT 'auto'",
    "thinking_enabled": "INTEGER NOT NULL DEFAULT 1",
    "preset": "TEXT NOT NULL DEFAULT ''",
}

MIGRATED_KEY = "servers_localstorage_migrated"
_CARD_LIMIT = 64 * 1024


def init_schema(conn) -> None:
    conn.executescript(SCHEMA)
    have = {row[1] for row in conn.execute("PRAGMA table_info(server_configs)").fetchall()}
    for name, decl in _V151_COLUMNS.items():
        if name not in have:
            conn.execute(f"ALTER TABLE server_configs ADD COLUMN {name} {decl}")


def normalize_mmproj(value: Any) -> str:
    """'auto' (default), 'none', or an absolute .gguf path."""
    text = str(value if value is not None else "auto").strip()
    lowered = text.lower()
    if lowered in {"", "auto"}:
        return "auto"
    if lowered in {"none", "off", "false", "0"}:
        return "none"
    if text.startswith("/") and lowered.endswith(".gguf") and "\x00" not in text:
        return text[:4096]
    return "auto"


def _num(value: Any, default: float, cast=int):
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def normalize_thinking_budget(value: Any) -> int:
    """-1 (unlimited) or a token budget from 1 to 131072. Anything else becomes -1."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return -1
    if isinstance(value, bool):
        return -1
    if number == -1 or 1 <= number <= 131072:
        return number
    return -1


def _columns_from_card(card: dict[str, Any]) -> dict[str, Any]:
    caps = card.get("enabledCapabilities", card.get("enabled_capabilities")) or {}
    if not isinstance(caps, dict):
        caps = {}
    return {
        "name": str(card.get("name") or "")[:80],
        "port": max(1, min(65535, _num(card.get("port"), 1234))),
        "model": str(card.get("model") or "")[:4096],
        "standby_model": str(card.get("standbyModel", card.get("standby_model")) or "")[:4096],
        "ctx_size": max(0, _num(card.get("context", card.get("ctx_size")), 0)),
        "gpu_layers": max(0, _num(card.get("layers", card.get("gpu_layers")), 0)),
        "threads": max(0, _num(card.get("threads"), 0)),
        "temp": float(_num(card.get("temperature", card.get("temp")), 0.7, float)),
        "extra_flags": str(card.get("extraFlags", card.get("extra_flags")) or "")[:2000],
        "lan_bind": 1 if _as_bool(card.get("lanBind", card.get("lan_bind")), False) else 0,
        "enabled_capabilities": json.dumps({str(k): bool(v) for k, v in caps.items()}),
        "mmproj": normalize_mmproj(card.get("mmproj")),
        "thinking_enabled": 0 if not _as_bool(card.get("thinking", card.get("thinking_enabled")), True) else 1,
        "preset": str(card.get("preset") or "")[:40],
    }


def _row_to_dict(row) -> dict[str, Any]:
    try:
        card = json.loads(row["card"] or "{}")
    except ValueError:
        card = {}
    try:
        caps = json.loads(row["enabled_capabilities"] or "{}")
    except ValueError:
        caps = {}
    try:
        payload = json.loads(row["start_payload"] or "{}")
    except ValueError:
        payload = {}
    card = card if isinstance(card, dict) else {}
    card.update({
        "id": row["id"],
        "name": row["name"] or card.get("name") or row["id"],
        "port": row["port"],
        "lanBind": bool(row["lan_bind"]),
        "mmproj": row["mmproj"],
        "thinking": bool(row["thinking_enabled"]),
        "preset": row["preset"],
    })
    return {
        "id": row["id"],
        "position": row["position"],
        "name": row["name"],
        "port": row["port"],
        "model": row["model"],
        "standby_model": row["standby_model"],
        "ctx_size": row["ctx_size"],
        "gpu_layers": row["gpu_layers"],
        "threads": row["threads"],
        "temp": row["temp"],
        "extra_flags": row["extra_flags"],
        "lan_bind": bool(row["lan_bind"]),
        "mmproj": row["mmproj"],
        "thinking": bool(row["thinking_enabled"]),
        "preset": row["preset"],
        "enabled_capabilities": caps if isinstance(caps, dict) else {},
        "desired_running": bool(row["desired_running"]),
        "updated_at": row["updated_at"],
        "card": card,
        "start_payload": payload if isinstance(payload, dict) else {},
    }


def list_configs() -> list[dict[str, Any]]:
    with connect() as conn:
        init_schema(conn)
        rows = conn.execute("SELECT * FROM server_configs ORDER BY position, updated_at").fetchall()
    return [_row_to_dict(row) for row in rows]


def get_config(server_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        init_schema(conn)
        row = conn.execute("SELECT * FROM server_configs WHERE id = ?", (server_id,)).fetchone()
    return _row_to_dict(row) if row else None


def count_configs() -> int:
    with connect() as conn:
        init_schema(conn)
        return int(conn.execute("SELECT COUNT(*) FROM server_configs").fetchone()[0])


def revision() -> float:
    with connect() as conn:
        init_schema(conn)
        row = conn.execute("SELECT MAX(updated_at), COUNT(*) FROM server_configs").fetchone()
    return float(row[0] or 0) + int(row[1] or 0) / 1000.0


def upsert_card(card: dict[str, Any], *, position: int | None = None) -> dict[str, Any]:
    server_id = str(card.get("id") or "").strip()[:80]
    if not server_id:
        raise ValueError("Server id is required.")
    clean = {k: v for k, v in card.items() if k not in {"status", "runtime"}}
    blob = json.dumps(clean)
    if len(blob) > _CARD_LIMIT:
        raise ValueError("Server card is too large.")
    cols = _columns_from_card(clean)
    now = time.time()
    with connect() as conn:
        init_schema(conn)
        existing = conn.execute("SELECT position FROM server_configs WHERE id = ?", (server_id,)).fetchone()
        if position is None:
            if existing is not None:
                position = int(existing["position"])
            else:
                row = conn.execute("SELECT COALESCE(MAX(position), -1) FROM server_configs").fetchone()
                position = int(row[0]) + 1
        conn.execute(
            """
            INSERT INTO server_configs (id, position, name, port, model, standby_model, ctx_size, gpu_layers, threads, temp,
                extra_flags, lan_bind, enabled_capabilities, mmproj, thinking_enabled, preset, card, updated_at)
            VALUES (:id, :position, :name, :port, :model, :standby_model, :ctx_size, :gpu_layers, :threads, :temp,
                :extra_flags, :lan_bind, :enabled_capabilities, :mmproj, :thinking_enabled, :preset, :card, :updated_at)
            ON CONFLICT(id) DO UPDATE SET position = excluded.position, name = excluded.name, port = excluded.port,
                model = excluded.model, standby_model = excluded.standby_model, ctx_size = excluded.ctx_size,
                gpu_layers = excluded.gpu_layers, threads = excluded.threads, temp = excluded.temp,
                extra_flags = excluded.extra_flags, lan_bind = excluded.lan_bind,
                enabled_capabilities = excluded.enabled_capabilities, mmproj = excluded.mmproj,
                thinking_enabled = excluded.thinking_enabled, preset = excluded.preset,
                card = excluded.card, updated_at = excluded.updated_at
            """,
            {"id": server_id, "position": position, **cols, "card": blob, "updated_at": now},
        )
    return get_config(server_id) or {}


def set_order(ids: list[str]) -> None:
    with connect() as conn:
        init_schema(conn)
        for index, server_id in enumerate(ids):
            conn.execute("UPDATE server_configs SET position = ? WHERE id = ?", (index, str(server_id)))


def delete_config(server_id: str) -> bool:
    with connect() as conn:
        init_schema(conn)
        cur = conn.execute("DELETE FROM server_configs WHERE id = ?", (server_id,))
        return cur.rowcount > 0


def record_start(server_id: str, payload: dict[str, Any]) -> None:
    """Remember the exact start payload and mark the server as desired-running."""
    budget = normalize_thinking_budget(payload.get("thinking_budget", payload.get("thinkingBudget", -1)))
    existing = get_config(server_id)
    if existing is None:
        card = {
            "id": server_id,
            "name": payload.get("name") or server_id,
            "port": payload.get("port") or 1234,
            "model": payload.get("model") or "",
            "context": payload.get("context") or 0,
            "layers": payload.get("layers") or 0,
            "threads": payload.get("threads") or 0,
            "temperature": payload.get("temperature") or 0.7,
            "extraFlags": payload.get("extra_flags") or "",
            "lanBind": bool(payload.get("lan_bind")),
            "standbyModel": payload.get("standby_model") or "",
            "enabledCapabilities": payload.get("enabled_capabilities") or {},
            "mmproj": payload.get("mmproj") or "auto",
            "thinking": payload.get("thinking", True) is not False,
            "thinkingBudget": normalize_thinking_budget(payload.get("thinking_budget", payload.get("thinkingBudget", -1))),
            "kind": payload.get("kind") or "llama",
            "chatTemplate": payload.get("chat_template") or "builtin",
            "chatTemplateThinking": payload.get("chat_template_thinking") or "auto",
            # A browser's richer card replaces this stub during the one-time migration.
            "autoCreated": True,
        }
        upsert_card(card)
    with connect() as conn:
        init_schema(conn)
        row = conn.execute("SELECT card FROM server_configs WHERE id = ?", (server_id,)).fetchone()
        card_json = None
        if row is not None:
            try:
                parsed = json.loads(row["card"] or "{}")
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and parsed.get("thinkingBudget") != budget:
                parsed["thinkingBudget"] = budget
                card_json = json.dumps(parsed)
        conn.execute(
            "UPDATE server_configs SET desired_running = 1, start_payload = ?, lan_bind = ?, mmproj = ?, thinking_enabled = ? WHERE id = ?",
            (
                json.dumps(payload),
                1 if payload.get("lan_bind") else 0,
                normalize_mmproj(payload.get("mmproj")),
                0 if payload.get("thinking") is False else 1,
                server_id,
            ),
        )
        if card_json is not None:
            conn.execute("UPDATE server_configs SET card = ? WHERE id = ?", (card_json, server_id))


def set_desired_running(server_id: str, running: bool) -> None:
    with connect() as conn:
        init_schema(conn)
        conn.execute("UPDATE server_configs SET desired_running = ? WHERE id = ?", (1 if running else 0, server_id))


def desired_running() -> list[dict[str, Any]]:
    # Keep servers whose start_payload is missing/empty so boot restore can rebuild
    # settings from the saved card instead of silently skipping them.
    return [item for item in list_configs() if item["desired_running"]]


def migrated() -> bool:
    return _as_bool(get_setting(MIGRATED_KEY, "false"), False)


def mark_migrated() -> None:
    set_setting(MIGRATED_KEY, "true")


_PATH_CARD_KEYS = ("model", "standbyModel", "standby_model", "sdVae", "sdClipL", "sdClipG", "sdT5xxl", "sdLlm")
_PATH_PAYLOAD_KEYS = ("model", "standby_model", "sd_vae", "sd_clip_l", "sd_clip_g", "sd_t5xxl", "sd_llm")


def rewrite_model_paths(mapping: dict[str, str]) -> int:
    """v1.5.5: after a user-triggered model move, point saved cards and start payloads at the new paths."""
    if not mapping:
        return 0
    changed = 0
    for item in list_configs():
        card = dict(item["card"] or {})
        payload = dict(item["start_payload"] or {})
        touched = False
        for key in _PATH_CARD_KEYS:
            if isinstance(card.get(key), str) and card[key] in mapping:
                card[key] = mapping[card[key]]
                touched = True
        for key in _PATH_PAYLOAD_KEYS:
            if isinstance(payload.get(key), str) and payload[key] in mapping:
                payload[key] = mapping[payload[key]]
                touched = True
        model = mapping.get(item["model"], item["model"])
        standby = mapping.get(item["standby_model"], item["standby_model"])
        if not touched and model == item["model"] and standby == item["standby_model"]:
            continue
        with connect() as conn:
            init_schema(conn)
            conn.execute(
                "UPDATE server_configs SET model = ?, standby_model = ?, card = ?, start_payload = ?, updated_at = ? WHERE id = ?",
                (model, standby, json.dumps(card), json.dumps(payload), time.time(), item["id"]),
            )
        changed += 1
    return changed
