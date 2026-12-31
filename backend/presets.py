"""v1.5.3a: custom instance presets saved in SQLite (shown next to Coding / Creative / Low VRAM)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from backend import config

router = APIRouter(prefix="/api/presets", tags=["presets"])

MAX_PRESETS = 100
BUILTIN = ("coding", "creative", "low-vram")
# Keys mirror the instance drawer / ServerStartBody field names.
ALLOWED_KEYS = {
    "context": (int, 256, 1048576),
    "layers": (int, 0, 999),
    "threads": (int, 0, 256),
    "temperature": (float, 0.0, 5.0),
    "main_gpu": (int, -1, 63),
    "ubatch_size": (int, 0, 65536),
    "parallel": (int, 0, 64),
    "n_cpu_moe": (int, 0, 4096),
    "moe_cache_mib": (int, 0, 1_048_576),
    "yarn_orig_ctx": (int, 0, 1_048_576),
    "rope_scale": (float, 0.0, 64.0),
    "rope_freq_base": (float, 0.0, 1e10),
    "cache_reuse": (int, 0, 1_048_576),
    "spec_draft_n_max": (int, 0, 16),
    "spec_draft_gpu_layers": (int, 0, 999),
    "idle_minutes": (int, 0, 10080),
    "moe_cache_cpu_share": (float, -1.0, 1.0),
    # v1.8.0c: -1 unlimited, or a positive token budget. 0 is rejected below.
    "thinking_budget": (int, -1, 131072),
    "strata_vram_reserve_mib": (int, 0, 65536),
    "strata_vram_reserve_later_mib": (int, 0, 65536),
    "qengine_max_seqs": (int, 1, 64),
    "qengine_kv_bits": (int, 4, 8),
    "qengine_metrics_port": (int, 0, 65535),
    "second_slot_size": (int, 1024, 6144),
}
STR_KEYS = {
    "gpu_assignment": re.compile(r"^(auto|split|all|\d{1,2}(,\d{1,2}){0,15})$"),
    "tensor_split": re.compile(r"^\d{1,4}(\.\d{1,4})?(,\d{1,4}(\.\d{1,4})?){0,15}$"),
    "extra_flags": re.compile(r"^[A-Za-z0-9_./=:,+\- \"']{0,2000}$"),
    "model": re.compile(r"^[A-Za-z0-9_./:\\+\- ]{1,4096}$"),
    "model_name": re.compile(r"^[\w .+\-()]{1,200}$"),
    "mmproj": re.compile(r"^(auto|none|/[\w./+\- ]{1,4090})$"),
    "flash_attn": re.compile(r"^(auto|on|off)$"),
    "op_offload": re.compile(r"^(auto|on|off)$"),
    "spec_type": re.compile(r"^(none|draft-mtp|draft-simple|ngram-simple|ngram-map-k|ngram-map-k4|ngram-mod|ngram-cache)$"),
    "llama_device": re.compile(r"^(auto|cpu|gpu|cuda|vulkan|rocm|test-[A-Za-z0-9._-]{1,75})$"),
    "rope_scaling": re.compile(r"^(none|linear|yarn)$"),
    "chat_template": re.compile(r"^[\w.:/\-]{1,160}$"),
    "chat_template_thinking": re.compile(r"^(auto|on|off)$"),
    "engine": re.compile(r"^(llama\.cpp|basalt|strata|qengine)$"),
    "strata_vision": re.compile(r"^(off|cpu|gpu|no|yes)$"),
    "strata_kv": re.compile(r"^(fp16|int8|fp8|k8v4|q4_0)$"),
    "strata_layer_split": re.compile(r"^[0-9,.\- ]{0,64}$"),
    "strata_vram_reserve_by_gpu": re.compile(r"^$|^\{[0-9:, ]{0,400}\}$"),
    "strata_spec": re.compile(r"^(none|mtp|drafting|spec:[0-9]{1,2})$"),
    "strata_tp": re.compile(r"^(1|2|auto|off)$"),
    "qengine_small_vram": re.compile(r"^(auto|on|off)$"),
    "override_tensor": re.compile(r"^[^\s]{0,512}$"),
    "spec_draft_model": re.compile(r"^[A-Za-z0-9_./:\\+\- ]{0,4096}$"),
    "ngram_cache_dir": re.compile(r"^[A-Za-z0-9_./:\\+\- ]{0,4096}$"),
    "kind": re.compile(r"^(llama|diffusion)$"),
}
BOOL_KEYS = {
    "thinking", "lan_bind", "cpu_moe", "cache_type_k_q8", "cache_type_v_q8",
    "ngram_lookup", "follow_autotune", "rpc_auto_rejoin", "second_slot",
}


def _ensure(conn) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS custom_presets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            description TEXT NOT NULL DEFAULT '',
            values_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )"""
    )
    cols = {row[1] for row in conn.execute("PRAGMA table_info(custom_presets)")}
    if "position" not in cols:
        conn.execute("ALTER TABLE custom_presets ADD COLUMN position INTEGER NOT NULL DEFAULT 0")


def clean_values(values: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (values or {}).items():
        if value is None or value == "":
            continue
        if key in ALLOWED_KEYS:
            kind, low, high = ALLOWED_KEYS[key]
            try:
                number = kind(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a number.") from None
            if not low <= number <= high:
                raise ValueError(f"{key} must be between {low} and {high}.")
            if key == "thinking_budget" and int(number) == 0:
                raise ValueError("thinking_budget must be -1 (unlimited) or between 1 and 131072.")
            out[key] = int(number) if key == "thinking_budget" else number
        elif key in STR_KEYS:
            text = str(value).strip()
            if not STR_KEYS[key].match(text):
                raise ValueError(f"{key} has an unsupported value.")
            out[key] = text
        elif key in BOOL_KEYS:
            out[key] = bool(value)
        else:
            raise ValueError(f"Unknown preset field: {str(key)[:40]}")
    if not out:
        raise ValueError("A preset needs at least one setting.")
    return out


class PresetBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)
    description: str = Field(default="", max_length=200)
    values: dict[str, Any]

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        text = " ".join(value.split())
        if not re.fullmatch(r"[\w .+()\-]{1,40}", text):
            raise ValueError("Use letters, numbers, spaces and . + ( ) - only.")
        if text.lower().replace(" ", "-") in BUILTIN:
            raise ValueError("That name is used by a built-in preset.")
        return text


def _row(row) -> dict[str, Any]:
    position = row["position"] if "position" in row.keys() else 0
    return {"id": row["id"], "name": row["name"], "description": row["description"], "values": json.loads(row["values_json"]),
            "created_at": row["created_at"], "updated_at": row["updated_at"], "position": int(position or 0), "custom": True}


def list_presets() -> list[dict[str, Any]]:
    with config.connect() as conn:
        _ensure(conn)
        rows = conn.execute("SELECT * FROM custom_presets ORDER BY position, name COLLATE NOCASE").fetchall()
    return [_row(r) for r in rows]


def save_preset(body: PresetBody, preset_id: int | None = None) -> dict[str, Any]:
    values = clean_values(body.values)
    now = time.time()
    with config.connect() as conn:
        _ensure(conn)
        clash = conn.execute("SELECT id FROM custom_presets WHERE name = ? COLLATE NOCASE", (body.name,)).fetchone()
        if clash and clash["id"] != preset_id:
            raise HTTPException(status_code=409, detail="A preset with that name already exists.")
        if preset_id is None:
            count = conn.execute("SELECT COUNT(*) AS n FROM custom_presets").fetchone()["n"]
            if count >= MAX_PRESETS:
                raise HTTPException(status_code=400, detail=f"At most {MAX_PRESETS} custom presets.")
            cur = conn.execute(
                "INSERT INTO custom_presets (name, description, values_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (body.name, body.description.strip(), json.dumps(values), now, now),
            )
            preset_id = int(cur.lastrowid)
        else:
            cur = conn.execute(
                "UPDATE custom_presets SET name = ?, description = ?, values_json = ?, updated_at = ? WHERE id = ?",
                (body.name, body.description.strip(), json.dumps(values), now, preset_id),
            )
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="Preset not found.")
        row = conn.execute("SELECT * FROM custom_presets WHERE id = ?", (preset_id,)).fetchone()
    return _row(row)


@router.get("")
def get_presets() -> dict[str, Any]:
    return {"presets": list_presets(), "builtin": list(BUILTIN)}


def _guard(fn, *args):
    try:
        return fn(*args)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("")
def create_preset(body: PresetBody) -> dict[str, Any]:
    return _guard(save_preset, body)


@router.put("/{preset_id}")
def update_preset(preset_id: int, body: PresetBody) -> dict[str, Any]:
    return _guard(save_preset, body, preset_id)


class ReorderBody(BaseModel):
    ids: list[int] = Field(default_factory=list, max_length=MAX_PRESETS)


@router.post("/reorder")
def reorder_presets(body: ReorderBody) -> dict[str, Any]:
    with config.connect() as conn:
        _ensure(conn)
        for index, preset_id in enumerate(body.ids):
            conn.execute("UPDATE custom_presets SET position = ? WHERE id = ?", (index, int(preset_id)))
    return {"presets": list_presets()}


@router.delete("/{preset_id}")
def delete_preset(preset_id: int) -> dict[str, Any]:
    with config.connect() as conn:
        _ensure(conn)
        cur = conn.execute("DELETE FROM custom_presets WHERE id = ?", (preset_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Preset not found.")
    return {"ok": True, "deleted": preset_id}
