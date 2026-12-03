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
}
STR_KEYS = {
    "gpu_assignment": re.compile(r"^(auto|split|all|\d{1,2}(,\d{1,2}){0,15})$"),
    "tensor_split": re.compile(r"^\d{1,4}(\.\d{1,4})?(,\d{1,4}(\.\d{1,4})?){0,15}$"),
    "extra_flags": re.compile(r"^[A-Za-z0-9_./=:,+\- ]{0,400}$"),
}
BOOL_KEYS = {"thinking", "lan_bind"}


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
            out[key] = number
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
    return {"id": row["id"], "name": row["name"], "description": row["description"], "values": json.loads(row["values_json"]),
            "created_at": row["created_at"], "updated_at": row["updated_at"], "custom": True}


def list_presets() -> list[dict[str, Any]]:
    with config.connect() as conn:
        _ensure(conn)
        rows = conn.execute("SELECT * FROM custom_presets ORDER BY name COLLATE NOCASE").fetchall()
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


@router.delete("/{preset_id}")
def delete_preset(preset_id: int) -> dict[str, Any]:
    with config.connect() as conn:
        _ensure(conn)
        cur = conn.execute("DELETE FROM custom_presets WHERE id = ?", (preset_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Preset not found.")
    return {"ok": True, "deleted": preset_id}
