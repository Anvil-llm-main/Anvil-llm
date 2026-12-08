"""v1.5.10i: per-server chat template choice for llama-server instances.

* ``chat_template``: ``"builtin"`` (default, no flag: llama-server uses the template embedded in
  the GGUF), a llama.cpp built-in template name (``--chat-template NAME``) or
  ``"file:<name>"`` for an uploaded template (``--chat-template-file PATH``).
* ``chat_template_thinking``: ``"auto"`` (no flag), ``"on"`` or ``"off"``. On/Off pass
  ``--chat-template-kwargs '{"enable_thinking":true|false}'``.

Uploaded templates live in ``<data dir>/chat-templates``. If the server's Extra flags already
contain ``--chat-template`` / ``--chat-template-file`` (or ``--chat-template-kwargs``), the
Extra flags win and Anvil does not add its own.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api/chat-templates", tags=["chat-templates"])

BUILTIN = "builtin"
FILE_PREFIX = "file:"
ALLOWED_EXTENSIONS = (".jinja", ".jinja2", ".txt")
MAX_TEMPLATE_BYTES = 1024 * 1024
# llama.cpp built-in template names (src/llama-chat.cpp, current master, Dec 2026).
NAMED_TEMPLATES: tuple[str, ...] = (
    "chatml", "llama2", "llama2-sys", "llama2-sys-bos", "llama2-sys-strip",
    "llama3", "llama4", "mistral-v1", "mistral-v3", "mistral-v3-tekken", "mistral-v7",
    "mistral-v7-tekken", "gemma", "phi3", "phi4", "deepseek", "deepseek2", "deepseek3",
    "deepseek-ocr", "command-r", "granite", "granite-4.0", "granite-4.1", "falcon3", "zephyr",
    "monarch", "orion", "openchat", "vicuna", "vicuna-orca", "chatglm3", "chatglm4", "glmedge",
    "minicpm", "exaone3", "exaone4", "exaone-moe", "rwkv-world", "gigachat", "megrez", "yandex",
    "bailing", "bailing-think", "bailing2", "smolvlm", "hunyuan-moe", "hunyuan-dense",
    "hunyuan-vl", "gpt-oss", "kimi-k2", "seed_oss", "grok-2", "pangu-embedded", "solar-open",
)
THINKING_MODES = ("auto", "on", "off")

TEMPLATE_FLAGS = {"--chat-template", "--chat-template-file"}
KWARGS_FLAGS = {"--chat-template-kwargs"}
# llama.cpp's newer --reasoning on|off also sets the template's enable_thinking.
REASONING_FLAGS = {"-rea", "--reasoning"}

_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")


def templates_dir() -> Path:
    from backend.config import DATA_DIR

    return Path(DATA_DIR) / "chat-templates"


def sanitize_filename(name: str) -> str:
    """Turn an uploaded file name into a safe flat name ending in .jinja / .jinja2 / .txt."""
    base = str(name or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    base = re.sub(r"\s+", "_", base)
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    base = base.lstrip("._-")
    base = re.sub(r"\.{2,}", ".", base)
    if not base:
        raise HTTPException(status_code=400, detail="The template needs a file name.")
    lowered = base.lower()
    if not lowered.endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(status_code=400, detail="Chat templates must be a .jinja, .jinja2 or .txt file.")
    if not _FILE_NAME_RE.match(base):
        raise HTTPException(status_code=400, detail="Use a simple file name: letters, numbers, _ - . only.")
    return base


def template_path(name: str) -> Path:
    """Absolute path of an uploaded template; refuses anything outside the templates folder."""
    safe = sanitize_filename(name)
    root = templates_dir()
    path = root / safe
    try:
        if path.resolve().parent != root.resolve():
            raise HTTPException(status_code=400, detail="Invalid template file name.")
    except OSError:
        raise HTTPException(status_code=400, detail="Invalid template file name.") from None
    if path.is_symlink():
        raise HTTPException(status_code=400, detail="Invalid template file name.")
    return path


def list_uploaded() -> list[dict[str, Any]]:
    root = templates_dir()
    out: list[dict[str, Any]] = []
    if not root.is_dir():
        return out
    for path in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.is_symlink() or path.name.startswith("."):
            continue
        if not path.name.lower().endswith(ALLOWED_EXTENSIONS):
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        out.append({"name": path.name, "size": int(stat.st_size), "modified": float(stat.st_mtime)})
    return out


def normalize_chat_template(value: Any) -> str:
    """``builtin``, a known built-in name, or ``file:<safe name>`` (unknown values -> builtin)."""
    text = str(value if value is not None else "").strip()
    lowered = text.lower()
    if lowered in {"", BUILTIN, "default", "model", "auto", "built-in"}:
        return BUILTIN
    if lowered.startswith(FILE_PREFIX):
        try:
            return FILE_PREFIX + sanitize_filename(text[len(FILE_PREFIX):])
        except HTTPException:
            return BUILTIN
    if lowered in NAMED_TEMPLATES:
        return lowered
    return BUILTIN


def normalize_thinking(value: Any) -> str:
    text = str(value if value is not None else "auto").strip().lower()
    if text in {"on", "1", "true", "yes", "enabled"}:
        return "on"
    if text in {"off", "0", "false", "no", "disabled"}:
        return "off"
    return "auto"


def user_flags(extra: str) -> set[str]:
    try:
        return {part.split("=", 1)[0] for part in shlex.split(extra or "")}
    except ValueError:
        return set()


def extra_flags_override(extra: str) -> dict[str, bool]:
    flags = user_flags(extra)
    return {
        "template": bool(flags & TEMPLATE_FLAGS),
        "thinking": bool(flags & (KWARGS_FLAGS | REASONING_FLAGS)),
    }


def servers_using(name: str) -> list[str]:
    """Names of saved servers whose chat template points at this uploaded file."""
    from backend import servers_store

    wanted = FILE_PREFIX + name
    found: list[str] = []
    for item in servers_store.list_configs():
        card = item.get("card") or {}
        payload = item.get("start_payload") or {}
        values = {
            normalize_chat_template(card.get("chatTemplate", card.get("chat_template"))),
            normalize_chat_template(payload.get("chat_template", payload.get("chatTemplate"))),
        }
        if wanted in values:
            found.append(str(item.get("name") or item.get("id")))
    return found


def validate_content(data: bytes) -> str:
    if not data or not data.strip():
        raise HTTPException(status_code=400, detail="The template file is empty.")
    if len(data) > MAX_TEMPLATE_BYTES:
        raise HTTPException(status_code=400, detail="The template file is too large (1 MB max).")
    if b"\x00" in data:
        raise HTTPException(status_code=400, detail="The template file is not a text file.")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="The template file must be UTF-8 text.") from None


def _info(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"name": path.name, "size": int(stat.st_size), "modified": float(stat.st_mtime)}


@router.get("")
def list_chat_templates() -> dict:
    return {
        "builtin": [{"name": BUILTIN, "label": "Built-in (from model)"}],
        "named": list(NAMED_TEMPLATES),
        "files": list_uploaded(),
        "folder": str(templates_dir()),
        "extensions": list(ALLOWED_EXTENSIONS),
        "max_bytes": MAX_TEMPLATE_BYTES,
    }


@router.post("/upload")
async def upload_chat_template(request: Request, filename: str = "", overwrite: bool = False) -> dict:
    """Upload a template as the raw request body (no multipart needed)."""
    safe = sanitize_filename(filename)
    chunks: list[bytes] = []
    size = 0
    async for piece in request.stream():
        size += len(piece)
        if size > MAX_TEMPLATE_BYTES:
            raise HTTPException(status_code=413, detail="The template file is too large (1 MB max).")
        chunks.append(piece)
    data = b"".join(chunks)
    validate_content(data)
    root = templates_dir()
    root.mkdir(parents=True, exist_ok=True)
    path = template_path(safe)
    if path.exists() and not overwrite:
        raise HTTPException(status_code=409, detail=f"{safe} already exists. Choose Replace to overwrite it.")
    tmp = root / f".{safe}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return {"ok": True, "file": _info(path), "value": FILE_PREFIX + safe}


@router.delete("/{name}")
def delete_chat_template(name: str, force: bool = False) -> dict:
    path = template_path(name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Template file not found.")
    used = servers_using(path.name)
    if used and not force:
        raise HTTPException(
            status_code=409,
            detail=f"{path.name} is used by: {', '.join(used)}. Change those servers first, or delete anyway.",
        )
    path.unlink()
    return {"ok": True, "deleted": path.name, "used_by": used}


def chat_template_args(runtime: Any) -> list[str]:
    """llama-server arguments for this server's chat template + template thinking."""
    config = getattr(runtime, "config", None) or {}
    choice = normalize_chat_template(config.get("chat_template"))
    thinking = normalize_thinking(config.get("chat_template_thinking"))
    override = extra_flags_override(getattr(runtime, "extra_flags", "") or "")
    args: list[str] = []
    if choice != BUILTIN and not override["template"]:
        if choice.startswith(FILE_PREFIX):
            path = template_path(choice[len(FILE_PREFIX):])
            if not path.is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"Chat template file {path.name} was not found. Upload it again or pick Built-in (from model).",
                )
            args.extend(["--chat-template-file", str(path)])
        else:
            args.extend(["--chat-template", choice])
    if thinking in {"on", "off"} and not override["thinking"]:
        kwargs = json.dumps({"enable_thinking": thinking == "on"}, separators=(",", ":"))
        args.extend(["--chat-template-kwargs", kwargs])
    return args
