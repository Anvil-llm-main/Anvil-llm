"""Reserved second slot for plugin quick replies. llama.cpp chat servers only.

When enabled, llama-server gets one extra slot on top of Parallel Slots. Unified KV
plus a per-slot cap keeps chats from using the reserved share. Only
``ctx.chat(..., second_slot=True)`` is pinned to that slot.
"""

from __future__ import annotations

import asyncio
import contextvars
import shlex
from pathlib import Path
from typing import Any

from fastapi import HTTPException

SIZE_MIN = 1024
SIZE_MAX = 6144
SIZE_DEFAULT = 2048
SIZE_STEP = 256
ERROR_TYPE = "second_slot_prompt_too_large"
INTERNAL_KEY = "_anvil_second_slot"

_VALUE_FLAGS = {"--parallel", "-np", "--kv-unified-per-slot"}
_BOOL_FLAGS = {
    "--kv-unified", "-kvu", "--no-kv-unified", "-no-kvu",
    "--cache-idle-slots", "--no-cache-idle-slots",
}
_UNIFIED = {"--kv-unified", "-kvu"}
_PER_SLOT = {"--kv-unified-per-slot"}

_request: contextvars.ContextVar[bool] = contextvars.ContextVar("anvil_second_slot_request", default=False)
_held: contextvars.ContextVar[str] = contextvars.ContextVar("anvil_second_slot_held", default="")
_LOCKS: dict[str, asyncio.Lock] = {}
_HOLDERS: dict[str, Any] = {}
# (server id, slot) -> time.monotonic() when Anvil last sent a main request there.
_RECENT_MAIN: dict[tuple[str, int], float] = {}
RECENT_MAIN_SECONDS = 2.0


def clamp_size(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = SIZE_DEFAULT
    number = max(SIZE_MIN, min(SIZE_MAX, number))
    stepped = SIZE_MIN + round((number - SIZE_MIN) / SIZE_STEP) * SIZE_STEP
    return max(SIZE_MIN, min(SIZE_MAX, int(stepped)))


def _cfg(runtime: Any) -> dict[str, Any]:
    cfg = getattr(runtime, "config", None)
    return cfg if isinstance(cfg, dict) else {}


def _engine(runtime: Any) -> str:
    return str(_cfg(runtime).get("engine") or "llama.cpp").strip().lower() or "llama.cpp"


def _embedding(runtime: Any) -> bool:
    try:
        from backend.runner.llama import embedding_mode

        return bool(embedding_mode(runtime))
    except Exception:  # noqa: BLE001
        caps = {str(item) for item in (getattr(runtime, "detected_capabilities", None) or [])}
        return "Embedding" in caps and "Chat" not in caps


def wanted(runtime: Any) -> bool:
    if str(getattr(runtime, "kind", "") or _cfg(runtime).get("kind") or "llama") == "diffusion":
        return False
    if _engine(runtime) != "llama.cpp":
        return False
    if _embedding(runtime):
        return False
    raw = _cfg(runtime).get("second_slot", getattr(runtime, "second_slot", False))
    return bool(raw)


def size_of(runtime: Any) -> int:
    raw = _cfg(runtime).get("second_slot_size", getattr(runtime, "second_slot_size", SIZE_DEFAULT))
    return clamp_size(raw if raw not in (None, "") else SIZE_DEFAULT)


def main_slots_of(runtime: Any) -> int:
    raw = _cfg(runtime).get("parallel", getattr(runtime, "parallel", 0))
    try:
        slots = int(raw or 0)
    except (TypeError, ValueError):
        slots = 0
    return slots if slots > 0 else 1


def plan(runtime: Any) -> dict[str, Any]:
    context = int(getattr(runtime, "context", 0) or _cfg(runtime).get("context") or 0)
    size = size_of(runtime)
    main = main_slots_of(runtime)
    chat_budget = context - size
    per_slot = chat_budget // main if main else 0
    ok = context > size and chat_budget >= main and per_slot >= 1
    reason = ""
    if not ok:
        reason = (
            f"The context ({context} tokens) is too small for a {size}-token second slot"
            + (f" with {main} chat slots" if main > 1 else "")
            + ". Raise Context Size or lower the second slot size."
        )
    return {
        "ok": ok,
        "reason": reason,
        "context": context,
        "size": size,
        "main_slots": main,
        "total_slots": main + 1,
        "chat_budget": max(0, chat_budget),
        "per_slot": max(0, per_slot),
        "slot_id": main,
    }


def flags_supported(binary: Path | None) -> bool:
    try:
        from backend.runner.moe import help_flags

        flags = help_flags(binary) or set()
    except Exception:  # noqa: BLE001
        flags = set()
    return bool(flags & _UNIFIED) and bool(flags & _PER_SLOT)


def strip_extra(extra: str) -> str:
    if not extra or not extra.strip():
        return extra or ""
    try:
        parts = shlex.split(extra)
    except ValueError:
        return extra
    kept: list[str] = []
    skip_value = False
    for part in parts:
        if skip_value:
            skip_value = False
            continue
        flag = part.split("=", 1)[0]
        if flag in _VALUE_FLAGS:
            if "=" not in part:
                skip_value = True
            continue
        if flag in _BOOL_FLAGS:
            continue
        kept.append(part)
    return " ".join(shlex.quote(item) for item in kept)


def _clear_runtime(runtime: Any) -> None:
    runtime.second_slot_active = False
    runtime.second_slot_id = -1
    runtime.second_slot_tokens = 0
    runtime.second_slot_main = 1
    runtime.second_slot_note = ""


def launch_args(runtime: Any, binary: Path | None) -> list[str]:
    """Flags for a wanted second slot, or [] when the feature stays off."""
    _clear_runtime(runtime)
    if not wanted(runtime):
        return []
    info = plan(runtime)
    if not info["ok"]:
        raise HTTPException(status_code=400, detail=info["reason"])
    if not flags_supported(binary):
        note = (
            "This llama.cpp build cannot reserve a second slot "
            "(needs --kv-unified and --kv-unified-per-slot). "
            "The server started without a second slot."
        )
        runtime.second_slot_note = note
        try:
            from backend.runner.manager import append_log

            append_log("WARN", "llama-server", getattr(runtime, "name", None) or getattr(runtime, "id", "server"), note)
        except Exception:  # noqa: BLE001
            pass
        return []
    runtime.second_slot_active = True
    runtime.second_slot_id = int(info["slot_id"])
    runtime.second_slot_tokens = int(info["size"])
    runtime.second_slot_main = int(info["main_slots"])
    return [
        "--parallel", str(info["total_slots"]),
        "--kv-unified",
        "--kv-unified-per-slot", str(info["per_slot"]),
        "--no-cache-idle-slots",
    ]


def active(runtime: Any) -> bool:
    return bool(getattr(runtime, "second_slot_active", False)) and int(getattr(runtime, "second_slot_id", -1)) >= 0


def slot_id(runtime: Any) -> int | None:
    if not active(runtime):
        return None
    return int(runtime.second_slot_id)


def bind_request(enabled: bool):
    return _request.set(bool(enabled))


def reset_request(token) -> None:
    _request.reset(token)


def is_second_request() -> bool:
    return bool(_request.get())


def public_status(runtime: Any | None) -> dict[str, Any]:
    server_id = str(getattr(runtime, "id", "") or "") if runtime is not None else ""
    if runtime is None or not active(runtime) or str(getattr(runtime, "status", "") or "") != "running":
        return {"available": False, "size": 0, "server_id": server_id, "reason": "no second slot"}
    return {
        "available": True,
        "size": int(getattr(runtime, "second_slot_tokens", 0) or size_of(runtime)),
        "server_id": server_id,
        "reason": "",
    }


def _lock_for(server_id: str) -> asyncio.Lock:
    lock = _LOCKS.get(server_id)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[server_id] = lock
    return lock


async def acquire(runtime: Any) -> None:
    server_id = str(getattr(runtime, "id", "") or "")
    if not server_id:
        return
    lock = _lock_for(server_id)
    holder = _HOLDERS.get(server_id)
    if lock.locked() and holder is not None and holder.done():
        # The task that held it ended without releasing (should not happen): free it.
        _HOLDERS.pop(server_id, None)
        lock.release()
    await lock.acquire()
    _HOLDERS[server_id] = asyncio.current_task()
    _held.set(server_id)


def release(runtime: Any = None) -> None:
    held = _held.get()
    if not held:
        return
    if runtime is not None and str(getattr(runtime, "id", "") or "") not in {"", held}:
        return
    lock = _LOCKS.get(held)
    _held.set("")
    _HOLDERS.pop(held, None)
    if lock is not None and lock.locked():
        lock.release()


def _root(runtime: Any) -> str:
    endpoint = str(getattr(runtime, "endpoint", "") or "").rstrip("/")
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    if endpoint:
        return endpoint
    return f"http://127.0.0.1:{int(getattr(runtime, 'port', 0) or 0)}"


def _headers(runtime: Any) -> dict[str, str]:
    try:
        from backend.runner.router import _headers_for

        return _headers_for(runtime)
    except Exception:  # noqa: BLE001
        return {}


def too_large(prompt_tokens: int, size: int) -> HTTPException:
    message = (
        f"This second slot request needs {prompt_tokens} tokens for the prompt, "
        f"but the second slot is {size} tokens. Shorten the prompt."
    )
    return HTTPException(
        status_code=400,
        detail={
            "error": {
                "message": message,
                "type": ERROR_TYPE,
                "code": ERROR_TYPE,
                "n_prompt_tokens": int(prompt_tokens),
                "n_second_slot": int(size),
            }
        },
    )


async def count_prompt_tokens(runtime: Any, body: dict[str, Any], path: str) -> int:
    import httpx

    root = _root(runtime)
    headers = {"Content-Type": "application/json", **_headers(runtime)}
    async with httpx.AsyncClient(timeout=15) as client:
        if path == "/completions":
            prompt = body.get("prompt") or ""
            if isinstance(prompt, list):
                prompt = " ".join(str(item) for item in prompt)
            tok = await client.post(
                f"{root}/tokenize",
                json={"content": str(prompt), "add_special": True, "parse_special": True},
                headers=headers,
            )
        else:
            payload: dict[str, Any] = {"messages": list(body.get("messages") or [])}
            if body.get("tools"):
                payload["tools"] = body.get("tools")
            if body.get("chat_template_kwargs"):
                payload["chat_template_kwargs"] = body.get("chat_template_kwargs")
            applied = await client.post(f"{root}/apply-template", json=payload, headers=headers)
            if applied.status_code >= 400:
                raise HTTPException(status_code=502, detail="Could not count tokens for the second slot.")
            prompt = str((applied.json() or {}).get("prompt") or "")
            tok = await client.post(
                f"{root}/tokenize",
                json={"content": prompt, "add_special": True, "parse_special": True},
                headers=headers,
            )
        if tok.status_code >= 400:
            raise HTTPException(status_code=502, detail="Could not count tokens for the second slot.")
        tokens = (tok.json() or {}).get("tokens") or []
        return len(tokens) if isinstance(tokens, list) else 0


def fit_body(body: dict[str, Any], prompt_tokens: int, size: int) -> dict[str, Any]:
    remain = int(size) - int(prompt_tokens)
    if remain < 1:
        raise too_large(prompt_tokens, size)
    out = dict(body)
    current = out.get("max_tokens", out.get("n_predict"))
    try:
        asked = int(current) if current is not None else remain
    except (TypeError, ValueError):
        asked = remain
    out["max_tokens"] = max(1, min(asked, remain))
    out.pop("n_predict", None)
    return out


async def _slots(runtime: Any) -> list[dict[str, Any]]:
    import httpx

    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{_root(runtime)}/slots", headers=_headers(runtime))
        data = resp.json()
        return data if isinstance(data, list) else []
    except Exception:  # noqa: BLE001
        return []


def note_main_slot(runtime: Any, slot: int) -> None:
    import time

    server_id = str(getattr(runtime, "id", "") or "")
    now = time.monotonic()
    for key in [key for key, stamp in _RECENT_MAIN.items() if now - stamp > RECENT_MAIN_SECONDS]:
        _RECENT_MAIN.pop(key, None)
    _RECENT_MAIN[(server_id, int(slot))] = now


def _recent_main(runtime: Any, slot: int) -> bool:
    import time

    stamp = _RECENT_MAIN.get((str(getattr(runtime, "id", "") or ""), int(slot)))
    return stamp is not None and time.monotonic() - stamp <= RECENT_MAIN_SECONDS


def _pick_main(runtime: Any, slots: list[dict[str, Any]]) -> int:
    reserved = slot_id(runtime)
    main = int(getattr(runtime, "second_slot_main", 1) or 1)
    allowed = [item for item in slots if isinstance(item, dict) and int(item.get("id") or 0) != reserved]
    allowed = [item for item in allowed if 0 <= int(item.get("id") or 0) < main] or allowed
    if not allowed:
        return 0
    free = [int(item.get("id") or 0) for item in allowed if not item.get("is_processing")]
    chosen = None
    for slot in free:
        if not _recent_main(runtime, slot):
            chosen = slot
            break
    if chosen is None:
        if free:
            # Every free slot was just given a request: use the one picked longest ago.
            chosen = min(free, key=lambda slot: _RECENT_MAIN.get((str(getattr(runtime, "id", "") or ""), slot), 0.0))
        else:
            chosen = int(allowed[0].get("id") or 0)
    if reserved is not None and chosen == reserved:
        chosen = 0
    note_main_slot(runtime, chosen)
    return chosen


def pin_main_sync(runtime: Any, body: dict[str, Any]) -> dict[str, Any]:
    out = dict(body or {})
    out.pop(INTERNAL_KEY, None)
    out.pop("second_slot", None)
    if not active(runtime):
        return out
    import httpx

    slots: list[dict[str, Any]] = []
    try:
        resp = httpx.get(f"{_root(runtime)}/slots", headers=_headers(runtime), timeout=5)
        data = resp.json()
        if isinstance(data, list):
            slots = data
    except Exception:  # noqa: BLE001
        slots = []
    chosen = _pick_main(runtime, slots)
    reserved = slot_id(runtime)
    if reserved is not None and chosen == reserved:
        chosen = 0
    out["id_slot"] = chosen
    return out


async def pin_main(runtime: Any, body: dict[str, Any]) -> dict[str, Any]:
    out = dict(body or {})
    out.pop(INTERNAL_KEY, None)
    out.pop("second_slot", None)
    if not active(runtime):
        return out
    reserved = slot_id(runtime)
    current = out.get("id_slot")
    try:
        current_id = int(current) if current is not None else None
    except (TypeError, ValueError):
        current_id = None
    if current_id is not None and reserved is not None and current_id != reserved:
        main = int(getattr(runtime, "second_slot_main", 1) or 1)
        if 0 <= current_id < main:
            note_main_slot(runtime, current_id)
            return out
    slots = await _slots(runtime)
    out["id_slot"] = _pick_main(runtime, slots)
    return out


async def prepare_request(runtime: Any, body: dict[str, Any], path: str) -> dict[str, Any]:
    """Pin a request to the second slot or to a main slot. Never spill."""
    out = dict(body or {})
    # Only ctx.chat(..., second_slot=True) sets the context flag. A key in the body
    # came from a client and never grants the second slot.
    want = is_second_request()
    out.pop(INTERNAL_KEY, None)
    out.pop("second_slot", None)
    if not active(runtime):
        # Feature off, other engine, or older build: same routing as before.
        return out
    if want and path in {"/chat/completions", "/completions"}:
        await acquire(runtime)
        try:
            size = int(getattr(runtime, "second_slot_tokens", 0) or size_of(runtime))
            prompt_tokens = await count_prompt_tokens(runtime, out, path)
            out = fit_body(out, prompt_tokens, size)
            reserved = slot_id(runtime)
            if reserved is None:
                release(runtime)
                return out
            out["id_slot"] = reserved
            return out
        except BaseException:  # errors, timeouts and client cancels all free the slot
            release(runtime)
            raise
    return await pin_main(runtime, out)


def keep_main_slot(runtime: Any, slot: int | None) -> bool:
    reserved = slot_id(runtime)
    if reserved is None or slot is None:
        return True
    return int(slot) != int(reserved)
