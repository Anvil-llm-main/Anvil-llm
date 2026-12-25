"""Reserved llama.cpp slot for a voice plugin.

Off by default. When on, llama-server gets one extra slot, unified KV, and a
per-slot cap so chats cannot take the voice share. Voice requests pin to the
last slot; every other request stays on the main slots.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import shlex
import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException

log = logging.getLogger("anvil.voice")

VOICE_MIN = 1024
VOICE_MAX = 6144
VOICE_DEFAULT = 2048
VOICE_STEP = 256
MIN_CHAT_TOKENS = 256
MIN_ANSWER_TOKENS = 8
ERROR_TYPE = "voice_slot_prompt_too_long"
UNSUPPORTED_NOTE = (
    "This llama.cpp build cannot reserve a voice slot. The server started without one."
)

_PARALLEL_FLAGS = {"--parallel", "-np"}
_UNIFIED_ON = {"--kv-unified", "-kvu"}
_UNIFIED_OFF = {"--no-kv-unified", "-no-kvu"}
_PER_SLOT_FLAGS = {"--kv-unified-per-slot"}
_IDLE_FLAGS = {"--cache-idle-slots", "--no-cache-idle-slots"}

_voice_request: contextvars.ContextVar[bool] = contextvars.ContextVar("anvil_voice_request", default=False)
_voice_locks: dict[str, asyncio.Lock] = {}
_VOICE_BUSY: set[str] = set()


def bind_voice(enabled: bool):
    return _voice_request.set(bool(enabled))


def reset_voice(token) -> None:
    _voice_request.reset(token)


def voice_requested(body: dict[str, Any] | None = None) -> bool:
    return bool(_voice_request.get())


def _cfg(runtime: Any) -> dict[str, Any]:
    cfg = getattr(runtime, "config", None)
    return cfg if isinstance(cfg, dict) else {}


def _engine(runtime: Any) -> str:
    return str(_cfg(runtime).get("engine") or "llama.cpp").strip().lower()


def _kind(runtime: Any) -> str:
    return str(getattr(runtime, "kind", None) or _cfg(runtime).get("kind") or "llama").strip().lower()


def clamp_tokens(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = VOICE_DEFAULT
    number = max(VOICE_MIN, min(VOICE_MAX, number))
    stepped = VOICE_MIN + round((number - VOICE_MIN) / VOICE_STEP) * VOICE_STEP
    return max(VOICE_MIN, min(VOICE_MAX, int(stepped)))


def wanted(runtime: Any) -> bool:
    if _kind(runtime) == "diffusion" or _engine(runtime) != "llama.cpp":
        return False
    try:
        from backend.runner.llama import embedding_mode

        if embedding_mode(runtime):
            return False
    except Exception:  # noqa: BLE001
        pass
    return bool(_cfg(runtime).get("voice_slot"))


def voice_tokens(runtime: Any) -> int:
    return clamp_tokens(_cfg(runtime).get("voice_slot_tokens", VOICE_DEFAULT))


def main_slots(runtime: Any) -> int:
    try:
        slots = int(_cfg(runtime).get("parallel") or 0)
    except (TypeError, ValueError):
        slots = 0
    return slots if slots >= 1 else 1


def context_size(runtime: Any) -> int:
    try:
        return max(0, int(getattr(runtime, "context", 0) or _cfg(runtime).get("context") or 0))
    except (TypeError, ValueError):
        return 0


def chat_share(runtime: Any) -> int:
    return max(0, context_size(runtime) - voice_tokens(runtime))


def per_slot_cap(runtime: Any, mains: int | None = None) -> int:
    mains = main_slots(runtime) if mains is None else max(1, int(mains))
    return chat_share(runtime) // mains


def too_small_reason(runtime: Any, mains: int | None = None) -> str:
    mains = main_slots(runtime) if mains is None else max(1, int(mains))
    ctx = context_size(runtime)
    voice = voice_tokens(runtime)
    chat = ctx - voice
    if ctx <= 0:
        return "Set a context length before reserving a voice slot."
    if chat < max(MIN_CHAT_TOKENS, mains * MIN_CHAT_TOKENS):
        return (
            f"The context ({ctx} tokens) is too small for a {voice}-token voice slot "
            f"and {mains} chat slot{'s' if mains != 1 else ''}. "
            f"Raise Context Length or lower the voice slot size."
        )
    if per_slot_cap(runtime, mains) < MIN_CHAT_TOKENS:
        return (
            f"Each chat slot would get fewer than {MIN_CHAT_TOKENS} tokens after reserving "
            f"{voice} for voice. Raise Context Length, lower Parallel Slots, or shrink the voice slot."
        )
    return ""


def _user_flags(extra: str) -> set[str]:
    try:
        return {part.split("=", 1)[0] for part in shlex.split(extra or "")}
    except ValueError:
        return set()


def _flag_value(extra: str, names: set[str]) -> str | None:
    try:
        parts = shlex.split(extra or "")
    except ValueError:
        return None
    for index, part in enumerate(parts):
        flag, _, inline = part.partition("=")
        if flag in names:
            if inline:
                return inline
            if index + 1 < len(parts) and not parts[index + 1].startswith("-"):
                return parts[index + 1]
            return ""
    return None


def extra_parallel(runtime: Any) -> int | None:
    raw = _flag_value(str(getattr(runtime, "extra_flags", "") or ""), _PARALLEL_FLAGS)
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def flags_supported(binary: Path | None) -> bool:
    if binary is None:
        return False
    try:
        from backend.runner.moe import help_flags

        flags = help_flags(binary)
    except Exception:  # noqa: BLE001
        return False
    if not flags:
        return False
    unified = bool(flags & _UNIFIED_ON)
    per_slot = "--kv-unified-per-slot" in flags
    return unified and per_slot


def launch_args(runtime: Any, binary: Path | None) -> list[str]:
    """Flags for a voice split. Empty when off, unsupported, or not a llama.cpp chat server."""
    _cfg(runtime).pop("_voice_slot_id", None)
    _cfg(runtime).pop("_voice_note", None)
    if not wanted(runtime):
        return []
    extra = str(getattr(runtime, "extra_flags", "") or "")
    user = _user_flags(extra)
    if user & _UNIFIED_OFF:
        _cfg(runtime)["_voice_note"] = (
            "Extra flags turn unified KV off, so the voice slot was not reserved."
        )
        return []
    extra_np = extra_parallel(runtime)
    if extra_np is not None:
        if extra_np < 2:
            _cfg(runtime)["_voice_note"] = (
                "Extra flags set --parallel to 1, so the voice slot was not reserved."
            )
            return []
        mains = extra_np - 1
        total = extra_np
    else:
        mains = main_slots(runtime)
        total = mains + 1
    reason = too_small_reason(runtime, mains)
    if reason:
        raise HTTPException(status_code=400, detail=reason)
    if not flags_supported(binary):
        _cfg(runtime)["_voice_note"] = UNSUPPORTED_NOTE
        try:
            from backend.runner.manager import append_log

            append_log("WARN", "llama-server", getattr(runtime, "name", None) or getattr(runtime, "id", ""), UNSUPPORTED_NOTE)
        except Exception:  # noqa: BLE001
            pass
        return []
    cap = per_slot_cap(runtime, mains)
    args: list[str] = []
    if extra_np is None and not (user & _PARALLEL_FLAGS):
        args += ["--parallel", str(total)]
    if not (user & (_UNIFIED_ON | _UNIFIED_OFF)):
        args.append("--kv-unified")
    if not (user & _PER_SLOT_FLAGS):
        args += ["--kv-unified-per-slot", str(cap)]
    try:
        from backend.runner.moe import help_flags

        flags = help_flags(binary) or set()
    except Exception:  # noqa: BLE001
        flags = set()
    # Unified KV clears idle slots by default; that would empty a chat before Anvil saves it.
    if "--no-cache-idle-slots" in flags and not (user & _IDLE_FLAGS):
        args.append("--no-cache-idle-slots")
    _cfg(runtime)["_voice_slot_id"] = total - 1
    _cfg(runtime)["_voice_main_slots"] = mains
    _cfg(runtime)["_voice_tokens"] = voice_tokens(runtime)
    _cfg(runtime)["_voice_chat_cap"] = cap
    return args


def skip_dedicated_parallel(runtime: Any, binary: Path | None) -> bool:
    """True when voice launch will pass --parallel itself."""
    if not wanted(runtime):
        return False
    extra = str(getattr(runtime, "extra_flags", "") or "")
    if extra_parallel(runtime) is not None or (_user_flags(extra) & _UNIFIED_OFF):
        return False
    if too_small_reason(runtime):
        return False
    return flags_supported(binary)


def note_started(runtime: Any, command: list[str] | None = None) -> None:
    cfg = _cfg(runtime)
    command = list(command or [])
    if "--kv-unified-per-slot" in command and ("--kv-unified" in command or "-kvu" in command or cfg.get("_voice_slot_id") is not None):
        total = None
        if "--parallel" in command:
            try:
                total = int(command[command.index("--parallel") + 1])
            except (TypeError, ValueError, IndexError):
                total = None
        if total is None:
            extra_np = extra_parallel(runtime)
            total = extra_np if extra_np else main_slots(runtime) + 1
        if total and total >= 2:
            cfg["_voice_slot_id"] = total - 1
            cfg["_voice_main_slots"] = total - 1
            cfg["_voice_tokens"] = voice_tokens(runtime)
            try:
                cfg["_voice_chat_cap"] = int(command[command.index("--kv-unified-per-slot") + 1])
            except (TypeError, ValueError, IndexError):
                cfg["_voice_chat_cap"] = per_slot_cap(runtime, total - 1)
            return
    if wanted(runtime) and cfg.get("_voice_note"):
        return
    cfg.pop("_voice_slot_id", None)


def active_slot(runtime: Any) -> int | None:
    if runtime is None:
        return None
    raw = _cfg(runtime).get("_voice_slot_id")
    try:
        slot = int(raw)
    except (TypeError, ValueError):
        return None
    return slot if slot >= 1 else None


def active(runtime: Any) -> bool:
    return active_slot(runtime) is not None


def note_text(runtime: Any) -> str:
    return str(_cfg(runtime).get("_voice_note") or "")


def chat_context(runtime: Any) -> tuple[int, int] | None:
    """Per-chat tokens and main slot count when the voice split is live."""
    if not active(runtime):
        return None
    cap = int(_cfg(runtime).get("_voice_chat_cap") or per_slot_cap(runtime))
    mains = int(_cfg(runtime).get("_voice_main_slots") or main_slots(runtime))
    return cap, max(1, mains)


def _lock(server_id: str) -> asyncio.Lock:
    lock = _voice_locks.get(server_id)
    if lock is None:
        lock = asyncio.Lock()
        _voice_locks[server_id] = lock
    return lock


def _base(runtime: Any) -> str:
    endpoint = str(getattr(runtime, "endpoint", "") or "").rstrip("/")
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    if endpoint:
        return endpoint
    return f"http://127.0.0.1:{int(runtime.port)}"


def _headers(runtime: Any) -> dict[str, str]:
    try:
        from backend.runner.router import _headers_for

        return _headers_for(runtime)
    except Exception:  # noqa: BLE001
        return {}


def _strip(body: dict[str, Any]) -> dict[str, Any]:
    out = dict(body)
    out.pop("_anvil_voice", None)
    return out


def _too_long(prompt_tokens: int, limit: int) -> HTTPException:
    message = (
        f"{ERROR_TYPE}: This voice prompt is {prompt_tokens} tokens and leaves no room "
        f"for an answer in the {limit}-token voice slot."
    )
    return HTTPException(
        status_code=400,
        detail={"message": message, "type": ERROR_TYPE, "n_prompt_tokens": prompt_tokens, "n_voice_tokens": limit},
    )


async def count_prompt_tokens(runtime: Any, body: dict[str, Any]) -> int:
    """Token count from llama-server, including the chat template and tools."""
    import httpx

    base = _base(runtime)
    headers = {"Content-Type": "application/json", **_headers(runtime)}
    payload: dict[str, Any] = {"messages": list(body.get("messages") or [])}
    if body.get("tools"):
        payload["tools"] = body["tools"]
    if body.get("chat_template_kwargs") is not None:
        payload["chat_template_kwargs"] = body["chat_template_kwargs"]
    if body.get("tool_choice") is not None:
        payload["tool_choice"] = body["tool_choice"]
    async with httpx.AsyncClient(timeout=20) as client:
        templated = await client.post(f"{base}/apply-template", json=payload, headers=headers)
        if templated.status_code >= 400 and "tools" in payload:
            payload.pop("tools", None)
            templated = await client.post(f"{base}/apply-template", json=payload, headers=headers)
        templated.raise_for_status()
        prompt = str((templated.json() or {}).get("prompt") or "")
        tokenized = await client.post(
            f"{base}/tokenize",
            json={"content": prompt, "add_special": True, "parse_special": True},
            headers=headers,
        )
        tokenized.raise_for_status()
        tokens = (tokenized.json() or {}).get("tokens") or []
        return len(tokens)


def fit_voice_body(body: dict[str, Any], prompt_tokens: int, limit: int) -> dict[str, Any]:
    remaining = int(limit) - int(prompt_tokens)
    if remaining < MIN_ANSWER_TOKENS:
        raise _too_long(prompt_tokens, limit)
    out = dict(body)
    current = out.get("max_tokens", out.get("n_predict"))
    try:
        asked = int(current) if current is not None else remaining
    except (TypeError, ValueError):
        asked = remaining
    if asked < 1:
        asked = remaining
    capped = min(asked, remaining)
    out["max_tokens"] = capped
    if "n_predict" in out:
        out["n_predict"] = capped
    return out


async def _slots(runtime: Any) -> list[dict[str, Any]]:
    import httpx

    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.get(f"{_base(runtime)}/slots", headers=_headers(runtime))
        data = resp.json()
    return data if isinstance(data, list) else []


def _slot_busy(slots: list[dict[str, Any]], slot_id: int) -> bool:
    for item in slots:
        if not isinstance(item, dict):
            continue
        try:
            if int(item.get("id") or 0) == slot_id:
                return bool(item.get("is_processing"))
        except (TypeError, ValueError):
            continue
    return False


async def _wait_voice_slot(runtime: Any, slot_id: int, request: Any = None) -> None:
    deadline = time.monotonic() + 120
    while True:
        if request is not None:
            try:
                if await request.is_disconnected():
                    raise HTTPException(status_code=499, detail="Client disconnected while waiting for the voice slot.")
            except HTTPException:
                raise
            except Exception:  # noqa: BLE001
                pass
        try:
            slots = await _slots(runtime)
        except Exception:  # noqa: BLE001
            return
        if str(runtime.id) not in _VOICE_BUSY and not _slot_busy(slots, slot_id):
            return
        if time.monotonic() >= deadline:
            raise HTTPException(status_code=503, detail="Timed out waiting for the voice slot. Try again shortly.")
        await asyncio.sleep(0.05)


async def _pick_main_slot(runtime: Any, wanted_slot: Any, voice_id: int) -> int:
    try:
        slots = await _slots(runtime)
    except Exception:  # noqa: BLE001
        slots = []
    mains = []
    for item in slots:
        if not isinstance(item, dict):
            continue
        try:
            slot_id = int(item.get("id") or 0)
        except (TypeError, ValueError):
            continue
        if slot_id == voice_id:
            continue
        mains.append(item)
    if wanted_slot is not None:
        try:
            wanted_id = int(wanted_slot)
        except (TypeError, ValueError):
            wanted_id = None
        if wanted_id is not None and wanted_id != voice_id:
            return wanted_id
    for item in mains:
        if not item.get("is_processing"):
            return int(item.get("id") or 0)
    if mains:
        return int(mains[0].get("id") or 0)
    return 0


async def prepare(runtime: Any, path: str, body: dict[str, Any], request: Any = None) -> dict[str, Any]:
    """Pin slots and fit a voice prompt. No-op when the voice split is not live."""
    voice = voice_requested(body)
    out = _strip(body if isinstance(body, dict) else {})
    if path not in {"/chat/completions", "/completions"}:
        return out
    slot_id = active_slot(runtime)
    if slot_id is None:
        return out
    if voice and path == "/chat/completions":
        limit = int(_cfg(runtime).get("_voice_tokens") or voice_tokens(runtime))
        try:
            prompt_tokens = await count_prompt_tokens(runtime, out)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=f"Could not count voice prompt tokens with the server: {exc}",
            ) from exc
        out = fit_voice_body(out, prompt_tokens, limit)
        async with _lock(str(runtime.id)):
            await _wait_voice_slot(runtime, slot_id, request)
            _VOICE_BUSY.add(str(runtime.id))
            out["id_slot"] = slot_id
        return out
    chosen = await _pick_main_slot(runtime, out.get("id_slot"), slot_id)
    out["id_slot"] = chosen
    return out


def release(runtime: Any) -> None:
    if runtime is None:
        return
    _VOICE_BUSY.discard(str(getattr(runtime, "id", "") or ""))


def prepare_sync(runtime: Any, body: dict[str, Any]) -> dict[str, Any]:
    """Sync wrapper for openai_chat and other thread-pool callers."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(prepare(runtime, "/chat/completions", body))
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(prepare(runtime, "/chat/completions", body))).result()
