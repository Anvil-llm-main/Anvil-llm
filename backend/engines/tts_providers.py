"""Plugin text-to-speech backends (v1.6.2g).

A running plugin can register its own TTS engine with ``ctx.register_tts_provider(...)``. While the
plugin is enabled the provider shows up in Multi-Modal Engines -> Text-to-Speech next to Piper and
Kokoro, and when it is the selected backend every TTS path in Anvil uses it: ``POST /v1/audio/speech``,
the engine test box, ``ctx.tts()`` / ``ctx.tts_voices()`` (Telegram, Discord and other plugins).

Backend keys are ``plugin:<plugin_id>`` (or ``plugin:<plugin_id>:<id>`` for a second provider from the
same plugin), so they can never collide with ``piper`` or ``kokoro``. The plugin manager removes a
plugin's providers when it stops, is disabled or reloads; the saved backend setting is kept, and
``registry.tts_backend()`` falls back to Piper / Kokoro until the plugin is running again.

Provider contract::

    synthesize(text, voice=None, format="wav", speed=None) -> bytes | (bytes, media_type)   # sync or async
    list_voices() -> list[dict | str]                                                       # sync or async

Only the keyword arguments a callable accepts are passed (``**kwargs`` gets them all).
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger("anvil.tts_providers")

PREFIX = "plugin:"
MAX_VOICES = 500
_SLUG_RE = re.compile(r"[^a-z0-9_.-]+")
_VOICE_SETTING = "engine_tts_plugin_voice_"
MEDIA = {"wav": "audio/wav", "mp3": "audio/mpeg", "opus": "audio/ogg", "ogg": "audio/ogg", "aac": "audio/aac",
         "flac": "audio/flac", "pcm": "audio/pcm"}


@dataclass
class TtsProvider:
    key: str
    owner: str
    label: str
    synthesize: Callable[..., Any]
    list_voices: Callable[..., Any] | None = None
    default_voice: str | None = None
    meta: dict = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {"id": self.key, "label": self.label, "plugin": True, "plugin_id": self.owner}


_providers: dict[str, TtsProvider] = {}
_lock = threading.RLock()
_active_synth: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("anvil_tts_provider_stack", default=())


def is_plugin_key(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower().startswith(PREFIX)


def make_key(owner: str, provider_id: str | None = None) -> str:
    owner_slug = _SLUG_RE.sub("_", str(owner or "").strip().lower()).strip("_") or "plugin"
    sub = _SLUG_RE.sub("_", str(provider_id or "").strip().lower()).strip("_")
    if not sub or sub == owner_slug:
        return f"{PREFIX}{owner_slug}"
    return f"{PREFIX}{owner_slug}:{sub}"[:100]


def register(owner: str, label: str, synthesize: Callable[..., Any], *, list_voices: Callable[..., Any] | None = None,
             provider_id: str | None = None, default_voice: str | None = None) -> str:
    if not callable(synthesize):
        raise TypeError("register_tts_provider() needs a callable synthesize(text, voice=None, format='wav', speed=None).")
    if list_voices is not None and not callable(list_voices):
        raise TypeError("list_voices must be callable (or None).")
    key = make_key(owner, provider_id)
    label = (str(label or "").strip() or owner)[:80]
    with _lock:
        _providers[key] = TtsProvider(key=key, owner=str(owner), label=label, synthesize=synthesize,
                                      list_voices=list_voices, default_voice=(str(default_voice).strip() or None) if default_voice else None)
    log.info("TTS provider registered: %s (%s)", key, label)
    return key


def unregister(key: str) -> bool:
    with _lock:
        return _providers.pop(str(key or "").strip().lower(), None) is not None


def unregister_owner(owner: str) -> list[str]:
    with _lock:
        gone = [key for key, item in _providers.items() if item.owner == str(owner)]
        for key in gone:
            _providers.pop(key, None)
    if gone:
        log.info("TTS provider(s) removed with plugin %s: %s", owner, ", ".join(gone))
    return gone


def get(key: Any) -> TtsProvider | None:
    if not is_plugin_key(key):
        return None
    with _lock:
        return _providers.get(str(key).strip().lower())


def all_providers() -> list[TtsProvider]:
    with _lock:
        return sorted(_providers.values(), key=lambda item: (item.label.lower(), item.key))


def clear() -> None:  # tests
    with _lock:
        _providers.clear()


# -------------------------------------------------------------------------------- selected voice
def _voice_setting(key: str) -> str:
    return _VOICE_SETTING + _SLUG_RE.sub("_", key.lower())


def selected_voice(key: str) -> str | None:
    from backend import config

    value = (config.get_setting(_voice_setting(key), "") or "").strip()
    return value or None


def set_selected_voice(key: str, voice_id: str) -> None:
    from backend import config

    config.set_setting(_voice_setting(key), str(voice_id or "").strip()[:200])


# -------------------------------------------------------------------------------- voices
def _norm_voice(item: Any, provider: TtsProvider) -> dict[str, Any] | None:
    if isinstance(item, str):
        item = {"id": item}
    if not isinstance(item, dict):
        return None
    vid = str(item.get("id") or item.get("name") or item.get("voice") or "").strip()
    if not vid:
        return None
    label = str(item.get("label") or item.get("name") or vid)
    return {
        "id": vid[:200], "label": label[:120], "name": label[:120], "installed": True,
        "backend": provider.key, "plugin": True, "plugin_id": provider.owner,
        "language": str(item.get("language") or item.get("locale") or item.get("lang") or ""),
        "description": str(item.get("description") or "")[:300],
        "default": bool(item.get("default")),
    }


def _finish_voices(provider: TtsProvider, raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        items = list(raw or [])[:MAX_VOICES]
    except TypeError:
        items = []
    for item in items:
        voice = _norm_voice(item, provider)
        if voice and voice["id"] not in seen:
            seen.add(voice["id"])
            out.append(voice)
    chosen = selected_voice(provider.key) or provider.default_voice
    if chosen not in seen:  # the plugin's own default ({"default": true}), else the first voice
        chosen = next((v["id"] for v in out if v["default"]), out[0]["id"] if out else None)
    for voice in out:
        voice["active"] = voice["id"] == chosen
    return out


def voices(provider: TtsProvider) -> list[dict[str, Any]]:
    """Voices in Anvil's voice-list format. Safe from sync code (async list_voices runs when no loop is running)."""
    if provider.list_voices is None:
        return _finish_voices(provider, [{"id": provider.default_voice or "default", "label": "Default"}])
    try:
        raw = provider.list_voices()
        if inspect.isawaitable(raw):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                raw = asyncio.run(_await(raw))
            else:
                if inspect.iscoroutine(raw):
                    raw.close()
                log.warning("%s: async list_voices() can't be called from a running event loop here; use voices_async()", provider.key)
                raw = []
    except Exception as exc:  # noqa: BLE001
        log.warning("%s: list_voices() failed: %s", provider.key, exc)
        raw = []
    return _finish_voices(provider, raw)


async def voices_async(provider: TtsProvider) -> list[dict[str, Any]]:
    if provider.list_voices is None:
        return voices(provider)
    try:
        if inspect.iscoroutinefunction(provider.list_voices):
            raw = await provider.list_voices()
        else:
            raw = await asyncio.to_thread(provider.list_voices)
            if inspect.isawaitable(raw):
                raw = await raw
    except Exception as exc:  # noqa: BLE001
        log.warning("%s: list_voices() failed: %s", provider.key, exc)
        raw = []
    return _finish_voices(provider, raw)


async def _await(value):
    return await value


# -------------------------------------------------------------------------------- synthesis
def _accepted_kwargs(fn: Callable, wanted: dict[str, Any]) -> dict[str, Any]:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return wanted
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return wanted
    return {k: v for k, v in wanted.items() if k in params}


def sniff_media(data: bytes, fallback: str = "wav") -> str:
    head = bytes(data[:12])
    if head[:4] == b"RIFF":
        return "audio/wav"
    if head[:3] == b"ID3" or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "audio/mpeg"
    if head[:4] == b"OggS":
        return "audio/ogg"
    if head[:4] == b"fLaC":
        return "audio/flac"
    return MEDIA.get((fallback or "wav").lower(), "audio/wav")


def in_provider(key: str) -> bool:
    """True while this provider's own synthesize() is running (so a nested ctx.tts() can't loop forever)."""
    return key in _active_synth.get()


def resolve_voice(provider: TtsProvider, voice: str | None) -> str | None:
    requested = str(voice or "").strip()
    if requested and requested.lower() != "default":
        return requested
    return selected_voice(provider.key) or provider.default_voice or None


async def synthesize(provider: TtsProvider, text: str, *, voice: str | None = None, response_format: str = "wav",
                     speed: float | None = None) -> tuple[bytes, str]:
    from fastapi import HTTPException

    fmt = (response_format or "wav").lower()
    kwargs = _accepted_kwargs(provider.synthesize, {"voice": resolve_voice(provider, voice), "format": fmt, "speed": speed})
    token = _active_synth.set(_active_synth.get() + (provider.key,))
    try:
        if inspect.iscoroutinefunction(provider.synthesize):
            result = await provider.synthesize(text, **kwargs)
        else:
            ctx_copy = contextvars.copy_context()
            result = await asyncio.to_thread(ctx_copy.run, provider.synthesize, text, **kwargs)
            if inspect.isawaitable(result):
                result = await result
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"{provider.label} (plugin TTS) failed: {type(exc).__name__}: {exc}"[:600]) from None
    finally:
        _active_synth.reset(token)
    media = None
    if isinstance(result, (tuple, list)) and result:
        result, media = result[0], (result[1] if len(result) > 1 else None)
    if isinstance(result, (bytearray, memoryview)):
        result = bytes(result)
    if not isinstance(result, bytes) or not result:
        raise HTTPException(status_code=502, detail=f"{provider.label} (plugin TTS) returned no audio.")
    return result, (str(media) if media else sniff_media(result, fmt))
