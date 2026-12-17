"""Curated Piper TTS voices and download / switch helpers.

Verified live against ``rhasspy/piper-voices`` on Hugging Face (HTTP 200 for both
``.onnx`` and ``.onnx.json``). Downloads are pinned to the ``v1.0.0`` tag because the
``main`` branch added multi-codepoint diphthong keys that Piper 1.2.0 rejects
("Phonemes must be one codepoint"). The catalogue is a small UK/US English set; any
extra ``.onnx`` files already in the TTS models folder are also listed.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from backend.engines import registry

HF_VOICES = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"


@dataclass(frozen=True)
class PiperVoice:
    id: str
    label: str
    locale: str
    quality: str
    size_hint: str
    filename: str
    url: str
    config_filename: str
    config_url: str
    default: bool = False
    description: str = ""

    def public(self) -> dict[str, Any]:
        return asdict(self)


def _asset(locale: str, name: str, quality: str) -> tuple[str, str, str, str]:
    """Return (filename, url, config_filename, config_url) for a piper-voices asset."""
    voice_id = f"{locale}-{name}-{quality}"
    filename = f"{voice_id}.onnx"
    rel = f"en/{locale}/{name}/{quality}/{filename}"
    url = f"{HF_VOICES}/{rel}"
    return filename, url, f"{filename}.json", f"{url}.json"


def _voice(locale: str, name: str, quality: str, label: str, *, default: bool = False, description: str = "", size_hint: str = "~63 MB") -> PiperVoice:
    filename, url, config_filename, config_url = _asset(locale, name, quality)
    return PiperVoice(
        id=f"{locale}-{name}-{quality}",
        label=label,
        locale=locale,
        quality=quality,
        size_hint=size_hint,
        filename=filename,
        url=url,
        config_filename=config_filename,
        config_url=config_url,
        default=default,
        description=description,
    )


# Curated set — every URL was verified with curl -fsSLI (HTTP 200) on 2026-12-03.
PIPER_VOICES: tuple[PiperVoice, ...] = (
    _voice("en_GB", "alan", "medium", "UK Male · Alan", description="British English, male."),
    _voice("en_GB", "northern_english_male", "medium", "UK Northern Male", description="Northern English, male."),
    _voice("en_GB", "alba", "medium", "UK Female · Alba", description="Scottish English, female."),
    _voice("en_GB", "jenny_dioco", "medium", "UK Female · Jenny", description="British English, female."),
    _voice("en_US", "lessac", "medium", "US Female · Lessac", default=True, description="American English, female. Default starter voice."),
    _voice("en_US", "amy", "medium", "US Female · Amy", description="American English, female."),
    _voice("en_US", "ryan", "medium", "US Male · Ryan", description="American English, male."),
    _voice("en_US", "joe", "medium", "US Male · Joe", description="American English, male."),
    _voice("en_US", "kristin", "medium", "US Female · Kristin", description="American English, female."),
    _voice("en_US", "ljspeech", "medium", "US Female · LJSpeech", description="American English, female, single speaker."),
    _voice("en_GB", "cori", "medium", "UK Female · Cori", description="British English, female."),
    _voice("en_GB", "southern_english_female", "low", "UK Female · Southern", description="British English, female.", size_hint="~63 MB"),
)

DEFAULT_VOICE_ID = next(voice.id for voice in PIPER_VOICES if voice.default)
_VOICES_BY_ID = {voice.id: voice for voice in PIPER_VOICES}


def models_dir() -> Path:
    path = registry.engine_dir("tts") / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path



def _piper_config_path(model_or_config: str | Path | None) -> Path | None:
    """Return the ``.onnx.json`` sidecar path for a Piper model (or the path itself)."""
    if not model_or_config:
        return None
    path = Path(model_or_config)
    name = path.name
    if name.endswith(".onnx.json"):
        return path
    if name.endswith(".onnx"):
        return Path(str(path) + ".json")
    return path.with_suffix(path.suffix + ".json") if path.suffix else path


def _sanitize_piper_config(json_path: str | Path | None) -> bool:
    """Strip multi-codepoint ``phoneme_id_map`` keys that Piper 1.2.0 rejects.

    Returns True if the file was rewritten. Missing, empty, or already-clean
    configs (and unreadable JSON) are left untouched.
    """
    if not json_path:
        return False
    path = Path(json_path)
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    phoneme_map = data.get("phoneme_id_map")
    if not isinstance(phoneme_map, dict):
        return False
    cleaned = {key: value for key, value in phoneme_map.items() if not (isinstance(key, str) and len(key) > 1)}
    if len(cleaned) == len(phoneme_map):
        return False
    data["phoneme_id_map"] = cleaned
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return True


def _norm(value: str | None) -> str:
    return str(value or "").strip()


def _filename_of(value: str | Path | None) -> str:
    text = _norm(str(value) if value is not None else "")
    if not text:
        return ""
    return Path(text).name


def _voice_file_ok(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _active_model() -> Path | None:
    return registry.find_model("tts")


def _matches_voice(key: str, *, voice_id: str, filename: str) -> bool:
    needle = _norm(key)
    if not needle:
        return False
    name = _filename_of(needle)
    stem = filename[:-5] if filename.endswith(".onnx") else filename
    candidates = {voice_id, filename, stem, voice_id.replace("-", "_"), filename.replace("-", "_")}
    return needle in candidates or name in candidates


def catalog_voice(voice_id: str) -> PiperVoice | None:
    return _VOICES_BY_ID.get(_norm(voice_id))


def _local_label(filename: str) -> str:
    stem = filename[:-5] if filename.lower().endswith(".onnx") else filename
    parts = stem.split("-")
    locale = parts[0] if parts else ""
    quality = parts[-1] if len(parts) > 2 else ""
    name = "-".join(parts[1:-1]) if len(parts) > 2 else stem
    region = {"en_GB": "UK", "en_US": "US"}.get(locale, locale or "Local")
    pretty = name.replace("_", " ").strip().title() or stem
    suffix = f" · {quality}" if quality and quality not in pretty.lower() else ""
    return f"{region} · {pretty}{suffix}" if pretty else stem


def list_piper_voices() -> list[dict[str, Any]]:
    """Curated voices plus any extra local ``.onnx`` files, with installed/active flags."""
    folder = models_dir()
    active = _active_model()
    active_name = active.name if active and active.is_file() else ""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for voice in PIPER_VOICES:
        dest = folder / voice.filename
        installed = _voice_file_ok(dest)
        if not installed and active and active.name == voice.filename and _voice_file_ok(active):
            dest = active
            installed = True
        item = voice.public()
        item["installed"] = installed
        item["active"] = bool(active_name and active_name == voice.filename)
        item["model_path"] = str(dest) if installed else None
        item["local"] = False
        out.append(item)
        seen.add(voice.filename)
    if folder.is_dir():
        for path in sorted(folder.glob("*.onnx")):
            if path.name in seen or not _voice_file_ok(path):
                continue
            voice_id = path.name[:-5] if path.name.endswith(".onnx") else path.name
            config_name = f"{path.name}.json"
            out.append({
                "id": voice_id,
                "label": _local_label(path.name),
                "locale": voice_id.split("-")[0] if "-" in voice_id else "",
                "quality": voice_id.split("-")[-1] if voice_id.count("-") >= 2 else "",
                "size_hint": "",
                "filename": path.name,
                "url": "",
                "config_filename": config_name,
                "config_url": "",
                "default": False,
                "description": "Your uploaded Piper voice." if Path(str(path) + ".uploaded").is_file() else "Locally installed Piper voice.",
                "installed": True,
                "active": bool(active and active.resolve() == path.resolve()),
                "model_path": str(path),
                "local": True,
                "uploaded": Path(str(path) + ".uploaded").is_file(),  # v1.5.7
                "has_config": Path(str(path) + ".json").is_file(),
            })
            seen.add(path.name)
    return out


def resolve_voice(voice_id: str | None) -> dict[str, Any] | None:
    key = _norm(voice_id)
    if not key:
        return None
    for item in list_piper_voices():
        if _matches_voice(key, voice_id=item["id"], filename=item["filename"]):
            return item
    return None


def resolve_installed_model(voice: str | None) -> Path | None:
    """Return the ``.onnx`` path for an already-installed voice, or ``None`` to use the default."""
    item = resolve_voice(voice)
    if not item or not item.get("installed") or not item.get("model_path"):
        return None
    path = Path(str(item["model_path"]))
    return path if _voice_file_ok(path) else None


def _activate(path: Path) -> str:
    if not _voice_file_ok(path):
        raise ValueError(f"Voice file is missing: {path}")
    _sanitize_piper_config(_piper_config_path(path))
    registry.set_config("tts", {"model": str(path), "backend": "piper"})
    return str(path)


def _busy() -> bool:
    task = registry._install_tasks.get("tts")
    return bool(task and not task.done())


async def download_and_activate(voice_id: str) -> dict[str, Any]:
    item = resolve_voice(voice_id)
    if item is None:
        raise ValueError("Unknown Piper voice.")
    dest_dir = models_dir()
    dest = dest_dir / item["filename"]
    config_dest = dest_dir / item["config_filename"]
    label = item["label"]
    if _voice_file_ok(dest) and (not item["config_url"] or _voice_file_ok(config_dest)):
        model_path = _activate(dest)
        return {"status": "ready", "voice_id": item["id"], "model_path": model_path, "message": f"{label} is now the active voice."}

    if not item.get("url"):
        raise ValueError("That voice is not available for download.")

    registry._install_state["tts"] = {
        "state": "running",
        "action": "voice",
        "step": "model",
        "voice_id": item["id"],
        "progress": 0.0,
        "message": f"Downloading {label}…",
        "started": time.time(),
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=True) as client:
            if not _voice_file_ok(dest):
                await registry._download(client, item["url"], dest, "tts")
            if item.get("config_url") and not _voice_file_ok(config_dest):
                await registry._download(client, item["config_url"], config_dest, "tts")
        _sanitize_piper_config(config_dest)
        if not _voice_file_ok(dest):
            raise RuntimeError(f"Download finished but {item['filename']} is missing.")
        model_path = _activate(dest)
        registry._install_state["tts"].update(
            state="done",
            progress=100.0,
            message=f"{label} is ready.",
            finished=time.time(),
            voice_id=item["id"],
        )
        return {"status": "ready", "voice_id": item["id"], "model_path": model_path, "message": f"{label} is ready."}
    except asyncio.CancelledError:
        registry._install_state["tts"].update(state="error", message="Cancelled")
        raise
    except Exception as exc:  # noqa: BLE001
        registry._install_state["tts"].update(state="error", message=str(exc)[:400], finished=time.time())
        raise


def list_voices() -> list[dict[str, Any]]:
    """Voices for the *active* TTS backend: a plugin's voices (v1.6.2g), Kokoro's built-in set or the Piper catalogue."""
    provider = registry.tts_plugin_provider()
    if provider is not None:
        from backend.engines import tts_providers

        return tts_providers.voices(provider)
    if registry.tts_backend() == "kokoro":
        from backend.engines import kokoro

        return kokoro.list_voices()
    return list_piper_voices()


def select_kokoro_voice(voice_id: str) -> dict[str, Any]:
    """Save the active Kokoro voice. All voices live in voices-v1.0.bin, so this is instant."""
    from backend.engines import kokoro

    item = kokoro.catalog_voice(voice_id)
    if item is None:
        raise ValueError("Unknown Kokoro voice.")
    registry.set_config("tts", {"kokoro_voice": item["id"]})
    ready = kokoro.installed()
    message = (
        f"{item['label']} is now the active voice."
        if ready
        else f"{item['label']} saved — click Install & Configure to install Kokoro and use it."
    )
    return {
        **_public_status(),
        "status": "ready",
        "backend": "kokoro",
        "voice_id": item["id"],
        "model_path": str(registry.kokoro_dir() / "models" / registry.KOKORO_MODEL_FILE) if ready else None,
        "message": message,
    }


def start_select_voice(voice_id: str) -> dict[str, Any]:
    """Switch to an installed voice immediately, or start a background download.

    Kokoro voice ids (``bf_emma`` …) are saved without touching the Piper config or switching the
    backend; Piper voice ids behave exactly as before (and select the Piper backend).
    """
    from backend.engines import kokoro

    provider = registry.tts_plugin_provider()
    if provider is not None:
        from backend.engines import tts_providers

        plugin_voices = tts_providers.voices(provider)
        item = next((v for v in plugin_voices if v["id"] == voice_id), None)
        if item is not None:
            tts_providers.set_selected_voice(provider.key, item["id"])
            return {**_public_status(), "status": "ready", "backend": provider.key, "voice_id": item["id"],
                    "message": f"{item['label']} is now the active {provider.label} voice."}
    if kokoro.catalog_voice(voice_id):
        return select_kokoro_voice(voice_id)
    item = resolve_voice(voice_id)
    if item is None:
        raise ValueError("Unknown voice." if registry.tts_backend() == "kokoro" else "Unknown Piper voice.")
    dest = models_dir() / item["filename"]
    if item.get("model_path") and _voice_file_ok(Path(item["model_path"])):
        dest = Path(item["model_path"])
    if _voice_file_ok(dest):
        # Sidecar may still be missing for a curated voice — download just the json if needed.
        config_dest = models_dir() / item["config_filename"]
        if item.get("config_url") and not _voice_file_ok(config_dest):
            if _busy():
                status = registry.engine_status("tts")
                return {
                    "status": "downloading",
                    "voice_id": item["id"],
                    "model_path": str(dest),
                    "message": status.get("install", {}).get("message") or "A TTS download is already running.",
                    **_public_status(),
                }
            registry._install_tasks["tts"] = asyncio.create_task(download_and_activate(item["id"]))
            registry._install_state["tts"] = {
                "state": "running",
                "action": "voice",
                "voice_id": item["id"],
                "progress": 0.0,
                "message": f"Downloading {item['label']} config…",
            }
            return {
                "status": "downloading",
                "voice_id": item["id"],
                "model_path": str(dest),
                "message": f"Downloading {item['label']}…",
                **_public_status(),
            }
        model_path = _activate(dest)
        return {
            "status": "ready",
            "voice_id": item["id"],
            "model_path": model_path,
            "message": f"{item['label']} is now the active voice.",
            **_public_status(),
        }

    if not item.get("url"):
        raise ValueError("That voice is not available for download.")
    if _busy():
        status = registry.engine_status("tts")
        current = (status.get("install") or {}).get("voice_id") or item["id"]
        return {
            "status": "downloading",
            "voice_id": current,
            "model_path": None,
            "message": (status.get("install") or {}).get("message") or "A TTS download is already running.",
            **_public_status(),
        }
    registry._install_state["tts"] = {
        "state": "running",
        "action": "voice",
        "voice_id": item["id"],
        "progress": 0.0,
        "message": f"Downloading {item['label']}…",
    }
    registry._install_tasks["tts"] = asyncio.create_task(download_and_activate(item["id"]))
    return {
        "status": "downloading",
        "voice_id": item["id"],
        "model_path": None,
        "message": f"Downloading {item['label']}…",
        **_public_status(),
    }


def _public_status() -> dict[str, Any]:
    status = registry.engine_status("tts")
    status["voices"] = list_voices()
    status["route"] = "/v1/audio/speech"
    return status


def voices_payload() -> dict[str, Any]:
    backend = registry.tts_backend()
    voices = list_voices()
    active = next((item["id"] for item in voices if item.get("active")), None)
    default = registry.KOKORO_DEFAULT_VOICE if backend == "kokoro" else DEFAULT_VOICE_ID
    provider = registry.tts_plugin_provider()
    if provider is not None:
        default = provider.default_voice or active or (voices[0]["id"] if voices else None)
        return {"backend": backend, "voices": voices, "active": active, "default": default,
                "plugin": True, "plugin_id": provider.owner, "label": provider.label}
    return {"backend": backend, "voices": voices, "active": active, "default": default}


async def wait_voice_job() -> None:
    task = registry._install_tasks.get("tts")
    if task:
        await task
