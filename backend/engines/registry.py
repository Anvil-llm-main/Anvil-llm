"""Engine configuration, binary detection and one-click install helpers."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import stat
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx

from backend import config

ENGINES = ("image", "stt", "tts")
TTS_BACKENDS = ("piper", "kokoro")
ENGINE_LABELS = {
    "image": "Image Generation · stable-diffusion.cpp",
    "stt": "Speech-to-Text · whisper.cpp",
    "tts": "Text-to-Speech · Piper / Kokoro",
}
BINARY_NAMES = {
    "image": ("sd-cli", "sd", "stable-diffusion"),
    "stt": ("whisper-cli", "whisper-cpp", "whisper"),
    "piper": ("piper",),
    "kokoro": ("kokoro-tts", "kokoro"),
}
MODEL_SUFFIXES = {
    "image": (".gguf", ".safetensors", ".ckpt"),
    "stt": (".bin", ".gguf"),
    "tts": (".onnx", ".pth"),
}
SETTING_KEYS = ("binary", "model", "extra_args", "backend", "voices")
INSTALL_SOURCES = {
    "image": {"repo": "leejet/stable-diffusion.cpp", "kind": "binary"},
    "piper": {"repo": "rhasspy/piper", "kind": "binary"},
}
MODEL_DOWNLOADS = {
    "stt": [
        {
            "name": "ggml-base.en.bin",
            "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
        }
    ],
    "tts": [
        {
            "name": "en_US-lessac-medium.onnx",
            "url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        },
        {
            "name": "en_US-lessac-medium.onnx.json",
            "url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
        },
    ],
}
MANUAL_HELP = {
    "image": "Install stable-diffusion.cpp (one-click download below, or build from github.com/leejet/stable-diffusion.cpp) "
             "and set Model path to an SD 1.5 / SDXL / FLUX .gguf or .safetensors file.",
    "stt": "Build whisper.cpp (git clone https://github.com/ggml-org/whisper.cpp && cmake -B build && cmake --build build -j) "
           "and set Binary to build/bin/whisper-cli, or put whisper-cli on PATH. One click downloads the base.en model.",
    "tts": "Piper: one click downloads the Linux binary + the en_US-lessac voice. Kokoro: pip install kokoro-tts and "
           "choose the Kokoro backend (set Model/Voices paths to kokoro-v1.0.onnx and voices-v1.0.bin).",
}

_install_state: dict[str, dict[str, Any]] = {}
_install_tasks: dict[str, asyncio.Task] = {}


def engines_root() -> Path:
    override = os.environ.get("LLM_DASH_ENGINES_DIR")
    path = Path(override) if override else config.DATA_DIR / "engines"
    path.mkdir(parents=True, exist_ok=True)
    return path


def engine_dir(engine: str) -> Path:
    path = engines_root() / engine
    path.mkdir(parents=True, exist_ok=True)
    return path


def _key(engine: str, name: str) -> str:
    return f"engine_{engine}_{name}"


def get_config(engine: str) -> dict[str, str]:
    data = {name: (config.get_setting(_key(engine, name), "") or "") for name in SETTING_KEYS}
    if engine == "tts" and data["backend"] not in TTS_BACKENDS:
        data["backend"] = "piper"
    return data


def _clean_path(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if "\x00" in text or not text.startswith("/"):
        raise ValueError("Paths must be absolute.")
    return os.path.normpath(text)[:4096]


_EXTRA_RE = re.compile(r"^[A-Za-z0-9_./=:,+\- ]{0,400}$")


def set_config(engine: str, patch: dict[str, Any]) -> dict[str, str]:
    if engine not in ENGINES:
        raise ValueError("Unknown engine.")
    for name in ("binary", "model", "voices"):
        if name in patch and patch[name] is not None:
            config.set_setting(_key(engine, name), _clean_path(patch[name]))
    if patch.get("extra_args") is not None:
        extra = str(patch["extra_args"]).strip()
        if not _EXTRA_RE.match(extra):
            raise ValueError("Extra arguments contain unsupported characters.")
        config.set_setting(_key(engine, "extra_args"), extra)
    if patch.get("backend") is not None:
        backend = str(patch["backend"]).strip().lower()
        if engine != "tts" or backend not in TTS_BACKENDS:
            raise ValueError("Backend must be piper or kokoro (Text-to-Speech only).")
        config.set_setting(_key(engine, "backend"), backend)
    return get_config(engine)


def _executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(engine: str) -> Path | None:
    cfg = get_config(engine)
    names = BINARY_NAMES["image" if engine == "image" else "stt" if engine == "stt" else cfg["backend"]]
    if cfg["binary"]:
        configured = Path(cfg["binary"])
        return configured if _executable(configured) else None
    local = engine_dir(engine)
    for name in names:
        for candidate in sorted(local.rglob(name)):
            if _executable(candidate):
                return candidate
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def find_model(engine: str) -> Path | None:
    cfg = get_config(engine)
    if cfg["model"]:
        path = Path(cfg["model"])
        return path if path.is_file() else None
    models = engine_dir(engine) / "models"
    if models.is_dir():
        for candidate in sorted(models.rglob("*")):
            if candidate.is_file() and candidate.name.lower().endswith(MODEL_SUFFIXES[engine]):
                return candidate
    return None


def engine_status(engine: str) -> dict[str, Any]:
    cfg = get_config(engine)
    binary = find_binary(engine)
    model = find_model(engine)
    ready = bool(binary and model)
    if engine == "tts" and cfg["backend"] == "kokoro" and binary and not model:
        ready = True  # kokoro-tts can fetch its own default model
    if ready:
        message = "Ready"
    elif not binary:
        message = f"Not installed yet — {MANUAL_HELP[engine]}"
    else:
        message = "Binary found — set a model path (or use the download helper)."
    return {
        "engine": engine,
        "label": ENGINE_LABELS[engine],
        "installed": bool(binary),
        "ready": ready,
        "binary": str(binary) if binary else None,
        "model": str(model) if model else None,
        "config": cfg,
        "message": message,
        "help": MANUAL_HELP[engine],
        "install_dir": str(engine_dir(engine)),
        "can_install_binary": (engine == "image") or (engine == "tts" and cfg["backend"] == "piper"),
        "can_download_model": engine in MODEL_DOWNLOADS and (engine != "tts" or cfg["backend"] == "piper"),
        "install": dict(_install_state.get(engine) or {"state": "idle"}),
        "addon": _addon_public(engine),
    }


def _addon_public(engine: str) -> dict[str, Any] | None:
    from backend.engines import addons

    addon = addons.addon_for(engine)
    if not addon:
        return None
    data = addon.public()
    if addon.binary == "source-cmake":
        data["missing_tools"] = addons.missing_build_tools()
    return data


# --------------------------------------------------------------------------------------------
# install helpers
# --------------------------------------------------------------------------------------------
def pick_engine_asset(assets: list[dict[str, Any]], engine: str, backend: str = "cpu") -> dict[str, Any] | None:
    ranked: list[tuple[int, dict[str, Any]]] = []
    for item in assets or []:
        name = str(item.get("name") or "").lower()
        if not name.endswith((".zip", ".tar.gz", ".tgz")):
            continue
        if any(token in name for token in ("win", "macos", "darwin", "osx", "android", "arm64", "aarch64")):
            continue
        if "linux" not in name and "ubuntu" not in name:
            continue
        score = 1
        if engine == "image":
            if backend == "cuda" and "cuda" in name:
                score = 4
            elif backend == "vulkan" and "vulkan" in name:
                score = 4
            elif not any(tok in name for tok in ("cuda", "vulkan", "rocm", "hip", "sycl")):
                score = 3 if backend in {"cpu", "auto"} else 2
            if "avx512" in name:
                score -= 1
        elif "x86_64" in name or "amd64" in name:
            score = 3
        ranked.append((score, item))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return ranked[0][1] if ranked else None


def _extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                target = (dest / member.filename).resolve()
                if not str(target).startswith(str(dest.resolve()) + os.sep) and target != dest.resolve():
                    raise ValueError("Archive contains unsafe paths.")
            handle.extractall(dest)
    else:
        with tarfile.open(archive, "r:*") as handle:
            handle.extractall(dest, filter="data")
    for path in dest.rglob("*"):
        if path.is_file() and (path.name in {n for names in BINARY_NAMES.values() for n in names} or path.suffix in {"", ".so"}):
            mode = path.stat().st_mode
            path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP)


async def _download(client: httpx.AsyncClient, url: str, dest: Path, engine: str) -> None:
    tmp = dest.with_name(dest.name + ".part")
    async with client.stream("GET", url) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        done = 0
        with open(tmp, "wb") as handle:
            async for chunk in resp.aiter_bytes(1024 * 256):
                handle.write(chunk)
                done += len(chunk)
                if total:
                    _install_state[engine]["progress"] = round(done * 100 / total, 1)
    tmp.replace(dest)


async def _install_binary(engine: str) -> str:
    from backend.updater.core import github_base, resolve_gpu_backend, USER_AGENT

    source_key = "image" if engine == "image" else get_config("tts")["backend"]
    source = INSTALL_SOURCES.get(source_key)
    if not source:
        raise ValueError(MANUAL_HELP[engine])
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True, headers=headers) as client:
        resp = await client.get(f"{github_base()}/repos/{source['repo']}/releases/latest")
        resp.raise_for_status()
        release = resp.json() or {}
        try:
            backend = resolve_gpu_backend()
        except Exception:  # noqa: BLE001
            backend = "cpu"
        asset = pick_engine_asset(list(release.get("assets") or []), engine, backend)
        if not asset:
            raise ValueError(f"No Linux build found in {source['repo']} {release.get('tag_name') or ''}. {MANUAL_HELP[engine]}")
        url = asset.get("browser_download_url") or asset.get("url")
        work = engine_dir(engine)
        archive = work / Path(str(asset.get("name"))).name
        await _download(client, url, archive, engine)
    current = work / "current"
    staged = work / "current.new"
    shutil.rmtree(staged, ignore_errors=True)
    _extract(archive, staged)
    archive.unlink(missing_ok=True)
    if current.exists():
        shutil.rmtree(current, ignore_errors=True)
    staged.replace(current)
    return f"Installed {asset.get('name')} ({release.get('tag_name') or 'latest'})"


async def _download_models(engine: str) -> str:
    items = MODEL_DOWNLOADS.get(engine) or []
    if not items:
        raise ValueError("No built-in model download for this engine.")
    models = engine_dir(engine) / "models"
    models.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=True) as client:
        for item in items:
            dest = models / item["name"]
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            await _download(client, item["url"], dest, engine)
    return f"Downloaded {', '.join(item['name'] for item in items)}"


async def _run_install(engine: str, action: str) -> None:
    _install_state[engine] = {"state": "running", "action": action, "progress": 0.0, "message": "Starting…", "started": time.time()}
    try:
        message = await (_install_binary(engine) if action == "binary" else _download_models(engine))
        _install_state[engine].update(state="done", message=message, progress=100.0)
    except asyncio.CancelledError:
        _install_state[engine].update(state="error", message="Cancelled")
        raise
    except Exception as exc:  # noqa: BLE001
        _install_state[engine].update(state="error", message=str(exc)[:400])


def start_install(engine: str, action: str) -> dict[str, Any]:
    if engine not in ENGINES:
        raise ValueError("Unknown engine.")
    if action not in {"binary", "model"}:
        raise ValueError("action must be 'binary' or 'model'.")
    status = engine_status(engine)
    if action == "binary" and not status["can_install_binary"]:
        raise ValueError(MANUAL_HELP[engine])
    if action == "model" and not status["can_download_model"]:
        raise ValueError("No built-in model download for this engine; set a model path instead.")
    task = _install_tasks.get(engine)
    if task and not task.done():
        return engine_status(engine)
    _install_tasks[engine] = asyncio.create_task(_run_install(engine, action))
    _install_state[engine] = {"state": "running", "action": action, "progress": 0.0, "message": "Starting…"}
    return engine_status(engine)


async def wait_install(engine: str) -> None:
    task = _install_tasks.get(engine)
    if task:
        await task
