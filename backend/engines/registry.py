"""Engine configuration, binary detection and one-click install helpers."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import stat
import subprocess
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
# v1.5.7: companion files for the built-in Image Generation engine (same flags as diffusion servers).
IMAGE_COMPANION_KEYS = ("vae", "clip_l", "clip_g", "t5xxl", "llm")
IMAGE_MODEL_MODES = ("auto", "full", "diffusion")
# v1.5.4m: Piper keeps the legacy ``engine_tts_*`` keys; Kokoro has its own ``engine_tts_kokoro_*`` keys
# so switching the TTS backend never feeds one backend's binary/model to the other.
TTS_SCOPED_KEYS = ("binary", "model", "voices", "extra_args")
KOKORO_DEFAULT_VOICE = "af_heart"
KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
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
            "url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        },
        {
            "name": "en_US-lessac-medium.onnx.json",
            "url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
        },
    ],
}
MANUAL_HELP = {
    "image": "Install stable-diffusion.cpp (one-click download below, or build from github.com/leejet/stable-diffusion.cpp) "
             "and set Model path to an SD 1.5 / SDXL / FLUX .gguf or .safetensors file.",
    "stt": "Build whisper.cpp (git clone https://github.com/ggml-org/whisper.cpp && cmake -B build && cmake --build build -j) "
           "and set Binary to build/bin/whisper-cli, or put whisper-cli on PATH. One click downloads the base.en model.",
    "tts": "Piper: one click downloads the Linux binary + the en_US-lessac voice. Kokoro: one click creates a private "
           "Python venv with kokoro-onnx + soundfile and downloads kokoro-v1.0.onnx and voices-v1.0.bin (CPU only).",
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


def _tts_key(name: str, backend: str) -> str:
    """Setting key for a TTS field: Piper uses the legacy keys, Kokoro its own ``kokoro_`` keys."""
    return _key("tts", name if backend == "piper" else f"kokoro_{name}")


def saved_tts_backend() -> str:
    """The raw saved TTS backend: ``piper``, ``kokoro`` or a plugin key (``plugin:<id>``), even if that plugin is off."""
    return (config.get_setting(_key("tts", "backend"), "") or "").strip().lower()


def native_tts_backend() -> str:
    """Piper or Kokoro: the built-in backend whose binary/model paths are in use (v1.6.2g).

    When a plugin backend is selected this is the built-in backend that was in use before it (so a
    disabled plugin falls back to it), else Piper, or Kokoro if only Kokoro is configured.
    """
    value = saved_tts_backend()
    if value in TTS_BACKENDS:
        return value
    last = (config.get_setting(_key("tts", "native_backend"), "") or "").strip().lower()
    if last in TTS_BACKENDS:
        return last
    if value and not _tts_value("binary", "piper") and _tts_value("binary", "kokoro"):
        return "kokoro"
    return "piper"


def tts_backend() -> str:
    """The backend every TTS call uses right now.

    v1.6.2g: a plugin backend (``plugin:<id>``) while that plugin is enabled and has registered its
    provider; otherwise Piper / Kokoro (a saved plugin backend whose plugin is off falls back cleanly).
    """
    value = saved_tts_backend()
    if value.startswith("plugin:"):
        from backend.engines import tts_providers

        if tts_providers.get(value) is not None:
            return value
    return native_tts_backend()


def tts_plugin_provider():
    """The active plugin TTS provider, or None when Piper / Kokoro is in use."""
    from backend.engines import tts_providers

    return tts_providers.get(tts_backend())


def tts_backends() -> list[dict[str, Any]]:
    """Choices for the Text-to-Speech backend picker: Piper, Kokoro, then every running plugin provider."""
    from backend.engines import tts_providers

    items: list[dict[str, Any]] = [{"id": "piper", "label": "Piper", "plugin": False},
                                   {"id": "kokoro", "label": "Kokoro", "plugin": False}]
    items.extend(provider.public() for provider in tts_providers.all_providers())
    return items


def _tts_value(name: str, backend: str) -> str:
    value = config.get_setting(_tts_key(name, backend), "") or ""
    if name == "binary" and backend == "piper" and Path(value).name.lower().startswith("kokoro"):
        return ""  # a Kokoro path saved by an older release must never be run as Piper
    return value


def get_config(engine: str) -> dict[str, str]:
    if engine == "tts":
        # v1.6.2g: "backend" stays the built-in backend (Piper / Kokoro) whose paths are used;
        # "active_backend" is what TTS calls use (it may be a plugin backend).
        backend = native_tts_backend()
        data = {name: _tts_value(name, backend) for name in TTS_SCOPED_KEYS}
        data["backend"] = backend
        data["active_backend"] = tts_backend()
        data["saved_backend"] = saved_tts_backend() or backend
        for scope in TTS_BACKENDS:
            for name in ("binary", "model"):
                data[f"{scope}_{name}"] = _tts_value(name, scope)
        data["kokoro_voices"] = _tts_value("voices", "kokoro")
        data["kokoro_voice"] = kokoro_voice()
        return data
    data = {name: (config.get_setting(_key(engine, name), "") or "") for name in SETTING_KEYS}
    if engine == "image":
        for name in IMAGE_COMPANION_KEYS:
            data[name] = config.get_setting(_key("image", name), "") or ""
        mode = config.get_setting(_key("image", "model_mode"), "") or "auto"
        data["model_mode"] = mode if mode in IMAGE_MODEL_MODES else "auto"
    return data


def image_sd_config() -> dict[str, str]:
    """v1.5.7: the built-in engine's companions in diffusion-server (``sd_*``) form."""
    cfg = get_config("image")
    return {
        "sd_vae": cfg["vae"], "sd_clip_l": cfg["clip_l"], "sd_clip_g": cfg["clip_g"],
        "sd_t5xxl": cfg["t5xxl"], "sd_llm": cfg["llm"], "sd_model_mode": cfg["model_mode"],
    }


def kokoro_dir() -> Path:
    path = engine_dir("tts") / "kokoro"
    path.mkdir(parents=True, exist_ok=True)
    return path


def kokoro_voice() -> str:
    value = (config.get_setting(_key("tts", "kokoro_voice"), "") or "").strip()
    return value or KOKORO_DEFAULT_VOICE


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
    if patch.get("backend") is not None:
        backend = str(patch["backend"]).strip().lower()
        if engine != "tts":
            raise ValueError("Backend must be piper or kokoro (Text-to-Speech only).")
        if backend in TTS_BACKENDS:
            config.set_setting(_key(engine, "backend"), backend)
            config.set_setting(_key(engine, "native_backend"), backend)
        elif backend.startswith("plugin:"):
            from backend.engines import tts_providers

            if tts_providers.get(backend) is None:
                raise ValueError("That plugin Text-to-Speech backend is not available (enable its plugin first).")
            config.set_setting(_key(engine, "native_backend"), native_tts_backend())
            config.set_setting(_key(engine, "backend"), backend)
        else:
            raise ValueError("Backend must be piper, kokoro or an enabled plugin TTS backend.")
    # Paths and extra args are stored per built-in TTS backend (after any backend switch in this same patch).
    target = native_tts_backend() if engine == "tts" else ""

    def key(name: str) -> str:
        return _tts_key(name, target) if engine == "tts" else _key(engine, name)

    for name in ("binary", "model", "voices"):
        if name in patch and patch[name] is not None:
            config.set_setting(key(name), _clean_path(patch[name]))
    if patch.get("extra_args") is not None:
        extra = str(patch["extra_args"]).strip()
        if not _EXTRA_RE.match(extra):
            raise ValueError("Extra arguments contain unsupported characters.")
        config.set_setting(key("extra_args"), extra)
    if engine == "image":
        for name in IMAGE_COMPANION_KEYS:
            if patch.get(name) is not None:
                config.set_setting(_key("image", name), _clean_path(patch[name]))
        if patch.get("model_mode") is not None:
            mode = str(patch["model_mode"]).strip().lower()
            if mode not in IMAGE_MODEL_MODES:
                raise ValueError("model_mode must be auto, full or diffusion.")
            config.set_setting(_key("image", "model_mode"), mode)
    if engine == "tts":
        for name in ("kokoro_binary", "kokoro_model", "kokoro_voices"):
            if patch.get(name) is not None:
                config.set_setting(_key("tts", name), _clean_path(patch[name]))
        if patch.get("kokoro_voice") is not None:
            voice = str(patch["kokoro_voice"]).strip()
            if not re.fullmatch(r"[a-z]{2}_[a-z0-9]{2,24}", voice):
                raise ValueError("Invalid Kokoro voice id.")
            config.set_setting(_key("tts", "kokoro_voice"), voice)
    return get_config(engine)


def _executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _walk_executables(root: Path, names: tuple[str, ...], *, skip: tuple[str, ...] = ()) -> Path | None:
    """First executable named in ``names`` under ``root`` (sorted), pruning ``skip`` directory names."""
    if not root.is_dir():
        return None
    for name in names:
        hits: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in skip)
            if name in filenames:
                hits.append(Path(dirpath) / name)
        for candidate in sorted(hits):
            if _executable(candidate):
                return candidate
    return None


def find_binary(engine: str) -> Path | None:
    cfg = get_config(engine)
    if engine == "tts":
        backend = cfg["backend"]
        if cfg["binary"]:
            configured = Path(cfg["binary"])
            return configured if _executable(configured) else None
        if backend == "kokoro":
            # Only Anvil-LLM's own kokoro-tts launcher (the CLI contract the runner speaks) — never a
            # same-named binary on PATH, and never Piper's binary.
            return _walk_executables(kokoro_dir() / "bin", BINARY_NAMES["kokoro"])
        local = _walk_executables(engine_dir("tts"), BINARY_NAMES["piper"], skip=("kokoro", "models"))
        if local:
            return local
        found = shutil.which("piper")
        return Path(found) if found else None
    names = BINARY_NAMES["image" if engine == "image" else "stt"]
    if engine == "stt":
        # v1.6.2k: a custom Binary path wins; Anvil's own builds (whisper-cli[.cpu|.cuda]) follow the CPU / GPU switch.
        from backend.engines import stt_device

        if cfg["binary"] and not stt_device.is_managed(cfg["binary"]):
            configured = Path(cfg["binary"])
            return configured if _executable(configured) else None
        picked = stt_device.select_binary()
        if picked:
            return picked
    elif cfg["binary"]:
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


def _first_model(models: Path, suffixes: tuple[str, ...]) -> Path | None:
    if models.is_dir():
        for candidate in sorted(models.rglob("*")):
            if candidate.is_file() and candidate.name.lower().endswith(suffixes):
                return candidate
    return None


def find_model(engine: str) -> Path | None:
    cfg = get_config(engine)
    if cfg["model"]:
        path = Path(cfg["model"])
        return path if path.is_file() else None
    if engine == "tts" and cfg["backend"] == "kokoro":
        path = kokoro_dir() / "models" / KOKORO_MODEL_FILE
        return path if path.is_file() and path.stat().st_size > 0 else None
    return _first_model(engine_dir(engine) / "models", MODEL_SUFFIXES[engine])


def find_voices_file(engine: str = "tts") -> Path | None:
    """Kokoro's ``voices-v1.0.bin`` (configured path, else the one downloaded by the installer)."""
    if engine != "tts":
        return None
    configured = _tts_value("voices", "kokoro")
    if configured:
        path = Path(configured)
        return path if path.is_file() else None
    path = kokoro_dir() / "models" / KOKORO_VOICES_FILE
    return path if path.is_file() and path.stat().st_size > 0 else None


def engine_status(engine: str) -> dict[str, Any]:
    cfg = get_config(engine)
    binary = find_binary(engine)
    model = find_model(engine)
    voices_file = find_voices_file(engine) if engine == "tts" and cfg["backend"] == "kokoro" else None
    ready = bool(binary and model)
    if engine == "tts" and cfg["backend"] == "kokoro":
        ready = bool(binary and model and voices_file)
    if ready:
        message = "Ready"
    elif not binary:
        message = f"Not installed yet — {MANUAL_HELP[engine]}"
    elif engine == "tts" and cfg["backend"] == "kokoro":
        message = "Kokoro runner found — the model or voices file is missing (use Install & Configure to download it)."
    else:
        message = "Binary found — set a model path (or use the download helper)."
    status = {
        "engine": engine,
        "label": ENGINE_LABELS[engine],
        "installed": bool(binary),
        "ready": ready,
        "binary": str(binary) if binary else None,
        "model": str(model) if model else None,
        "config": cfg,
        "message": message,
        "help": MANUAL_HELP[engine],
        "install_dir": str(kokoro_dir() if engine == "tts" and cfg["backend"] == "kokoro" else engine_dir(engine)),
        "can_install_binary": engine in ("image", "tts"),
        "can_download_model": engine in MODEL_DOWNLOADS or engine == "tts",
        "install": dict(_install_state.get(engine) or {"state": "idle"}),
        "addon": _addon_public(engine),
    }
    if engine == "stt":
        from backend.engines import stt_device

        status["stt_device"] = stt_device.public_status()
    if engine == "tts":
        status["backend"] = cfg["backend"]
        status["voices_file"] = str(voices_file) if voices_file else None
        status["native_backend"] = cfg["backend"]
        status["active_backend"] = cfg["active_backend"]
        status["saved_backend"] = cfg["saved_backend"]
        status["backends"] = tts_backends()
        status["plugin_backend"] = False
        status["fallback"] = False
        provider = tts_plugin_provider()
        native_label = "Kokoro" if cfg["backend"] == "kokoro" else "Piper"
        if provider is not None:
            status.update(
                backend=provider.key, plugin_backend=True, plugin_id=provider.owner, backend_label=provider.label,
                ready=True, can_install_binary=False, can_download_model=False,
                message=f"Ready · served by the {provider.label} plugin ({provider.key})",
            )
        elif cfg["saved_backend"].startswith("plugin:"):
            status["fallback"] = True
            status["message"] = (f"The selected plugin backend ({cfg['saved_backend']}) is not running (plugin disabled or "
                                 f"not loaded), so {native_label} is used until it is enabled again. {status['message']}")
    return status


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
RELEASES_PAGE_SIZE = 30
RELEASES_MAX_PAGES = 10

_GLIBC_MISSING_RE = re.compile(
    r"version `GLIBC_[^']+' not found|GLIBC_[\d.]+[^\n]*not found",
    re.IGNORECASE,
)


def pick_engine_asset(
    assets: list[dict[str, Any]],
    engine: str,
    backend: str = "cpu",
    *,
    os_name: str | None = None,
    arch: str | None = None,
    host_ubuntu: tuple[int, int] | None = None,
    host_glibc: tuple[int, int] | None = None,
    check_os_version: bool = True,
) -> dict[str, Any] | None:
    """Pick a prebuilt engine binary that strictly matches this host.

    ``engine`` is kept in the signature for callers; matching is by OS, CPU
    arch, GPU/CPU backend and (on Linux) Ubuntu/glibc compatibility, so a
    CPU-only Ubuntu 24.04 x86_64 host never receives a CUDA, OpenVINO, ROCm,
    ARM64 or Ubuntu-26.04 (GLIBC_2.43) build.
    """
    from backend.updater.platform import detect_host_platform, pick_release_asset

    host = detect_host_platform(backend)
    _ = engine  # reserved for engine-specific tie-breaks
    return pick_release_asset(
        assets,
        os_name=os_name or host["os"],
        arch=arch or host["arch"],
        backend=backend or host["backend"],
        host_ubuntu=host_ubuntu,
        host_glibc=host_glibc,
        check_os_version=check_os_version,
    )


def pick_compatible_release(
    releases: list[dict[str, Any]],
    engine: str,
    backend: str = "cpu",
    *,
    os_name: str | None = None,
    arch: str | None = None,
    host_ubuntu: tuple[int, int] | None = None,
    host_glibc: tuple[int, int] | None = None,
    check_os_version: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return ``(release, asset)`` for the newest release with a compatible asset.

    ``releases`` should be in GitHub's newest-first order (as returned by
    ``GET /repos/.../releases?per_page=30``).
    """
    for release in releases or []:
        asset = pick_engine_asset(
            list(release.get("assets") or []),
            engine,
            backend,
            os_name=os_name,
            arch=arch,
            host_ubuntu=host_ubuntu,
            host_glibc=host_glibc,
            check_os_version=check_os_version,
        )
        if asset:
            return release, asset
    return None, None


def _glibc_incompatibility_text(*chunks: str) -> str | None:
    text = "\n".join(chunk or "" for chunk in chunks)
    if not text:
        return None
    if _GLIBC_MISSING_RE.search(text) or ("GLIBC_" in text and "not found" in text):
        return text.strip()[:400]
    return None


def smoke_check_extracted_binary(engine: str, root: Path) -> Path:
    """Run ``ldd`` and ``--help`` so a too-new glibc binary is rejected immediately."""
    names = BINARY_NAMES["image" if engine == "image" else "stt" if engine == "stt" else get_config("tts")["backend"]]
    binary: Path | None = None
    for name in names:
        for candidate in sorted(root.rglob(name)):
            if _executable(candidate):
                binary = candidate
                break
        if binary:
            break
    if not binary:
        raise ValueError(f"Archive extracted but no {engine} binary ({', '.join(names)}) was found.")
    env = os.environ.copy()
    libdir = str(binary.parent)
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = libdir if not existing else f"{libdir}:{existing}"

    ldd = shutil.which("ldd")
    if ldd:
        try:
            proc = subprocess.run([ldd, str(binary)], capture_output=True, text=True, env=env, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            proc = None
        if proc is not None:
            bad = _glibc_incompatibility_text(proc.stdout, proc.stderr)
            if bad:
                raise ValueError(
                    f"Installed {binary.name} is incompatible with this OS "
                    f"(needs a newer glibc than the host provides). {bad}"
                )

    try:
        proc = subprocess.run([str(binary), "--help"], capture_output=True, text=True, env=env, timeout=20)
    except OSError as exc:
        raise ValueError(f"Could not start {binary.name}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{binary.name} --help timed out.") from exc
    bad = _glibc_incompatibility_text(proc.stdout, proc.stderr)
    if bad:
        raise ValueError(
            f"Installed {binary.name} is incompatible with this OS "
            f"(needs a newer glibc than the host provides). {bad}"
        )
    return binary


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


def _set_install_message(engine: str, message: str) -> None:
    state = _install_state.get(engine)
    if state is not None:
        state["message"] = message


async def _fetch_compatible_release(
    client: httpx.AsyncClient,
    repo: str,
    engine: str,
    backend: str,
    host: dict[str, str],
    *,
    host_ubuntu: tuple[int, int] | None = None,
    host_glibc: tuple[int, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pick a compatible asset from ``/releases/latest``, else scan recent releases."""
    from backend.updater.core import github_base

    base = github_base()
    _set_install_message(engine, "Checking latest release…")
    resp = await client.get(f"{base}/repos/{repo}/releases/latest")
    resp.raise_for_status()
    latest = resp.json() or {}
    kwargs = dict(
        os_name=host["os"],
        arch=host["arch"],
        host_ubuntu=host_ubuntu,
        host_glibc=host_glibc,
    )
    asset = pick_engine_asset(list(latest.get("assets") or []), engine, backend, **kwargs)
    if asset:
        return latest, asset

    tag = latest.get("tag_name") or "latest"
    _set_install_message(
        engine,
        f"Latest {repo} build ({tag}) is not compatible with this OS/glibc; "
        "searching recent releases for a matching binary…",
    )
    scanned = 0
    for page in range(1, RELEASES_MAX_PAGES + 1):
        resp = await client.get(
            f"{base}/repos/{repo}/releases",
            params={"per_page": RELEASES_PAGE_SIZE, "page": page},
        )
        resp.raise_for_status()
        batch = resp.json() or []
        if not isinstance(batch, list) or not batch:
            break
        scanned += len(batch)
        release, asset = pick_compatible_release(batch, engine, backend, **kwargs)
        if asset and release:
            return release, asset
        if len(batch) < RELEASES_PAGE_SIZE:
            break
    raise ValueError(
        f"No {host['os']}/{host['arch']}/{backend} build compatible with this OS/glibc found in "
        f"{repo} (checked {tag} and {scanned} recent releases). {MANUAL_HELP[engine]}"
    )


async def _install_binary(engine: str) -> str:
    from backend.updater.core import resolve_gpu_backend, USER_AGENT
    from backend.updater.platform import detect_host_platform, host_glibc_version, host_ubuntu_version

    if engine == "tts" and get_config("tts")["backend"] == "kokoro":
        from backend.engines import kokoro

        return await kokoro.install_runtime(engine)
    source_key = "image" if engine == "image" else get_config("tts")["backend"]
    source = INSTALL_SOURCES.get(source_key)
    if not source:
        raise ValueError(MANUAL_HELP[engine])
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    try:
        backend = resolve_gpu_backend()
    except Exception:  # noqa: BLE001
        backend = "cpu"
    host = detect_host_platform(backend)
    host_ubuntu = host_ubuntu_version()
    host_glibc = host_glibc_version()
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True, headers=headers) as client:
        release, asset = await _fetch_compatible_release(
            client,
            source["repo"],
            engine,
            host["backend"],
            host,
            host_ubuntu=host_ubuntu,
            host_glibc=host_glibc,
        )
        url = asset.get("browser_download_url") or asset.get("url")
        work = engine_dir(engine)
        archive = work / Path(str(asset.get("name"))).name
        await _download(client, url, archive, engine)
    current = work / "current"
    staged = work / "current.new"
    shutil.rmtree(staged, ignore_errors=True)
    _extract(archive, staged)
    archive.unlink(missing_ok=True)
    try:
        smoke_check_extracted_binary(engine, staged)
    except Exception:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    if current.exists():
        shutil.rmtree(current, ignore_errors=True)
    staged.replace(current)
    return f"Installed {asset.get('name')} ({release.get('tag_name') or 'latest'})"


async def _download_models(engine: str) -> str:
    if engine == "tts" and get_config("tts")["backend"] == "kokoro":
        from backend.engines import kokoro

        await kokoro.download_models(engine)
        return f"Downloaded {KOKORO_MODEL_FILE} and {KOKORO_VOICES_FILE}"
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
    from backend.engines import voices

    for item in items:
        dest = models / item["name"]
        if dest.name.endswith(".onnx.json"):
            voices._sanitize_piper_config(dest)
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
