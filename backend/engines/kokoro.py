"""Kokoro TTS (kokoro-onnx) — self-contained install, runner and voice catalogue (v1.5.4m).

Layout under ``<data>/engines/tts/kokoro/``::

    venv/                       private virtualenv with ``kokoro-onnx`` + ``soundfile`` (CPU only)
    bin/kokoro-tts              POSIX launcher -> venv python -> bin/kokoro_tts.py
    bin/kokoro_tts.py           copy of :mod:`backend.engines.kokoro_cli`
    models/kokoro-v1.0.onnx     ~310 MB   (thewh1teagle/kokoro-onnx release ``model-files-v1.0``)
    models/voices-v1.0.bin      ~27 MB    (all voices; switching voices needs no further download)

``kokoro-onnx`` depends on ``espeakng-loader`` (bundles espeak-ng and its data), ``phonemizer``,
``onnxruntime`` and ``numpy`` — so no system ``espeak-ng`` package is required. ``soundfile`` is not a
dependency of ``kokoro-onnx`` and is installed alongside it (its Linux wheels bundle libsndfile).
Both model URLs were verified with ``curl -fsSLI`` (HTTP 302 -> 200, ungated).
"""

from __future__ import annotations

import asyncio
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

from backend.engines import registry

RELEASE_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
MODEL_URL = f"{RELEASE_BASE}/{registry.KOKORO_MODEL_FILE}"
VOICES_URL = f"{RELEASE_BASE}/{registry.KOKORO_VOICES_FILE}"
MODEL_MIN_BYTES = 100 * 1024 * 1024
VOICES_MIN_BYTES = 5 * 1024 * 1024
PIP_PACKAGES = ("kokoro-onnx", "soundfile")
DEFAULT_VOICE_ID = registry.KOKORO_DEFAULT_VOICE
SUPPORTED_PYTHONS = ("3.13", "3.12", "3.11", "3.10")  # kokoro-onnx requires >=3.10,<3.14

# Official Kokoro v1 voices (voices-v1.0.bin). (id, label, lang, gender, description)
_CATALOG: tuple[tuple[str, str, str, str, str], ...] = (
    ("bf_emma", "UK Female · Emma", "en-gb", "female", "British English, female."),
    ("bf_alice", "UK Female · Alice", "en-gb", "female", "British English, female."),
    ("bf_isabella", "UK Female · Isabella", "en-gb", "female", "British English, female."),
    ("bm_george", "UK Male · George", "en-gb", "male", "British English, male."),
    ("bm_daniel", "UK Male · Daniel", "en-gb", "male", "British English, male."),
    ("bm_lewis", "UK Male · Lewis", "en-gb", "male", "British English, male."),
    ("af_heart", "US Female · Heart", "en-us", "female", "American English, female. Kokoro's default voice."),
    ("af_bella", "US Female · Bella", "en-us", "female", "American English, female."),
    ("af_sarah", "US Female · Sarah", "en-us", "female", "American English, female."),
    ("am_michael", "US Male · Michael", "en-us", "male", "American English, male."),
    ("am_adam", "US Male · Adam", "en-us", "male", "American English, male."),
    ("af_alloy", "US Female · Alloy", "en-us", "female", "American English, female."),
    ("af_aoede", "US Female · Aoede", "en-us", "female", "American English, female."),
    ("af_jessica", "US Female · Jessica", "en-us", "female", "American English, female."),
    ("af_kore", "US Female · Kore", "en-us", "female", "American English, female."),
    ("af_nicole", "US Female · Nicole", "en-us", "female", "American English, female."),
    ("af_nova", "US Female · Nova", "en-us", "female", "American English, female."),
    ("af_river", "US Female · River", "en-us", "female", "American English, female."),
    ("af_sky", "US Female · Sky", "en-us", "female", "American English, female."),
    ("am_echo", "US Male · Echo", "en-us", "male", "American English, male."),
    ("am_eric", "US Male · Eric", "en-us", "male", "American English, male."),
    ("am_fenrir", "US Male · Fenrir", "en-us", "male", "American English, male."),
    ("am_liam", "US Male · Liam", "en-us", "male", "American English, male."),
    ("am_onyx", "US Male · Onyx", "en-us", "male", "American English, male."),
    ("am_puck", "US Male · Puck", "en-us", "male", "American English, male."),
    ("am_santa", "US Male · Santa", "en-us", "male", "American English, male."),
    ("bf_lily", "UK Female · Lily", "en-gb", "female", "British English, female."),
    ("bm_fable", "UK Male · Fable", "en-gb", "male", "British English, male."),
    ("jf_alpha", "Japanese Female · Alpha", "ja", "female", "Japanese, female."),
    ("jf_gongitsune", "Japanese Female · Gongitsune", "ja", "female", "Japanese, female."),
    ("jf_nezumi", "Japanese Female · Nezumi", "ja", "female", "Japanese, female."),
    ("jf_tebukuro", "Japanese Female · Tebukuro", "ja", "female", "Japanese, female."),
    ("jm_kumo", "Japanese Male · Kumo", "ja", "male", "Japanese, male."),
    ("zf_xiaobei", "Chinese Female · Xiaobei", "zh", "female", "Mandarin, female."),
    ("zf_xiaoni", "Chinese Female · Xiaoni", "zh", "female", "Mandarin, female."),
    ("zf_xiaoxiao", "Chinese Female · Xiaoxiao", "zh", "female", "Mandarin, female."),
    ("zf_xiaoyi", "Chinese Female · Xiaoyi", "zh", "female", "Mandarin, female."),
    ("zm_yunjian", "Chinese Male · Yunjian", "zh", "male", "Mandarin, male."),
    ("zm_yunxi", "Chinese Male · Yunxi", "zh", "male", "Mandarin, male."),
    ("zm_yunxia", "Chinese Male · Yunxia", "zh", "male", "Mandarin, male."),
    ("zm_yunyang", "Chinese Male · Yunyang", "zh", "male", "Mandarin, male."),
    ("ef_dora", "Spanish Female · Dora", "es", "female", "Spanish, female."),
    ("em_alex", "Spanish Male · Alex", "es", "male", "Spanish, male."),
    ("em_santa", "Spanish Male · Santa", "es", "male", "Spanish, male."),
    ("ff_siwis", "French Female · Siwis", "fr", "female", "French, female."),
    ("hf_alpha", "Hindi Female · Alpha", "hi", "female", "Hindi, female."),
    ("hf_beta", "Hindi Female · Beta", "hi", "female", "Hindi, female."),
    ("hm_omega", "Hindi Male · Omega", "hi", "male", "Hindi, male."),
    ("hm_psi", "Hindi Male · Psi", "hi", "male", "Hindi, male."),
    ("if_sara", "Italian Female · Sara", "it", "female", "Italian, female."),
    ("im_nicola", "Italian Male · Nicola", "it", "male", "Italian, male."),
    ("pf_dora", "Portuguese Female · Dora", "pt-br", "female", "Brazilian Portuguese, female."),
    ("pm_alex", "Portuguese Male · Alex", "pt-br", "male", "Brazilian Portuguese, male."),
    ("pm_santa", "Portuguese Male · Santa", "pt-br", "male", "Brazilian Portuguese, male."),
)
KOKORO_VOICES: tuple[dict[str, Any], ...] = tuple(
    {
        "id": vid,
        "label": label,
        "locale": lang,
        "lang": lang,
        "gender": gender,
        "quality": "",
        "size_hint": "built in",
        "filename": "",
        "url": "",
        "config_filename": "",
        "config_url": "",
        "default": vid == DEFAULT_VOICE_ID,
        "description": description,
        "backend": "kokoro",
    }
    for vid, label, lang, gender, description in _CATALOG
)
_BY_ID = {item["id"]: item for item in KOKORO_VOICES}
VOICE_ID_PATTERN = r"[a-z]{2}_[a-z0-9]{2,24}"


def catalog_voice(voice_id: str | None) -> dict[str, Any] | None:
    return _BY_ID.get(str(voice_id or "").strip())


def lang_for_voice(voice_id: str) -> str:
    item = catalog_voice(voice_id)
    if item:
        return item["lang"]
    return "en-gb" if str(voice_id).startswith(("bf_", "bm_")) else "en-us"


def installed() -> bool:
    """True when the launcher, model and voices file all exist (so every voice is usable)."""
    return _files_present()


def _files_present() -> bool:
    root = registry.kokoro_dir()
    launcher = root / "bin" / "kokoro-tts"
    model = root / "models" / registry.KOKORO_MODEL_FILE
    voices = root / "models" / registry.KOKORO_VOICES_FILE
    return launcher.is_file() and os.access(launcher, os.X_OK) and model.is_file() and voices.is_file()


def active_voice_id() -> str:
    return registry.kokoro_voice()


def list_voices() -> list[dict[str, Any]]:
    ready = _files_present() or (
        registry.tts_backend() == "kokoro"
        and bool(registry.find_binary("tts") and registry.find_model("tts") and registry.find_voices_file("tts"))
    )
    active = active_voice_id()
    out = []
    for item in KOKORO_VOICES:
        entry = dict(item)
        entry["installed"] = bool(ready)
        entry["active"] = entry["id"] == active
        entry["model_path"] = str(registry.kokoro_dir() / "models" / registry.KOKORO_MODEL_FILE) if ready else None
        entry["local"] = False
        out.append(entry)
    return out


# --------------------------------------------------------------------------------------------
# install
# --------------------------------------------------------------------------------------------
def pick_python() -> str:
    """A Python that kokoro-onnx supports (3.10–3.13): ours if suitable, else one found on PATH."""
    current = f"{sys.version_info.major}.{sys.version_info.minor}"
    if current in SUPPORTED_PYTHONS and sys.executable:
        return sys.executable
    for version in SUPPORTED_PYTHONS:
        found = shutil.which(f"python{version}")
        if found:
            return found
    raise RuntimeError(
        f"Kokoro needs Python 3.10–3.13 (kokoro-onnx does not support {current}). "
        "Install python3.12 (sudo apt install -y python3.12 python3.12-venv) and click Install & Configure again."
    )


def _apt_prefix() -> list[str] | None:
    if not shutil.which("apt-get"):
        return None
    try:
        if os.geteuid() == 0:
            return []
    except AttributeError:
        return None
    return ["sudo", "-n"] if shutil.which("sudo") else None


async def _try_apt_install(packages: list[str]) -> bool:
    from backend.engines import addons

    prefix = _apt_prefix()
    if prefix is None:
        return False
    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    try:
        await addons._proc([*prefix, "apt-get", "update"], timeout=600.0, env=env)
        await addons._proc([*prefix, "apt-get", "install", "-y", *packages], timeout=900.0, env=env)
    except (RuntimeError, OSError, asyncio.TimeoutError):
        return False
    return True


def venv_python(root: Path | None = None) -> Path:
    return (root or registry.kokoro_dir()) / "venv" / "bin" / "python"


LAUNCHER = """#!/bin/sh
# Anvil-LLM Kokoro launcher: runs bin/kokoro_tts.py inside the private kokoro venv.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/../venv/bin/python" "$HERE/kokoro_tts.py" "$@"
"""


def write_runner(root: Path | None = None) -> Path:
    """Write ``bin/kokoro-tts`` (+ ``kokoro_tts.py``) and return the launcher path."""
    from backend.engines import kokoro_cli

    root = root or registry.kokoro_dir()
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "kokoro_tts.py"
    script.write_text(Path(kokoro_cli.__file__).read_text(encoding="utf-8"), encoding="utf-8")
    launcher = bin_dir / "kokoro-tts"
    launcher.write_text(LAUNCHER, encoding="utf-8")
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return launcher


async def install_runtime(engine: str = "tts") -> str:
    """Create the private venv, ``pip install kokoro-onnx soundfile`` and write the CLI launcher."""
    from backend.engines import addons

    root = registry.kokoro_dir()
    py = pick_python()
    venv = root / "venv"
    env = {**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1"}
    vpy = venv_python(root)
    if not vpy.exists():
        shutil.rmtree(venv, ignore_errors=True)
        registry._set_install_message(engine, "Creating the Kokoro Python environment…")
        try:
            await addons._proc([py, "-m", "venv", str(venv)], timeout=300.0)
        except RuntimeError:
            shutil.rmtree(venv, ignore_errors=True)
            registry._set_install_message(engine, "Installing python3-venv…")
            if not await _try_apt_install(["python3-venv"]):
                raise RuntimeError("Could not create a Python venv. Install it (sudo apt install -y python3-venv) and click Install & Configure again.")
            await addons._proc([py, "-m", "venv", str(venv)], timeout=300.0)
    registry._install_state.get(engine, {})["progress"] = 10.0
    registry._set_install_message(engine, "Installing kokoro-onnx and soundfile (pip)…")
    await addons._proc([str(vpy), "-m", "pip", "install", "--upgrade", *PIP_PACKAGES], cwd=root, timeout=1800.0, env=env)
    registry._install_state.get(engine, {})["progress"] = 60.0
    registry._set_install_message(engine, "Verifying kokoro-onnx…")
    await addons._proc([str(vpy), "-c", "import kokoro_onnx, soundfile, espeakng_loader"], cwd=root, timeout=120.0, env=env)
    launcher = write_runner(root)
    registry._install_state.get(engine, {})["progress"] = 100.0
    return f"Installed Kokoro runner ({launcher.name}) in {venv}"


async def download_models(engine: str = "tts") -> list[Path]:
    models = registry.kokoro_dir() / "models"
    models.mkdir(parents=True, exist_ok=True)
    items = (
        (registry.KOKORO_MODEL_FILE, MODEL_URL, "310 MB", MODEL_MIN_BYTES),
        (registry.KOKORO_VOICES_FILE, VOICES_URL, "27 MB", VOICES_MIN_BYTES),
    )
    out: list[Path] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=True) as client:
        for index, (name, url, size, minimum) in enumerate(items, start=1):
            dest = models / name
            out.append(dest)
            if dest.is_file() and dest.stat().st_size >= minimum:
                continue
            registry._set_install_message(engine, f"Downloading {name} ({index}/{len(items)}, {size})…")
            await registry._download(client, url, dest, engine)
            if dest.stat().st_size < minimum:
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"{name} downloaded incompletely — try again.")
    return out


async def smoke_test(engine: str = "tts") -> None:
    """Synthesise a short phrase with the installed runner so a broken install fails loudly."""
    from backend.engines import addons

    root = registry.kokoro_dir()
    launcher = root / "bin" / "kokoro-tts"
    model = root / "models" / registry.KOKORO_MODEL_FILE
    voices = root / "models" / registry.KOKORO_VOICES_FILE
    registry._set_install_message(engine, "Testing Kokoro…")
    with tempfile.TemporaryDirectory(prefix="anvil-kokoro-") as tmp:
        out = Path(tmp) / "smoke.wav"
        await addons._proc(
            [str(launcher), "--model", str(model), "--voices", str(voices), "--voice", DEFAULT_VOICE_ID,
             "--text", "Kokoro is ready.", "--output", str(out)],
            cwd=root, timeout=300.0,
        )
        if not out.is_file() or out.stat().st_size < 1000:
            raise RuntimeError("Kokoro test synthesis produced no audio.")
