"""v1.5.3a: add-on descriptors + per-engine "Install & Configure" jobs.

Each optional engine is described by an :class:`Addon` descriptor (id, metadata, how its
binary is obtained, which starter assets it downloads and how it configures itself). The
Settings → Engines card renders one **Install & Configure** button per add-on — never an
"install all" — which is the groundwork for a future Add-ons Marketplace: new add-ons only
need a new descriptor in :data:`ADDONS`.

A job runs in the background: 1) binary (GitHub release asset or, for whisper.cpp, a
CMake source build), 2) starter model/voice, 3) auto-configure → Ready. Progress is
exposed through ``engine_status()["install"]`` (state, step, steps, progress, message).
"""

from __future__ import annotations

import asyncio
import os
import shutil
import stat
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from backend.engines import registry

BUILD_TIMEOUT = 3600.0


@dataclass(frozen=True)
class StarterAsset:
    name: str
    url: str
    size_hint: str = ""
    role: str = "model"  # model | voices | sidecar


@dataclass(frozen=True)
class Addon:
    addon_id: str
    engine: str
    name: str
    description: str
    homepage: str
    license: str
    binary: str  # "release" (GitHub release asset) | "source-cmake"
    repo: str
    starter_assets: tuple[StarterAsset, ...] = ()
    backend: str | None = None  # tts backend this add-on configures
    requires: tuple[str, ...] = ()
    configure: str = "default"
    tags: tuple[str, ...] = field(default_factory=tuple)

    def public(self) -> dict[str, Any]:
        data = asdict(self)
        data["starter_assets"] = [asdict(item) for item in self.starter_assets]
        return data


ADDONS: dict[str, Addon] = {
    "stable-diffusion.cpp": Addon(
        addon_id="stable-diffusion.cpp",
        engine="image",
        name="stable-diffusion.cpp",
        description="Image generation (SD 1.5 / SDXL / FLUX) behind /v1/images/generations.",
        homepage="https://github.com/leejet/stable-diffusion.cpp",
        license="MIT",
        binary="release",
        repo="leejet/stable-diffusion.cpp",
        starter_assets=(
            StarterAsset(
                name="stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
                url="https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF/resolve/main/stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
                size_hint="1.6 GB",
            ),
        ),
        tags=("image", "gguf"),
    ),
    "whisper.cpp": Addon(
        addon_id="whisper.cpp",
        engine="stt",
        name="whisper.cpp",
        description="Speech-to-text behind /v1/audio/transcriptions (built from source with CMake).",
        homepage="https://github.com/ggml-org/whisper.cpp",
        license="MIT",
        binary="source-cmake",
        repo="ggml-org/whisper.cpp",
        starter_assets=(
            StarterAsset(
                name="ggml-base.en.bin",
                url="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
                size_hint="148 MB",
            ),
        ),
        requires=("git", "cmake", "c++"),
        tags=("audio", "stt"),
    ),
    "piper": Addon(
        addon_id="piper",
        engine="tts",
        name="Piper",
        description="Fast local text-to-speech behind /v1/audio/speech (en_US-lessac voice).",
        homepage="https://github.com/rhasspy/piper",
        license="MIT",
        binary="release",
        repo="rhasspy/piper",
        starter_assets=(
            StarterAsset(
                name="en_US-lessac-medium.onnx",
                url="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
                size_hint="63 MB",
            ),
            StarterAsset(
                name="en_US-lessac-medium.onnx.json",
                url="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
                role="sidecar",
            ),
        ),
        backend="piper",
        tags=("audio", "tts"),
    ),
}

ENGINE_ADDON = {"image": "stable-diffusion.cpp", "stt": "whisper.cpp", "tts": "piper"}


def addon_for(engine: str) -> Addon | None:
    key = ENGINE_ADDON.get(engine)
    return ADDONS.get(key) if key else None


def catalog() -> list[dict[str, Any]]:
    return [addon.public() for addon in ADDONS.values()]


# --------------------------------------------------------------------------------------------
# job steps
# --------------------------------------------------------------------------------------------
def _state(engine: str) -> dict[str, Any]:
    return registry._install_state.setdefault(engine, {})


def _set(engine: str, **fields: Any) -> None:
    _state(engine).update(fields)


async def _proc(argv: list[str], *, cwd: Path | None = None, timeout: float = BUILD_TIMEOUT, env: dict[str, str] | None = None) -> str:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd) if cwd else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError(f"{Path(argv[0]).name} timed out")
    except asyncio.CancelledError:
        proc.kill()
        raise
    text = (out or b"").decode("utf-8", "replace")
    if proc.returncode != 0:
        tail = " | ".join(line.strip() for line in text.strip().splitlines()[-4:])
        raise RuntimeError(f"{Path(argv[0]).name} failed (exit {proc.returncode}): {tail[:300]}")
    return text


def missing_build_tools() -> list[str]:
    missing = []
    if not shutil.which("git"):
        missing.append("git")
    if not shutil.which("cmake"):
        missing.append("cmake")
    if not (shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")):
        missing.append("a C++ compiler (g++)")
    return missing


async def _latest_tag(repo: str) -> str | None:
    from backend.updater.core import USER_AGENT, github_base

    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}) as client:
            resp = await client.get(f"{github_base()}/repos/{repo}/releases/latest")
            if resp.status_code == 200:
                tag = str((resp.json() or {}).get("tag_name") or "")
                if tag and all(ch.isalnum() or ch in "._-" for ch in tag) and len(tag) <= 64:
                    return tag
    except httpx.HTTPError:
        return None
    return None


async def build_whisper(engine: str = "stt") -> str:
    """Shallow-clone whisper.cpp at the latest release tag and build ``whisper-cli``."""
    missing = missing_build_tools()
    if missing:
        raise RuntimeError(
            "whisper.cpp is built from source but this host is missing " + ", ".join(missing)
            + ". Install them (sudo apt install -y git cmake build-essential) and click Install & Configure again."
        )
    addon = ADDONS["whisper.cpp"]
    work = registry.engine_dir(engine)
    src = work / "src"
    shutil.rmtree(src, ignore_errors=True)
    tag = await _latest_tag(addon.repo)
    clone = ["git", "clone", "--depth", "1"]
    if tag:
        clone += ["--branch", tag]
    clone += [f"https://github.com/{addon.repo}.git", str(src)]
    _set(engine, message=f"Cloning whisper.cpp {tag or 'master'}…", progress=5.0)
    await _proc(clone, timeout=600.0)
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF", "-DWHISPER_BUILD_TESTS=OFF", "-DWHISPER_BUILD_SERVER=OFF"]
    try:
        from backend.updater.core import resolve_gpu_backend

        gpu = resolve_gpu_backend()
    except Exception:  # noqa: BLE001
        gpu = "cpu"
    if gpu == "cuda" and shutil.which("nvcc"):
        flags.append("-DGGML_CUDA=ON")
    elif gpu == "vulkan" and shutil.which("glslc"):
        flags.append("-DGGML_VULKAN=ON")
    _set(engine, message="Configuring whisper.cpp (cmake)…", progress=15.0)
    await _proc(["cmake", "-S", str(src), "-B", str(src / "build"), *flags], timeout=600.0)
    jobs = str(max(1, min(os.cpu_count() or 2, 16)))
    _set(engine, message=f"Compiling whisper-cli ({jobs} jobs)…", progress=30.0)
    await _proc(["cmake", "--build", str(src / "build"), "--config", "Release", "-j", jobs, "--target", "whisper-cli"])
    built = next((p for p in (src / "build").rglob("whisper-cli") if p.is_file()), None)
    if not built:
        raise RuntimeError("whisper.cpp build finished but whisper-cli was not produced.")
    current = work / "current" / "bin"
    shutil.rmtree(work / "current", ignore_errors=True)
    current.mkdir(parents=True)
    target = current / "whisper-cli"
    shutil.copy2(built, target)
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    shutil.rmtree(src, ignore_errors=True)
    return f"Built whisper-cli from {addon.repo} {tag or 'master'}"


async def download_assets(addon: Addon) -> list[Path]:
    engine = addon.engine
    models = registry.engine_dir(engine) / "models"
    models.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=True) as client:
        for index, asset in enumerate(addon.starter_assets, start=1):
            dest = models / Path(asset.name).name
            out.append(dest)
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            _set(engine, message=f"Downloading {asset.name} ({index}/{len(addon.starter_assets)}{', ' + asset.size_hint if asset.size_hint else ''})…")
            await registry._download(client, asset.url, dest, engine)
    return out


def configure(addon: Addon, assets: list[Path]) -> dict[str, Any]:
    engine = addon.engine
    patch: dict[str, Any] = {}
    if addon.backend:
        patch["backend"] = addon.backend
    binary = registry.find_binary(engine) if not addon.backend else None
    if addon.backend:
        registry.set_config(engine, {"backend": addon.backend})
        binary = registry.find_binary(engine)
    if binary:
        patch["binary"] = str(binary)
    model = next((p for p, a in zip(assets, addon.starter_assets) if a.role == "model"), None)
    if model and model.is_file():
        patch["model"] = str(model)
    registry.set_config(engine, patch)
    return registry.engine_status(engine)


StepFn = Callable[[], Awaitable[str]]


async def run_install_configure(engine: str) -> None:
    addon = addon_for(engine)
    state = _state(engine)
    state.clear()
    state.update(state="running", action="install-configure", addon=addon.addon_id if addon else None, step="binary", steps=["binary", "model", "configure"],
                 progress=0.0, message="Starting…", started=time.time())
    try:
        if addon is None:
            raise RuntimeError("No add-on is registered for this engine.")
        if addon.backend:
            registry.set_config(engine, {"backend": addon.backend})
        if registry.find_binary(engine):
            _set(engine, message="Binary already installed.")
        elif addon.binary == "source-cmake":
            msg = await build_whisper(engine)
            _set(engine, message=msg)
        else:
            msg = await registry._install_binary(engine)
            _set(engine, message=msg)
        if not registry.find_binary(engine):
            raise RuntimeError("The binary was installed but could not be found or is not executable.")
        _set(engine, step="model", progress=0.0)
        assets = await download_assets(addon)
        _set(engine, step="configure", progress=100.0, message="Configuring…")
        status = configure(addon, assets)
        if not status["ready"]:
            raise RuntimeError(status["message"])
        _set(engine, state="done", step="ready", progress=100.0, message=f"{addon.name} is ready.", finished=time.time())
        try:
            from backend.runner.manager import append_log

            append_log("INFO", "engines", addon.name, f"Add-on {addon.addon_id} installed & configured (binary {status['binary']}, model {status['model']})")
        except Exception:  # noqa: BLE001
            pass
    except asyncio.CancelledError:
        _set(engine, state="error", message="Cancelled")
        raise
    except Exception as exc:  # noqa: BLE001
        _set(engine, state="error", message=str(exc)[:400], finished=time.time())


def start_install_configure(engine: str) -> dict[str, Any]:
    if engine not in registry.ENGINES:
        raise ValueError("Unknown engine.")
    if addon_for(engine) is None:
        raise ValueError("No add-on is registered for this engine.")
    task = registry._install_tasks.get(engine)
    if task and not task.done():
        return registry.engine_status(engine)
    registry._install_state[engine] = {"state": "running", "action": "install-configure", "step": "binary", "steps": ["binary", "model", "configure"], "progress": 0.0, "message": "Starting…"}
    registry._install_tasks[engine] = asyncio.create_task(run_install_configure(engine))
    return registry.engine_status(engine)
