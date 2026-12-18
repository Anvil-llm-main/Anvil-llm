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
    binary: str  # "release" (GitHub release asset) | "source-cmake" | "venv-pip" (private venv)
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
                url="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
                size_hint="63 MB",
            ),
            StarterAsset(
                name="en_US-lessac-medium.onnx.json",
                url="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
                role="sidecar",
            ),
        ),
        backend="piper",
        tags=("audio", "tts"),
    ),
    "kokoro": Addon(
        addon_id="kokoro",
        engine="tts",
        name="Kokoro",
        description="High-quality local text-to-speech (kokoro-onnx, CPU) behind /v1/audio/speech with UK and US English voices.",
        homepage="https://github.com/thewh1teagle/kokoro-onnx",
        license="MIT",
        binary="venv-pip",
        repo="thewh1teagle/kokoro-onnx",
        starter_assets=(
            StarterAsset(
                name="kokoro-v1.0.onnx",
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
                size_hint="310 MB",
            ),
            StarterAsset(
                name="voices-v1.0.bin",
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
                size_hint="27 MB",
                role="voices",
            ),
        ),
        backend="kokoro",
        tags=("audio", "tts"),
    ),
}

ENGINE_ADDON = {"image": "stable-diffusion.cpp", "stt": "whisper.cpp", "tts": "piper"}

DEFAULT_IMAGE_PRESET = "standard"


@dataclass(frozen=True)
class ImageModelPreset:
    """Curated starter checkpoint for Image Generation (stable-diffusion.cpp)."""

    id: str
    label: str
    category: str  # standard | unfiltered | none
    description: str
    size_hint: str = ""
    filename: str = ""
    url: str = ""

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "category": self.category,
            "description": self.description,
            "size_hint": self.size_hint,
            "filename": self.filename,
            "url": self.url,
        }

    def as_asset(self) -> StarterAsset | None:
        if self.category == "none" or not self.filename or not self.url:
            return None
        return StarterAsset(name=self.filename, url=self.url, size_hint=self.size_hint, role="model")


IMAGE_MODEL_PRESETS: dict[str, ImageModelPreset] = {
    "standard": ImageModelPreset(
        id="standard",
        label="Standard · Stable Diffusion v1.5 (Q4_0 GGUF)",
        category="standard",
        description="Lightweight starter model. Fast on CPU and low-VRAM boxes. Single-file GGUF, no extra VAE or CLIP required.",
        size_hint="1.6 GB",
        filename="stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
        url="https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF/resolve/main/stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
    ),
    "realistic-vision": ImageModelPreset(
        id="realistic-vision",
        label="Realistic Vision V6.0 B1 (Q8_0 GGUF)",
        category="unfiltered",
        description="Unfiltered photorealistic SD 1.5 checkpoint with HyperVAE baked in. Great on CPU and low-VRAM. Single-file GGUF converted for stable-diffusion.cpp.",
        size_hint="1.8 GB",
        filename="realisticVisionV60B1_v51HyperVAE-Q8_0.gguf",
        url="https://huggingface.co/second-state/Realistic_Vision_V6.0_B1-GGUF/resolve/main/realisticVisionV60B1_v51HyperVAE-Q8_0.gguf",
    ),
    "deliberate": ImageModelPreset(
        id="deliberate",
        label="Deliberate v3 (FP16 safetensors)",
        category="unfiltered",
        description="Unfiltered general-purpose SD 1.5 checkpoint. Strong prompt following; works as a single-file -m model with no extra encoders.",
        size_hint="2.1 GB",
        filename="Deliberate_v3.safetensors",
        url="https://huggingface.co/XpucT/Deliberate/resolve/main/Deliberate_v3.safetensors",
    ),
    "realvisxl": ImageModelPreset(
        id="realvisxl",
        label="RealVisXL V4.0 (SDXL safetensors)",
        category="unfiltered",
        description="Unfiltered photorealistic SDXL checkpoint. Single-file, no extra VAE or CLIP required. Best for GPU or 16 GB+ RAM.",
        size_hint="6.5 GB",
        filename="RealVisXL_V4.0.safetensors",
        url="https://huggingface.co/SG161222/RealVisXL_V4.0/resolve/main/RealVisXL_V4.0.safetensors",
    ),
    "none": ImageModelPreset(
        id="none",
        label="Binary only (use my own model)",
        category="none",
        description="Install stable-diffusion.cpp only. Point Model path at your own .safetensors or .gguf in local storage or /mnt/models.",
    ),
}


def image_model_presets() -> list[dict[str, Any]]:
    return [preset.public() for preset in IMAGE_MODEL_PRESETS.values()]


def resolve_image_preset(preset_id: str | None) -> ImageModelPreset:
    key = (preset_id or DEFAULT_IMAGE_PRESET).strip() or DEFAULT_IMAGE_PRESET
    preset = IMAGE_MODEL_PRESETS.get(key)
    if preset is None:
        raise ValueError(f"Unknown image model preset '{key}'.")
    return preset


def addon_for(engine: str) -> Addon | None:
    key = ENGINE_ADDON.get(engine)
    if engine == "tts" and registry.tts_backend() == "kokoro":
        key = "kokoro"  # the TTS card follows the selected backend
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


BUILD_TOOL_PACKAGES = ("git", "cmake", "build-essential")
MANUAL_BUILD_TOOLS_HINT = "sudo apt install -y git cmake build-essential"


def _apt_build_tool_commands() -> list[list[str]] | None:
    """Return apt-get update + install argv lists, or None if auto-install is unavailable."""
    if not shutil.which("apt-get"):
        return None
    try:
        is_root = os.geteuid() == 0
    except AttributeError:
        return None
    if is_root:
        prefix: list[str] = []
    else:
        if not shutil.which("sudo"):
            return None
        prefix = ["sudo", "-n"]
    return [
        [*prefix, "apt-get", "update"],
        [*prefix, "apt-get", "install", "-y", *BUILD_TOOL_PACKAGES],
    ]


async def try_install_build_tools() -> bool:
    """Best-effort install of git, cmake and build-essential via apt-get.

    Uses ``apt-get`` directly when running as root, otherwise ``sudo -n``.
    Returns True only if the tools are present afterwards.
    """
    if not missing_build_tools():
        return True
    commands = _apt_build_tool_commands()
    if not commands:
        return False
    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    try:
        for argv in commands:
            await _proc(argv, timeout=600.0, env=env)
    except (RuntimeError, OSError, asyncio.TimeoutError):
        return False
    return not missing_build_tools()


async def ensure_build_tools(engine: str | None = None) -> None:
    """Install missing build tools automatically; raise a clear error if that fails."""
    missing = missing_build_tools()
    if not missing:
        return
    if engine:
        _set(engine, message="Installing build tools (cmake, build-essential)…")
    await try_install_build_tools()
    missing = missing_build_tools()
    if missing:
        raise RuntimeError(
            "whisper.cpp is built from source but this host is missing " + ", ".join(missing)
            + f". Install them ({MANUAL_BUILD_TOOLS_HINT}) and click Install & Configure again."
        )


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


async def build_whisper(engine: str = "stt", device: str = "cpu") -> str:
    """Shallow-clone whisper.cpp at the latest release tag and build whisper-cli for the given device.

    v1.6.2k: the result is written to bin/whisper-cli.<cpu|cuda> next to any other build (a hand-built
    whisper-cli.cuda is never deleted unless it is the one being rebuilt).
    """
    from backend.engines import stt_device

    nvcc = None
    index = stt_device.gpu_index()
    if device == "cuda":
        nvcc = stt_device.find_nvcc()
        if not nvcc:
            raise stt_device.CudaToolkitMissing(stt_device.NVCC_MISSING_MESSAGE)
    await ensure_build_tools(engine)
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
    try:
        from backend.updater.core import resolve_gpu_backend

        gpu = resolve_gpu_backend()
    except Exception:  # noqa: BLE001
        gpu = "cpu"
    arch = stt_device.compute_arch(index) if device == "cuda" else "native"
    flags = stt_device.cmake_flags(device, arch=arch, nvcc=nvcc, gpu_backend=gpu, glslc=bool(shutil.which("glslc")))
    env = None
    if nvcc:
        env = {**os.environ, "PATH": f"{Path(nvcc).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    label = f"CUDA (arch {arch})" if device == "cuda" else "CPU"
    _set(engine, message=f"Configuring whisper.cpp {label} build (cmake)…", progress=15.0)
    await _proc(["cmake", "-S", str(src), "-B", str(src / "build"), *flags], timeout=600.0, env=env)
    jobs = str(max(1, min(os.cpu_count() or 2, 16)))
    _set(engine, message=f"Compiling whisper-cli {label} ({jobs} jobs)…", progress=30.0)
    await _proc(["cmake", "--build", str(src / "build"), "--config", "Release", "-j", jobs, "--target", "whisper-cli"], env=env)
    built = next((p for p in (src / "build").rglob("whisper-cli") if p.is_file()), None)
    if not built:
        raise RuntimeError("whisper.cpp build finished but whisper-cli was not produced.")
    current = stt_device.bin_dir()
    current.mkdir(parents=True, exist_ok=True)
    targets = [stt_device.variant_path(device)]
    plain = current / stt_device.PLAIN
    if device == "cpu" and (not plain.exists() or not stt_device.cuda_linked(plain)):
        targets.append(plain)  # keep the legacy name working for older versions
    for target in targets:
        tmp = target.with_name(f".{target.name}.tmp")
        shutil.copy2(built, tmp)
        tmp.chmod(tmp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        os.replace(tmp, target)
    shutil.rmtree(src, ignore_errors=True)
    return f"Built whisper-cli ({label}) from {addon.repo} {tag or 'master'}"


async def build_image(device: str = "cpu") -> str:
    """Build stable-diffusion.cpp (sd-cli) from source. CUDA when ``device`` is cuda and nvcc exists."""
    from backend.engines import image_device
    from backend.engines import stt_device

    device = "cuda" if str(device).lower() == "cuda" else "cpu"
    nvcc = None
    if device == "cuda":
        nvcc = stt_device.find_nvcc()
        if not nvcc:
            raise stt_device.CudaToolkitMissing(stt_device.NVCC_MISSING_MESSAGE)
    await ensure_build_tools("image")
    work = registry.engine_dir("image")
    src = work / "src"
    shutil.rmtree(src, ignore_errors=True)
    tag = await _latest_tag("leejet/stable-diffusion.cpp")
    clone = ["git", "clone", "--depth", "1"]
    if tag:
        clone += ["--branch", tag]
    clone += ["https://github.com/leejet/stable-diffusion.cpp.git", str(src)]
    _set("image", message=f"Cloning stable-diffusion.cpp {tag or 'master'}…", progress=5.0)
    await _proc(clone, timeout=600.0)
    flags = image_device.cmake_flags(device)
    env = None
    if nvcc:
        env = {**os.environ, "PATH": f"{Path(nvcc).parent}{os.pathsep}{os.environ.get('PATH', '')}", "CUDACXX": nvcc}
    label = "CUDA" if device == "cuda" else "CPU"
    _set("image", message=f"Configuring stable-diffusion.cpp {label} build (cmake)…", progress=15.0)
    await _proc(["cmake", "-S", str(src), "-B", str(src / "build"), *flags], timeout=600.0, env=env)
    jobs = str(max(1, min(os.cpu_count() or 2, 16)))
    _set("image", message=f"Compiling sd-cli {label} ({jobs} jobs)…", progress=30.0)
    await _proc(["cmake", "--build", str(src / "build"), "--config", "Release", "-j", jobs], timeout=3600.0, env=env)
    names = {"sd-cli", "sd", "stable-diffusion", "sd-cli.exe", "sd.exe"}
    built = next((p for p in (src / "build").rglob("*") if p.is_file() and p.name.lower() in names and os.access(p, os.X_OK)), None)
    if built is None:
        built = next((p for p in (src / "build").rglob("*") if p.is_file() and p.name.lower() in names), None)
    if not built:
        shutil.rmtree(src, ignore_errors=True)
        raise RuntimeError("stable-diffusion.cpp build finished but sd-cli was not produced.")
    dest_dir = image_device.bin_dir()
    target = dest_dir / f"{image_device.PLAIN}.{device}"
    tmp = target.with_name(f".{target.name}.tmp")
    shutil.copy2(built, tmp)
    tmp.chmod(tmp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    os.replace(tmp, target)
    plain = dest_dir / image_device.PLAIN
    if device == "cpu" and not plain.exists():
        shutil.copy2(target, plain)
        plain.chmod(plain.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    for lib in built.parent.glob("*.so*"):
        shutil.copy2(lib, dest_dir / lib.name)
    shutil.rmtree(src, ignore_errors=True)
    image_device.set_notice("")
    return f"Built sd-cli ({label}) from leejet/stable-diffusion.cpp {tag or 'master'}"


async def maybe_build_image_cuda() -> str:
    """Build the CUDA image binary when nvcc is present. A missing toolkit is a quiet no-op."""
    from backend.engines import image_device
    from backend.engines.stt_device import find_nvcc

    if image_device.variants().get("cuda"):
        return ""
    if not find_nvcc():
        return ""
    try:
        return await build_image("cuda")
    except Exception as exc:  # noqa: BLE001
        image_device.set_notice(f"CUDA build was not used ({exc}). The release binary stays in place.")
        return image_device.notice()


def start_image_cuda_build() -> None:
    """Background CUDA build used by the image device switch."""
    registry._install_state["image"] = {
        "state": "running", "action": "image-cuda", "step": "binary", "steps": ["binary"], "progress": 0.0,
        "message": "Building stable-diffusion.cpp with CUDA…", "started": time.time(),
    }

    async def _run() -> None:
        try:
            msg = await build_image("cuda")
            _set("image", state="done", progress=100.0, message=msg, finished=time.time())
        except Exception as exc:  # noqa: BLE001
            from backend.engines import image_device

            image_device.set_notice(str(exc)[:400])
            if image_device.saved_device() == "cuda" and not image_device.variants().get("cuda"):
                image_device.save_device("cpu")
            _set("image", state="error", message=str(exc)[:400], finished=time.time())

    registry._install_tasks["image"] = asyncio.create_task(_run())


async def ensure_stt_build(engine: str = "stt", device: str | None = None, *, force: bool = False, strict: bool = False) -> str:
    """Build the whisper.cpp variant for the device when it is missing (or always with force)."""
    from backend.engines import stt_device

    custom = stt_device.custom_binary()
    if custom is not None:
        return f"Using your custom STT binary ({custom}); not rebuilding."
    want = device or stt_device.effective_device()
    if not force and stt_device.missing_build(want, strict=strict) is None:
        return "Binary already installed."
    return await build_whisper(engine, want)


async def _run_stt_build(device: str, force: bool) -> None:
    from backend.engines import stt_device

    try:
        msg = await ensure_stt_build("stt", device, force=force, strict=True)
        _set("stt", state="done", progress=100.0, message=msg, finished=time.time())
        if device == "cuda":
            stt_device.set_notice("")
    except asyncio.CancelledError:
        _set("stt", state="error", message="Cancelled")
        raise
    except Exception as exc:  # noqa: BLE001
        text = str(exc)[:400]
        if device == "cuda" and stt_device.saved_device() == "cuda":
            stt_device.save_device("cpu")
            text = f"{text} Staying on CPU."
            stt_device.set_notice(text)
        _set("stt", state="error", message=text, finished=time.time())


def _start_stt_build(device: str, force: bool) -> None:
    registry._install_state["stt"] = {
        "state": "running", "action": "stt-build", "step": "binary", "steps": ["binary"], "progress": 0.0,
        "message": f"Starting {'GPU (CUDA)' if device == 'cuda' else 'CPU'} build…", "started": time.time(),
    }
    registry._install_tasks["stt"] = asyncio.create_task(_run_stt_build(device, force))


def _stt_busy() -> bool:
    task = registry._install_tasks.get("stt")
    return bool(task and not task.done())


def switch_stt_device(device: str, gpu_index: int | None = None) -> dict[str, Any]:
    """Save the CPU / GPU choice; builds the missing variant in the background. Raises ValueError with a clear message."""
    from backend.engines import stt_device

    device = str(device or "").strip().lower()
    if device not in stt_device.DEVICES:
        raise ValueError("Device must be cpu or cuda.")
    index = stt_device.validate_gpu_index(gpu_index) if gpu_index is not None else None
    custom = stt_device.custom_binary() is not None
    needs = None if custom else stt_device.missing_build(device, strict=True)
    if device == "cuda":
        if not stt_device.cuda_available():
            raise ValueError("No NVIDIA GPU was detected, so Speech-to-Text can only run on the CPU.")
        if needs and not stt_device.find_nvcc():
            raise ValueError(stt_device.NVCC_MISSING_MESSAGE)
    if needs and _stt_busy():
        raise ValueError("A Speech-to-Text install or build is already running. Wait for it to finish.")
    stt_device.save_device(device, index)
    stt_device.set_notice("")
    if needs:
        _start_stt_build(needs, False)
    return registry.engine_status("stt")


def rebuild_stt(device: str | None = None) -> dict[str, Any]:
    """Force a rebuild of the selected (or given) build in the background."""
    from backend.engines import stt_device

    custom = stt_device.custom_binary()
    if custom is not None:
        raise ValueError(f"A custom STT binary is set ({custom}); clear the Binary path to let Anvil build it.")
    want = (device or stt_device.effective_device()).lower()
    if want not in stt_device.DEVICES:
        raise ValueError("Device must be cpu or cuda.")
    if want == "cuda":
        if not stt_device.cuda_available():
            raise ValueError("No NVIDIA GPU was detected, so there is no GPU build to make.")
        if not stt_device.find_nvcc():
            raise ValueError(stt_device.NVCC_MISSING_MESSAGE)
    if _stt_busy():
        raise ValueError("A Speech-to-Text install or build is already running. Wait for it to finish.")
    _start_stt_build(want, True)
    return registry.engine_status("stt")


async def download_assets(addon: Addon, assets: tuple[StarterAsset, ...] | None = None) -> list[Path]:
    engine = addon.engine
    items = assets if assets is not None else addon.starter_assets
    if addon.addon_id == "kokoro":
        from backend.engines import kokoro

        return await kokoro.download_models(engine)
    models = registry.engine_dir(engine) / "models"
    models.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=True) as client:
        for index, asset in enumerate(items, start=1):
            dest = models / Path(asset.name).name
            out.append(dest)
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            _set(engine, message=f"Downloading {asset.name} ({index}/{len(items)}{', ' + asset.size_hint if asset.size_hint else ''})…")
            await registry._download(client, asset.url, dest, engine)
    from backend.engines import voices

    for dest in out:
        if dest.name.endswith(".onnx.json"):
            voices._sanitize_piper_config(dest)
    return out


def stt_device_is_managed(path: Path) -> bool:
    from backend.engines import stt_device

    return stt_device.is_managed(path)


def configure(addon: Addon, assets: list[Path]) -> dict[str, Any]:
    engine = addon.engine
    patch: dict[str, Any] = {}
    if addon.backend:
        patch["backend"] = addon.backend
    binary = registry.find_binary(engine) if not addon.backend else None
    if addon.backend:
        registry.set_config(engine, {"backend": addon.backend})
        binary = registry.find_binary(engine)
    if binary and not (engine == "stt" and stt_device_is_managed(binary)):
        patch["binary"] = str(binary)  # v1.6.2k: Anvil's own STT builds follow the CPU / GPU switch, so they are not pinned
    model = next((p for p, a in zip(assets, addon.starter_assets) if a.role == "model"), None)
    if model and model.is_file():
        patch["model"] = str(model)
    voices_file = next((p for p, a in zip(assets, addon.starter_assets) if a.role == "voices"), None)
    if voices_file and voices_file.is_file():
        patch["voices"] = str(voices_file)
    registry.set_config(engine, patch)
    return registry.engine_status(engine)


StepFn = Callable[[], Awaitable[str]]


async def run_install_configure(engine: str) -> None:
    addon = addon_for(engine)
    state = _state(engine)
    preset_id = state.get("model_preset")
    state.clear()
    state.update(state="running", action="install-configure", addon=addon.addon_id if addon else None, step="binary", steps=["binary", "model", "configure"],
                 progress=0.0, message="Starting…", started=time.time(),
                 model_preset=preset_id or (DEFAULT_IMAGE_PRESET if engine == "image" else None))
    try:
        if addon is None:
            raise RuntimeError("No add-on is registered for this engine.")
        if addon.backend:
            registry.set_config(engine, {"backend": addon.backend})
        if addon.binary == "source-cmake":
            from backend.engines import stt_device

            try:
                msg = await ensure_stt_build(engine)
            except stt_device.CudaToolkitMissing as exc:
                # No nvcc: stay on the CPU and say why (the notice stays visible in the settings).
                stt_device.save_device("cpu")
                stt_device.set_notice(str(exc))
                msg = await ensure_stt_build(engine, "cpu")
                msg = f"{msg} {exc}"
            _set(engine, message=msg)
        elif registry.find_binary(engine):
            _set(engine, message="Binary already installed.")
        elif addon.binary == "venv-pip":
            from backend.engines import kokoro

            msg = await kokoro.install_runtime(engine)
            _set(engine, message=msg)
        else:
            msg = await registry._install_binary(engine)
            _set(engine, message=msg)
        if engine == "image":
            cuda_msg = await maybe_build_image_cuda()
            if cuda_msg:
                _set(engine, message=cuda_msg)
        if not registry.find_binary(engine):
            raise RuntimeError("The binary was installed but could not be found or is not executable.")
        _set(engine, step="model", progress=0.0)
        assets: list[Path] = []
        if engine == "image":
            preset = resolve_image_preset(state.get("model_preset"))
            _set(engine, model_preset=preset.id)
            starter = preset.as_asset()
            if starter is None:
                _set(engine, message="Skipping starter model — use your own .safetensors or .gguf.", progress=100.0)
            else:
                assets = await download_assets(addon, assets=(starter,))
        else:
            assets = await download_assets(addon)
        _set(engine, step="configure", progress=100.0, message="Configuring…")
        if addon.addon_id == "kokoro":
            from backend.engines import kokoro

            await kokoro.smoke_test(engine)
        status = configure(addon, assets)
        skipped_model = engine == "image" and resolve_image_preset(state.get("model_preset")).category == "none"
        if not status["ready"] and not skipped_model:
            raise RuntimeError(status["message"])
        if skipped_model:
            done_msg = f"{addon.name} is installed. Set Model path to your own .safetensors or .gguf."
        else:
            done_msg = f"{addon.name} is ready."
        _set(engine, state="done", step="ready", progress=100.0, message=done_msg, finished=time.time())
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


def start_install_configure(engine: str, model_preset: str | None = None) -> dict[str, Any]:
    if engine not in registry.ENGINES:
        raise ValueError("Unknown engine.")
    if addon_for(engine) is None:
        raise ValueError("No add-on is registered for this engine.")
    preset_id = None
    if engine == "image":
        preset_id = resolve_image_preset(model_preset).id
    elif model_preset not in (None, "", DEFAULT_IMAGE_PRESET):
        raise ValueError("model_preset is only supported for the image engine.")
    task = registry._install_tasks.get(engine)
    if task and not task.done():
        return registry.engine_status(engine)
    registry._install_state[engine] = {
        "state": "running",
        "action": "install-configure",
        "step": "binary",
        "steps": ["binary", "model", "configure"],
        "progress": 0.0,
        "message": "Starting…",
        "model_preset": preset_id or DEFAULT_IMAGE_PRESET,
    }
    registry._install_tasks[engine] = asyncio.create_task(run_install_configure(engine))
    return registry.engine_status(engine)
