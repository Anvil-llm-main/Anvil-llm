"""v1.6.2k: Speech-to-Text CPU / GPU device switch for whisper.cpp.

Two builds live side by side in `data/engines/stt/current/bin`:

* `whisper-cli.cpu` and `whisper-cli.cuda` (what Anvil builds from source now), and
* a plain `whisper-cli` from older versions, treated as the CPU build unless it is linked against CUDA.

Settings: `stt_device` (cpu | cuda; unset keeps the old behaviour) and `stt_gpu_index`.
A custom STT Binary path (anything that is not one of the files above) is never rebuilt or replaced;
only the CUDA_VISIBLE_DEVICES environment is applied to it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend import config
from backend.engines import registry

DEVICES = ("cpu", "cuda")
KEY_DEVICE = "stt_device"
KEY_GPU = "stt_gpu_index"
PLAIN = "whisper-cli"
NVCC_MISSING_MESSAGE = "CUDA toolkit (nvcc) not installed: run sudo apt install nvidia-cuda-toolkit"
NVCC_CANDIDATES = ("/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc")
_CUDA_MARKERS = (b"libcuda.so", b"libcudart", b"libcublas", b"libggml-cuda")

_notice = ""  # last warning shown in the UI (CUDA fell back to CPU, build failed, ...)
_cache: dict[str, tuple[float, Any]] = {}
_linked: dict[tuple[str, int, int], bool] = {}


class CudaToolkitMissing(RuntimeError):
    """nvcc was not found, so a CUDA build of whisper.cpp is impossible."""


def notice() -> str:
    return _notice


def set_notice(text: str) -> None:
    global _notice
    _notice = text


def _cached(key: str, ttl: float, fn):
    now = time.monotonic()
    hit = _cache.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    value = fn()
    _cache[key] = (now, value)
    return value


# ---------------------------------------------------------------------------------------------
# Host facts
# ---------------------------------------------------------------------------------------------
def find_nvcc() -> str | None:
    """nvcc on PATH, else the usual CUDA install locations."""
    found = shutil.which("nvcc")
    if found:
        return found
    for candidate in NVCC_CANDIDATES:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def cuda_available() -> bool:
    """True when an NVIDIA / CUDA GPU is detected (uses the existing detect_backend)."""
    from backend import system

    return _cached("cuda", 15.0, lambda: system.detect_backend().get("detected_backend") == "cuda")


def gpu_list() -> list[dict[str, Any]]:
    from backend import system

    def load() -> list[dict[str, Any]]:
        try:
            data = system.list_gpus()
        except Exception:  # noqa: BLE001
            return []
        return [{"index": int(g["index"]), "label": str(g.get("label") or g.get("name") or f"GPU {g['index']}")}
                for g in data.get("gpus") or [] if str(g.get("vendor")) == "nvidia"]

    return _cached("gpus", 15.0, load)


def compute_arch(gpu_index: int = 0) -> str:
    """CMake CUDA architecture for a GPU (compute_cap 7.5 -> '75'); 'native' when it cannot be read."""
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            proc = subprocess.run([smi, "--query-gpu=compute_cap", "--format=csv,noheader", "-i", str(int(gpu_index))],
                                  capture_output=True, text=True, timeout=5, check=False)
            return arch_from_cap((proc.stdout or "").strip().splitlines()[0] if proc.returncode == 0 and proc.stdout.strip() else "")
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
    return "native"


def arch_from_cap(cap: str) -> str:
    text = (cap or "").strip()
    parts = text.split(".")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{int(parts[0])}{int(parts[1])}"
    return "native"


def cmake_flags(device: str, *, arch: str = "native", nvcc: str | None = None, gpu_backend: str = "cpu", glslc: bool = False) -> list[str]:
    """cmake -D flags for a whisper.cpp build of the given device."""
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF", "-DWHISPER_BUILD_TESTS=OFF", "-DWHISPER_BUILD_SERVER=OFF"]
    if device == "cuda":
        flags += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch or 'native'}"]
        if nvcc:
            flags.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
    elif gpu_backend == "vulkan" and glslc:
        flags.append("-DGGML_VULKAN=ON")  # non-NVIDIA hosts keep the previous behaviour
    return flags


# ---------------------------------------------------------------------------------------------
# Builds on disk
# ---------------------------------------------------------------------------------------------
def bin_dir() -> Path:
    return registry.engine_dir("stt") / "current" / "bin"


def variant_path(kind: str) -> Path:
    return bin_dir() / f"{PLAIN}.{kind}"


def _exec(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def cuda_linked(path: Path) -> bool:
    """True when the binary references the CUDA driver / runtime libraries."""
    try:
        st = path.stat()
    except OSError:
        return False
    key = (str(path), int(st.st_mtime_ns), int(st.st_size))
    if key in _linked:
        return _linked[key]
    found = False
    try:
        tail = b""
        with path.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                data = tail + chunk
                if any(marker in data for marker in _CUDA_MARKERS):
                    found = True
                    break
                tail = data[-16:]
    except OSError:
        found = False
    _linked[key] = found
    return found


def variants() -> dict[str, Path | None]:
    """The CPU and CUDA builds present in the bin folder (a plain whisper-cli counts as CPU unless CUDA-linked)."""
    plain = bin_dir() / PLAIN
    out: dict[str, Path | None] = {"cpu": None, "cuda": None}
    for kind in DEVICES:
        if _exec(variant_path(kind)):
            out[kind] = variant_path(kind)
    if _exec(plain):
        kind = "cuda" if cuda_linked(plain) else "cpu"
        if out[kind] is None:
            out[kind] = plain
    return out


def is_managed(value: str | Path) -> bool:
    """A binary path that Anvil itself manages (not a user-chosen custom binary)."""
    try:
        path = Path(str(value))
    except (TypeError, ValueError):
        return False
    return path.parent == bin_dir() and path.name in (PLAIN, f"{PLAIN}.cpu", f"{PLAIN}.cuda")


def custom_binary() -> Path | None:
    value = (registry.get_config("stt").get("binary") or "").strip()
    return Path(value) if value and not is_managed(value) else None


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------
def saved_device() -> str:
    value = (config.get_setting(KEY_DEVICE, "") or "").strip().lower()
    return value if value in DEVICES else ""


def gpu_index() -> int:
    try:
        return max(0, int(config.get_setting(KEY_GPU, "0") or 0))
    except (TypeError, ValueError):
        return 0


def effective_device() -> str:
    """The saved device; when never chosen, CUDA only if the existing whisper-cli is a CUDA build."""
    saved = saved_device()
    if saved:
        return saved
    plain = bin_dir() / PLAIN
    return "cuda" if _exec(plain) and cuda_linked(plain) else "cpu"


def save_device(device: str, index: int | None = None) -> None:
    if device not in DEVICES:
        raise ValueError("Device must be cpu or cuda.")
    config.set_setting(KEY_DEVICE, device)
    if index is not None:
        config.set_setting(KEY_GPU, str(int(index)))


def validate_gpu_index(index: Any) -> int:
    try:
        value = int(index)
    except (TypeError, ValueError):
        raise ValueError("GPU index must be a number.") from None
    known = [g["index"] for g in gpu_list()]
    if value < 0 or (known and value not in known):
        raise ValueError(f"GPU {value} was not found.")
    return value


# ---------------------------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------------------------
def select_binary(device: str | None = None) -> Path | None:
    """The managed binary for a device: the wanted build, else the other build, else None."""
    found = variants()
    want = device or effective_device()
    other = "cpu" if want == "cuda" else "cuda"
    return found[want] or found[other]


def missing_build(device: str | None = None, *, strict: bool = False) -> str | None:
    """'cpu' / 'cuda' when that build must be built; None when present, custom, or (non-strict) any binary exists."""
    if custom_binary() is not None:
        return None
    want = device or effective_device()
    found = variants()
    if found[want]:
        return None
    if not strict and not any(found.values()) and registry.find_binary("stt"):
        return None  # e.g. whisper-cli from PATH: never rebuilt behind the user's back
    return want


@dataclass
class RunPlan:
    binary: Path
    env: dict[str, str]
    fallback_binary: Path | None  # retried on CPU once if the GPU run fails
    kind: str  # cpu | cuda | custom | other
    warning: str = ""


def plan_run() -> RunPlan | None:
    """Binary + environment for one transcription."""
    binary = registry.find_binary("stt")
    if binary is None:
        return None
    custom = custom_binary()
    device = saved_device()
    found = variants()
    if custom is not None:
        kind = "custom"
    elif binary in (found["cpu"], found["cuda"]):
        kind = "cuda" if binary == found["cuda"] else "cpu"
    else:
        kind = "other"
    if not device:
        return RunPlan(binary, {}, None, kind)  # never chosen: environment untouched, as before
    if device == "cpu":
        return RunPlan(binary, {"CUDA_VISIBLE_DEVICES": ""}, None, kind)
    warning = ""
    if kind == "cpu":
        warning = "Speech-to-Text is set to GPU but no CUDA build was found, so this run used the CPU. Use Rebuild to build it."
    env = {"CUDA_VISIBLE_DEVICES": str(gpu_index())}
    return RunPlan(binary, env, found["cpu"] if kind == "cuda" else None, kind, warning)


def public_status() -> dict[str, Any]:
    found = variants()
    custom = custom_binary()
    saved = saved_device()
    nvcc = find_nvcc()
    return {
        "device": saved or effective_device(),
        "explicit": bool(saved),
        "gpu_index": gpu_index(),
        "gpus": gpu_list(),
        "cuda_available": cuda_available(),
        "nvcc": nvcc,
        "nvcc_message": "" if nvcc else NVCC_MISSING_MESSAGE,
        "builds": {"cpu": bool(found["cpu"]), "cuda": bool(found["cuda"])},
        "custom_binary": str(custom) if custom else "",
        "notice": _notice,
    }
