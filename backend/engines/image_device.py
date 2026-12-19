"""v1.6.2m: Image engine CPU / GPU switch, same idea as Speech-to-Text.

``sd-cli.cpu`` and ``sd-cli.cuda`` live side by side. A CUDA release asset is used when
upstream publishes one; otherwise Anvil builds from source with ``-DSD_CUDA=ON`` and
``CMAKE_CUDA_ARCHITECTURES`` from the detected GPU. That needs nvcc — if it is missing
the card says so and the CPU build keeps running. The chosen GPU is ``CUDA_VISIBLE_DEVICES``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from backend import config
from backend.engines import registry
from backend.engines.stt_device import (
    NVCC_MISSING_MESSAGE,
    arch_from_cap,
    compute_arch,
    cuda_available,
    find_nvcc,
    gpu_list,
)

KEY_DEVICE = "image_device"
KEY_GPU = "image_gpu_index"
PLAIN = "sd-cli"
_notice = ""


def notice() -> str:
    return _notice


def set_notice(text: str) -> None:
    global _notice
    _notice = text


def bin_dir() -> Path:
    path = registry.engine_dir("image") / "current" / "bin"
    path.mkdir(parents=True, exist_ok=True)
    return path


def variants() -> dict[str, Path | None]:
    root = bin_dir()
    out: dict[str, Path | None] = {"cpu": None, "cuda": None}
    for kind in ("cpu", "cuda"):
        candidate = root / f"{PLAIN}.{kind}"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            out[kind] = candidate
    plain = root / PLAIN
    if plain.is_file() and os.access(plain, os.X_OK) and out["cpu"] is None:
        out["cpu"] = plain
    return out


def saved_device() -> str:
    value = (config.get_setting(KEY_DEVICE, "") or "").strip().lower()
    return value if value in {"cpu", "cuda"} else ""


def gpu_index() -> int:
    try:
        from backend.media.images import resolve_image_gpu

        resolved = resolve_image_gpu().get("index")
        if resolved is not None:
            return max(0, int(resolved))
    except Exception:  # noqa: BLE001
        pass
    try:
        return max(0, int(config.get_setting(KEY_GPU, "0") or 0))
    except (TypeError, ValueError):
        return 0


def save_device(device: str, index: int | None = None) -> None:
    if device not in {"cpu", "cuda"}:
        raise ValueError("Device must be cpu or cuda.")
    if device == "cuda" and not cuda_available():
        raise ValueError("No NVIDIA / CUDA GPU was detected.")
    config.set_setting(KEY_DEVICE, device)
    if index is not None:
        config.set_setting(KEY_GPU, str(int(index)))


def select_binary() -> Path | None:
    found = variants()
    device = saved_device() or ("cuda" if found["cuda"] and cuda_available() else "cpu")
    return found.get(device) or found.get("cpu") or found.get("cuda") or registry.find_binary("image")


def run_env() -> dict[str, str]:
    """Pin ``sd-cli`` to one GPU. v1.8.1c: Auto picks the card with the most free VRAM."""
    from backend.media.images import sd_cli_gpu_env

    return sd_cli_gpu_env()


def cmake_flags(device: str) -> list[str]:
    if device != "cuda":
        return ["-DCMAKE_BUILD_TYPE=Release", "-DSD_CUDA=OFF"]
    arch = compute_arch(gpu_index())
    return ["-DCMAKE_BUILD_TYPE=Release", "-DSD_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch_from_cap(arch) if '.' in arch else arch}"]


def prepare_message(device: str) -> str:
    """What the UI should say before a CUDA build exists. Does not download or compile by itself."""
    if device != "cuda":
        return ""
    if variants()["cuda"]:
        return ""
    if not find_nvcc():
        set_notice(NVCC_MISSING_MESSAGE)
        return NVCC_MISSING_MESSAGE
    nvcc = find_nvcc()
    arch = compute_arch(gpu_index())
    return (
        f"No CUDA release asset is installed. Build stable-diffusion.cpp with nvcc ({nvcc}) "
        f"using -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={arch}."
    )


def public_status() -> dict[str, Any]:
    found = variants()
    return {
        "device": saved_device() or ("cuda" if found["cuda"] else "cpu"),
        "explicit": bool(saved_device()),
        "gpu_index": gpu_index(),
        "gpus": gpu_list(),
        "cuda_available": cuda_available(),
        "nvcc": find_nvcc() or "",
        "nvcc_message": "" if find_nvcc() else NVCC_MISSING_MESSAGE,
        "builds": {"cpu": bool(found["cpu"]), "cuda": bool(found["cuda"])},
        "notice": _notice or prepare_message("cuda" if saved_device() == "cuda" else "cpu"),
        "binary": str(select_binary() or ""),
    }


def pick_cuda_asset(names: list[str]) -> str | None:
    """A CUDA release filename for this machine, or None when upstream did not publish one."""
    from backend.updater.platform import host_os_arch

    os_name, arch = host_os_arch()
    ranked = []
    for name in names:
        lower = name.lower()
        if "cuda" not in lower or not lower.endswith((".zip", ".tar.gz", ".tgz")):
            continue
        if arch == "arm64" and "arm" not in lower and "aarch64" not in lower:
            continue
        if arch == "x86_64" and ("arm" in lower or "aarch64" in lower):
            continue
        if os_name == "linux" and "linux" not in lower and "ubuntu" not in lower:
            continue
        ranked.append(name)
    return ranked[0] if ranked else None
