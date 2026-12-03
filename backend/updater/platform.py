"""Strict OS / CPU architecture / GPU-backend matching for updater downloads.

Used by the llama.cpp core updater, GGUF-Radar (to refuse platform binaries) and
multi-modal engine installers so a CPU-only Linux x86_64 host can never be handed
an OpenVINO, CUDA, Vulkan, ROCm or ARM build just because that archive is larger
or the filename also contains ``ubuntu`` / ``x64``.
"""

from __future__ import annotations

import logging
import platform
import re
import sys
from typing import Any

log = logging.getLogger("anvil-llm.updater")

# Tokens that identify an accelerator / vendor-specific build. CPU hosts must
# never select an asset whose filename contains one of these (kleidiai is an
# ARM kernel library; it is only accepted when the backend is explicitly
# ``kleidiai``).
ACCELERATOR_TOKENS: tuple[str, ...] = (
    "openvino",
    "cuda",
    "cudart",
    "cu11",
    "cu12",
    "cu13",
    "rocm",
    "hip",
    "vulkan",
    "sycl",
    "musa",
    "kompute",
    "opencl",
    "metal",
    "cann",
    "rpc",
    "kleidiai",
    "xcframework",
)

# Required filename markers for a non-CPU backend. Any one token is enough.
BACKEND_MARKERS: dict[str, tuple[str, ...]] = {
    "cpu": (),
    "cuda": ("cuda", "cudart", "cu11", "cu12", "cu13"),
    "rocm": ("rocm", "hip"),
    "hip": ("rocm", "hip"),
    "vulkan": ("vulkan",),
    "metal": ("metal",),
    "sycl": ("sycl",),
    "openvino": ("openvino",),
    "kleidiai": ("kleidiai",),
}

OS_MARKERS: dict[str, tuple[str, ...]] = {
    "linux": ("ubuntu", "linux"),
    "macos": ("macos", "darwin", "osx"),
    "windows": ("win", "windows", "win32", "mingw"),
}

ARCH_MARKERS: dict[str, tuple[str, ...]] = {
    "x86_64": ("x86_64", "amd64", "x86-64", "win64", "x64"),
    "arm64": ("aarch64", "arm64", "arm-64"),
}

# Wheels that are explicitly platform-independent.
_UNIVERSAL_WHEEL_TAGS = ("py3-none-any", "py2.py3-none-any")

_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".zip", ".whl")

_TOKEN_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _token_re(token: str) -> re.Pattern[str]:
    compiled = _TOKEN_RE_CACHE.get(token)
    if compiled is None:
        compiled = re.compile(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])")
        _TOKEN_RE_CACHE[token] = compiled
    return compiled


def has_token(name: str, token: str) -> bool:
    """True when ``token`` appears in ``name`` bounded by non-alphanumerics.

    This keeps ``x64`` from matching ``arm64`` and ``cu12`` from matching
    inside an unrelated word, while still matching ``ubuntu-x64.tar.gz``.
    """
    return _token_re(token.lower()).search((name or "").lower()) is not None


def has_any_token(name: str, tokens: tuple[str, ...] | list[str]) -> bool:
    return any(has_token(name, token) for token in tokens)


def normalize_os(value: str | None) -> str:
    raw = (value or "").lower().strip()
    if raw in {"linux", "ubuntu"}:
        return "linux"
    if raw in {"macos", "darwin", "osx", "mac"}:
        return "macos"
    if raw in {"windows", "win", "win32", "cygwin", "msys"}:
        return "windows"
    return raw or "linux"


def normalize_arch(value: str | None) -> str:
    raw = (value or "").lower().strip().replace("-", "_")
    if raw in {"x86_64", "amd64", "x64", "x86-64"}:
        return "x86_64"
    if raw in {"arm64", "aarch64", "arm_64"}:
        return "arm64"
    return raw


def normalize_backend(value: str | None) -> str:
    raw = (value or "cpu").lower().strip()
    if raw in {"auto", ""}:
        return "cpu"
    if raw == "hip":
        return "rocm"
    return raw


def host_os_arch() -> tuple[str, str]:
    """Return ``(os, arch)`` for the running process (``linux``/``macos``/``windows``, ``x86_64``/``arm64``)."""
    sysname = sys.platform
    if sysname.startswith("linux"):
        os_name = "linux"
    elif sysname == "darwin":
        os_name = "macos"
    elif sysname.startswith("win") or sysname == "cygwin":
        os_name = "windows"
    else:
        os_name = normalize_os(sysname)
    return os_name, normalize_arch(platform.machine() or "")


def detect_host_platform(backend: str | None = None) -> dict[str, str]:
    """Return ``{"os", "arch", "backend"}`` for this host.

    ``backend`` is the already-resolved GPU/CPU backend (``cpu``, ``cuda``,
    ``vulkan``, ``rocm``, ...). Pass it in from the caller so this helper stays
    free of settings / circular imports.
    """
    os_name, arch = host_os_arch()
    return {"os": os_name, "arch": arch, "backend": normalize_backend(backend)}


def asset_os(name: str) -> str | None:
    lower = name or ""
    if has_token(lower, "android"):
        return "android"
    for os_name, tokens in OS_MARKERS.items():
        if has_any_token(lower, tokens):
            return os_name
    return None


def asset_arch(name: str) -> str | None:
    # Check arm64 first so ``arm64`` is not later confused; ``x64`` cannot
    # match inside ``arm64`` because of token boundaries, but being explicit
    # keeps the helper obvious.
    if has_any_token(name, ARCH_MARKERS["arm64"]):
        return "arm64"
    if has_any_token(name, ARCH_MARKERS["x86_64"]):
        return "x86_64"
    return None


def asset_accelerators(name: str, *, backend: str = "cpu") -> tuple[str, ...]:
    wanted = normalize_backend(backend)
    allowed = set(BACKEND_MARKERS.get(wanted, ()))
    found = [token for token in ACCELERATOR_TOKENS if has_token(name, token)]
    # Tokens that are aliases of the wanted backend are not "foreign".
    return tuple(token for token in found if token not in allowed)


def is_platform_specific_binary(name: str) -> bool:
    """True for prebuilt OS/arch wheels, accelerator builds and ``*-bin-*`` archives.

    GGUF-Radar updates are source trees; this is the gate that keeps a release
    listing of Linux/Windows wheels from being installed on the wrong host.
    """
    lower = (name or "").lower()
    if lower.endswith(".whl"):
        return not any(tag in lower for tag in _UNIVERSAL_WHEEL_TAGS)
    if not lower.endswith((".tar.gz", ".tgz", ".zip")):
        return False
    if "xcframework" in lower:
        return True
    if "-bin-" in lower or lower.startswith("bin-") or has_token(lower, "bin"):
        return True
    if asset_accelerators(lower, backend="cpu"):
        return True
    # An archive that names both an OS and a CPU arch is a prebuilt binary,
    # not a source tarball (e.g. ``piper_linux_x86_64.tar.gz``).
    return asset_os(lower) is not None and asset_arch(lower) is not None


def pick_source_asset(assets: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick a platform-independent source archive; never a host-specific binary or wheel."""
    ranked: list[tuple[int, dict[str, Any]]] = []
    for item in assets or []:
        name = str(item.get("name") or "")
        lower = name.lower()
        if not name or not lower.endswith(_ARCHIVE_SUFFIXES):
            continue
        if is_platform_specific_binary(name):
            continue
        score = 1
        if lower.endswith((".tar.gz", ".tgz")):
            score = 3
        elif lower.endswith(".zip"):
            score = 2
        ranked.append((score, item))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    chosen = ranked[0][1] if ranked else None
    if chosen:
        log.info("Picked source asset %s (platform-independent)", chosen.get("name"))
    else:
        log.warning("No platform-independent source asset found among %d files", len(assets or []))
    return chosen


def _cuda_version(name: str) -> tuple[int, int]:
    match = re.search(r"(?:cuda[-_]?|cu)(\d+)(?:\.(\d+))?", (name or "").lower())
    if not match:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2) or 0))


def _score_asset(name: str, backend: str) -> tuple[int, int, int, int]:
    """Higher is better: quality, CUDA version (when relevant), prefer simpler/non-avx512 names."""
    quality = 3
    if has_token(name, "avx512"):
        quality -= 1
    cuda_ver = _cuda_version(name) if normalize_backend(backend) == "cuda" else (0, 0)
    # Prefer the shorter, less-decorated name as a last quality hint (the plain
    # CPU ``ubuntu-x64`` archive beats a longer synonym of the same class).
    simplicity = -len(name)
    return (quality, cuda_ver[0], cuda_ver[1], simplicity)


def asset_matches(name: str, *, os_name: str, arch: str, backend: str) -> bool:
    """Strict OS + arch + backend match for a GitHub release asset filename."""
    lower = (name or "").lower()
    if not lower.endswith(_ARCHIVE_SUFFIXES):
        return False
    if has_token(lower, "android") or has_token(lower, "xcframework"):
        return False
    wanted_os = normalize_os(os_name)
    wanted_arch = normalize_arch(arch)
    wanted_backend = normalize_backend(backend)
    if asset_os(lower) != wanted_os:
        return False
    if asset_arch(lower) != wanted_arch:
        return False
    foreign = asset_accelerators(lower, backend=wanted_backend)
    if wanted_backend == "cpu":
        return not foreign
    markers = BACKEND_MARKERS.get(wanted_backend)
    if not markers:
        return False
    if not has_any_token(lower, markers):
        return False
    # Reject mixed / mismatched accelerator tags (e.g. a cuda+vulkan build
    # when the host backend is cuda, or an openvino build when wanting vulkan).
    return not foreign


def pick_release_asset(
    assets: list[dict[str, Any]],
    *,
    os_name: str,
    arch: str,
    backend: str,
) -> dict[str, Any] | None:
    """Pick the GitHub release asset that strictly matches ``(os, arch, backend)``.

    Logs the detected host triple and the chosen asset name (or that nothing matched).
    Size is never used as a primary key — that is what made the larger OpenVINO
    archive win over the plain CPU ``ubuntu-x64`` build.
    """
    os_name = normalize_os(os_name)
    arch = normalize_arch(arch)
    backend = normalize_backend(backend)
    ranked: list[tuple[tuple[int, ...], dict[str, Any]]] = []
    for item in assets or []:
        name = str(item.get("name") or "")
        if not asset_matches(name, os_name=os_name, arch=arch, backend=backend):
            continue
        ranked.append((_score_asset(name, backend), item))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    chosen = ranked[0][1] if ranked else None
    if chosen:
        log.info(
            "Picked release asset %s for host (os=%s, arch=%s, backend=%s)",
            chosen.get("name"),
            os_name,
            arch,
            backend,
        )
    else:
        log.warning(
            "No release asset matched host (os=%s, arch=%s, backend=%s) among %d assets",
            os_name,
            arch,
            backend,
            len(assets or []),
        )
    return chosen
