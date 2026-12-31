"""Strata engine adapter (https://github.com/Niko1221/Strata), MIT licence.

Install the control package. Prepare a model with Strata's own launch/setup
commands, then serve the run config Strata wrote, with only Anvil's settings
overlaid. Health is ready only when ``/health`` reports ``loaded: true``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException

from backend.config import DATA_DIR
from backend.runner.engines import host, install
from backend.runner import strata_cuda

REPO = "Niko1221/Strata"
LICENCE = "MIT"
router = APIRouter(prefix="/api/engines/strata", tags=["engines"])
_JOB: dict[str, Any] = {"state": "idle", "log": []}
_PREPARE: dict[str, Any] = {"state": "idle", "log": []}
_TASK: asyncio.Task | None = None
_PREPARE_TASK: asyncio.Task | None = None

DEFAULTS = {
    "strata_vram_reserve_mib": 700,
    "strata_vram_reserve_later_mib": 700,
    "strata_vision": "off",
    "strata_kv": "int8",
    "strata_layer_split": "",
    "strata_spec": "mtp",
    "strata_tp": "1",
}
_HELP_CACHE: dict[str, str] = {}
_VISION_PROBE: dict[str, Any] = {"key": "", "ok": False, "reason": ""}
TP_ISSUE = "https://github.com/Niko1221/Strata/issues/12824"


def root() -> Path:
    return Path(DATA_DIR) / "engines" / "strata"


def data_dir() -> Path:
    return root() / "data"


def find_binary() -> Path | None:
    env = host.env_bin("ANVIL_STRATA_BIN")
    if env:
        return env
    candidate = root() / "bin" / "strata"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    return host.which("strata")


def find_vision_binary() -> Path | None:
    binary = find_binary()
    names = []
    if binary:
        names.append(binary.parent / "strata-vision")
        try:
            resolved = binary.resolve()
            names.append(resolved.parent / "strata-vision")
        except OSError:
            pass
    names.append(root() / "bin" / "strata-vision")
    version = installed_version()
    if version:
        built = root() / "versions" / version / "built"
        if built.is_dir():
            names.extend(sorted(built.glob("*/strata-vision")))
    for path in names:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    found = host.which("strata-vision")
    return found


def cuda_lib_dirs() -> list[str]:
    """Bundled CUDA library folders Anvil downloaded for Strata builds."""
    found: list[str] = []
    base = root()
    if not base.is_dir():
        return found
    for folder in sorted(base.glob("cuda-*")):
        if folder.is_dir():
            found.extend(strata_cuda.lib_dirs(folder))
    return found


def vision_env(base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(base or os.environ)
    libs = cuda_lib_dirs()
    if libs:
        current = env.get("LD_LIBRARY_PATH") or ""
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + ([current] if current else []))
    return env


def ensure_vision_libs(helper: Path | None) -> None:
    """Put the CUDA libraries the helper needs next to it when its rpath only covers that folder."""
    if helper is None or not helper.is_file():
        return
    dest = helper.resolve().parent
    names = ("libcublas.so", "libcublasLt.so", "libcudart.so", "libnvrtc.so")
    for libdir in cuda_lib_dirs():
        folder = Path(libdir)
        if not folder.is_dir():
            continue
        for child in folder.iterdir():
            if not child.is_file() and not child.is_symlink():
                continue
            if not any(child.name == name or child.name.startswith(name) for name in names):
                continue
            target = dest / child.name
            if target.exists() or target.is_symlink():
                continue
            try:
                target.symlink_to(child.resolve())
            except OSError:
                try:
                    shutil.copy2(child, target)
                except OSError:
                    continue


def _vision_probe(helper: Path) -> tuple[bool, str]:
    import subprocess

    ensure_vision_libs(helper)
    try:
        stamp = f"{helper.resolve()}:{helper.stat().st_mtime}:{','.join(cuda_lib_dirs())}"
    except OSError:
        stamp = str(helper)
    if _VISION_PROBE.get("key") == stamp:
        return bool(_VISION_PROBE.get("ok")), str(_VISION_PROBE.get("reason") or "")
    env = vision_env()
    ok = False
    reason = "strata-vision did not start."
    for args in ([str(helper), "--version"], [str(helper), "--help"]):
        try:
            proc = subprocess.run(args, capture_output=True, text=True, timeout=8, check=False, env=env)
        except (OSError, subprocess.SubprocessError) as exc:
            reason = f"strata-vision could not run: {exc}"
            continue
        text = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if proc.returncode == 0 or "strata" in text.lower() or "usage" in text.lower():
            ok = True
            reason = ""
            break
        if "cannot open shared object file" in text or "libcublas" in text:
            reason = "strata-vision cannot load the bundled CUDA libraries (libcublas). Anvil will set the library path and retry."
        elif text:
            reason = text.splitlines()[-1][:240]
    _VISION_PROBE.update(key=stamp, ok=ok, reason=reason)
    return ok, reason


def vision_status() -> dict[str, Any]:
    """Whether Strata vision can run, and why not."""
    helper = find_vision_binary()
    if helper:
        ok, reason = _vision_probe(helper)
        if ok:
            return {"available": True, "path": str(helper), "reason": ""}
        return {"available": False, "path": str(helper), "reason": reason or "strata-vision did not start."}
    floor = cpu_floor()
    if floor != "avx2" and needs_built_engine():
        built = any((root() / "versions").glob("*/built/*/strata")) if (root() / "versions").is_dir() else False
        if built:
            return {
                "available": False,
                "path": "",
                "reason": "This CPU has no AVX2, and the Strata vision helper has not been built for this machine yet. Build Strata for this machine.",
            }
        return {
            "available": False,
            "path": "",
            "reason": "This CPU has no AVX2, so the ready-made Strata vision helper cannot run. Build Strata for this machine to compile the helper.",
        }
    return {
        "available": False,
        "path": "",
        "reason": "This Strata install has no strata-vision helper, so Vision cannot read images.",
    }


def installed_version() -> str:
    marker = root() / "VERSION"
    try:
        return marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""
    except OSError:
        return ""


def _version_tuple(text: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", str(text or ""))
    return tuple(int(item) for item in nums[:3])


def supports_reasoning_budget() -> bool:
    parsed = _version_tuple(installed_version())
    return bool(parsed) and parsed >= (0, 2, 42)


def gpu_release_wait_seconds() -> float:
    from backend.config import get_setting

    try:
        value = float(get_setting("strata_gpu_release_wait_seconds", "30") or 30)
    except (TypeError, ValueError):
        value = 30.0
    return max(5.0, min(120.0, value))


def _compute_pids() -> set[int]:
    """PIDs currently holding NVIDIA GPU memory. Empty when nvidia-smi is missing."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        return set()
    try:
        out = subprocess.check_output(
            [exe, "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    pids = set()
    for line in out.splitlines():
        text = line.strip().split(",")[0].strip()
        if text.isdigit():
            pids.add(int(text))
    return pids


def collect_process_tree(pid: int | None) -> list[tuple[int, float]]:
    """Parent pid plus descendants, with create_time so a reused pid is ignored later."""
    if not pid or int(pid) <= 0:
        return []
    pid = int(pid)
    try:
        import psutil

        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except Exception:  # noqa: BLE001
        from backend.runner.llama import pid_alive

        return [(pid, 0.0)] if pid_alive(pid) else []
    tree: list[tuple[int, float]] = []
    for proc in procs:
        try:
            tree.append((int(proc.pid), float(proc.create_time())))
        except Exception:  # noqa: BLE001
            continue
    return tree


def _same_process(pid: int, created: float) -> bool:
    from backend.runner.llama import pid_alive

    if not pid_alive(pid):
        return False
    if not created:
        return True
    try:
        import psutil

        return abs(float(psutil.Process(pid).create_time()) - float(created)) < 0.05
    except Exception:  # noqa: BLE001
        return True


def tree_still_holds_gpu(tree: list[tuple[int, float]], gpu_pids: set[int] | None = None) -> bool:
    """True when any collected pid is still alive or still listed on the GPU."""
    held = gpu_pids if gpu_pids is not None else _compute_pids()
    for pid, created in tree:
        alive = _same_process(pid, created)
        on_gpu = pid in held and (alive or not created or not _pid_reused(pid, created))
        if alive or on_gpu:
            return True
    return False


def _pid_reused(pid: int, created: float) -> bool:
    if not created:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        return abs(float(psutil.Process(pid).create_time()) - float(created)) >= 0.05
    except Exception:  # noqa: BLE001
        return False


def gpus_used_by_pid(pid: int) -> set[int]:
    return gpus_used_by_pids({int(pid)} if pid else set())


def gpus_used_by_pids(pids: set[int]) -> set[int]:
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    wanted = {int(pid) for pid in pids if int(pid) > 0}
    if not exe or not wanted:
        return set()
    try:
        out = subprocess.check_output(
            [exe, "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        uuid_out = subprocess.check_output(
            [exe, "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    uuid_to_index = {}
    for line in uuid_out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            uuid_to_index[parts[1]] = int(parts[0])
    used = set()
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in wanted:
            idx = uuid_to_index.get(parts[1])
            if idx is not None:
                used.add(idx)
    return used


def gpus_used_by_tree(tree: list[tuple[int, float]]) -> set[int]:
    live = {pid for pid, created in tree if _same_process(pid, created) or pid in _compute_pids()}
    return gpus_used_by_pids(live)


async def wait_for_gpu_release(pid_or_tree: int | list[tuple[int, float]] | None) -> str:
    """Wait until this Strata tree has exited and left the GPU. Never waits on other programs."""
    if isinstance(pid_or_tree, list):
        tree = pid_or_tree
    else:
        tree = collect_process_tree(pid_or_tree)
    if not tree:
        return ""
    timeout = gpu_release_wait_seconds()
    deadline = time.monotonic() + timeout
    root_pid = tree[0][0]
    while time.monotonic() < deadline:
        gpu_pids = await asyncio.to_thread(_compute_pids)
        if not tree_still_holds_gpu(tree, gpu_pids):
            return ""
        await asyncio.sleep(1.0)
    gpu_pids = await asyncio.to_thread(_compute_pids)
    if tree_still_holds_gpu(tree, gpu_pids):
        return (
            f"The previous Strata process (pid {int(root_pid)}) did not exit and release its GPU memory "
            f"within {int(timeout)} s. Starting the next copy anyway."
        )
    return ""


def _int_setting(cfg: dict[str, Any], key: str, default: int) -> int:
    if key not in cfg or cfg.get(key) is None or cfg.get(key) == "":
        return default
    return int(cfg[key])


def cpu_floor(features: set[str] | None = None) -> str:
    flags = {item.lower() for item in (features if features is not None else host.cpu_features())}
    if {"avx2", "fma", "f16c"} <= flags:
        return "avx2"
    if "avx" in flags:
        return "avx"
    if "sse4_2" in flags and "popcnt" in flags:
        return "none"
    return "unsupported"


def cuda_archs(gpus: list[dict[str, Any]] | None = None) -> list[str]:
    cards = gpus if gpus is not None else host.nvidia_gpus()
    found = []
    for card in cards:
        try:
            cap = float(card.get("compute_cap") or 0)
        except (TypeError, ValueError):
            continue
        if cap < 7.5:
            continue
        arch = str(int(round(cap * 10)))
        if arch not in found:
            found.append(arch)
    return found


def missing_build_tools() -> list[str]:
    missing = []
    if not shutil.which("cmake"):
        missing.append("cmake")
    if not (shutil.which("g++") or shutil.which("c++")):
        missing.append("g++")
    if not shutil.which("git"):
        missing.append("git")
    return missing


def build_jobs() -> int:
    from backend.config import get_setting

    raw = (get_setting("strata_build_jobs", "") or "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    cpus = os.cpu_count() or 1
    return max(1, cpus - 2)


def cmake_args(isa_floor: str, archs: list[str], geometry: str) -> list[str]:
    if not archs:
        raise RuntimeError("No NVIDIA card of compute capability 7.5 or newer is available for a Strata build.")
    arch = ";".join(archs)
    args = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_Q6K_EXPERTS=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        f"-DSTRATA_CUDA_ARCHITECTURES={arch}",
    ]
    if geometry == "q4_lite":
        args.append("-DSTRATA_GEOMETRY=q4_lite")
    if isa_floor and isa_floor != "avx2":
        args.append(f"-DSTRATA_ISA_FLOOR={isa_floor}")
    return args


def geometry_of(exe: str) -> str:
    text = str(exe or "").strip().lower()
    # Match the engine name, not a parent folder. A path can contain q4_lite
    # in an unrelated directory and must not change the geometry.
    name = Path(text).name if ("/" in text or "\\" in text) else text
    parent = Path(text).parent.name if ("/" in text or "\\" in text) else ""
    label = f"{parent}/{name}" if parent else name
    if text == "component:strata-q4-lite" or any(token in label for token in ("q4-lite", "q4_lite", "q4lite")):
        return "q4_lite"
    if text in {"component:strata-engine", "component:engine", "component:strata"}:
        return "default"
    if text.startswith("component:"):
        return ""
    return "default"


def geometry_of_binary(exe: str) -> str:
    """Geometry of a resolved Strata binary, including versions/.../built/<geometry>/strata."""
    text = str(exe or "").strip()
    if not text:
        return ""
    resolved = text
    if not text.startswith("component:"):
        try:
            resolved = str(Path(text).expanduser().resolve())
        except OSError:
            resolved = text
    parts = Path(resolved).parts
    if "built" in parts:
        index = parts.index("built")
        if index + 1 < len(parts) and parts[index + 1] and not parts[index + 1].startswith("."):
            return parts[index + 1]
    return geometry_of(resolved)


def active_geometry() -> str:
    """Geometry of the installed Strata binary, not the first built folder name."""
    binary = find_binary()
    if binary:
        geometry = geometry_of_binary(str(binary))
        if geometry:
            return geometry
    built = [name for name in _built_geometries() if name]
    if len(built) == 1:
        return built[0]
    return _geometry_to_build()


def _server_model(server_id: str) -> str:
    if not server_id:
        return ""
    try:
        from backend.runner.manager import get_runtime

        runtime = get_runtime(server_id)
        if runtime and getattr(runtime, "model", ""):
            return str(runtime.model)
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend import servers_store

        saved = servers_store.get_config(server_id) or {}
        card = saved.get("card") if isinstance(saved.get("card"), dict) else {}
        payload = saved.get("start_payload") if isinstance(saved.get("start_payload"), dict) else {}
        return str(payload.get("model") or card.get("model") or saved.get("model") or "")
    except Exception:  # noqa: BLE001
        return ""


def geometry_for_server(server_id: str = "", model: str = "") -> str:
    """Geometry this server will run, from its profile or prepared Strata config."""
    if server_id:
        profile = root() / "profiles" / f"{server_id}.json"
        if profile.is_file():
            try:
                saved = json.loads(profile.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                saved = {}
            exe = str(saved.get("exe") or saved.get("anvil_original_exe") or "")
            geometry = geometry_of_binary(exe) if exe else ""
            if geometry:
                return geometry
    model = str(model or _server_model(server_id) or "")
    if model:
        class _Model:
            pass

        runtime = _Model()
        runtime.model = model
        marker = prepared_config(runtime)
        if marker and marker.is_file():
            try:
                exe = str(json.loads(marker.read_text(encoding="utf-8")).get("exe") or "")
            except (OSError, ValueError):
                exe = ""
            geometry = geometry_of_binary(exe) if exe else ""
            if geometry:
                built = built_engine(geometry)
                if built:
                    return geometry_of_binary(str(built)) or geometry
                return geometry
    return active_geometry()


def built_engine(geometry: str, tag: str = "") -> Path | None:
    version = tag or ((root() / "VERSION").read_text(encoding="utf-8").strip() if (root() / "VERSION").is_file() else "")
    path = root() / "versions" / version / "built" / geometry / "strata"
    return path if path.is_file() else None


def needs_built_engine() -> bool:
    return cpu_floor() != "avx2"


_ISA_RANK = {"unsupported": 0, "none": 1, "avx": 2, "avx2": 3}


def _build_fits(engine: Path) -> bool:
    try:
        record = json.loads((engine.parent / "build.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if _ISA_RANK.get(cpu_floor(), 0) < _ISA_RANK.get(str(record.get("isa_floor") or ""), 0):
        return False
    built = {str(item) for item in (record.get("cuda_archs") or [])}
    return all(arch in built for arch in cuda_archs())


def _built_geometries() -> list[str]:
    version = (root() / "VERSION").read_text(encoding="utf-8").strip() if (root() / "VERSION").is_file() else ""
    folder = root() / "versions" / version / "built"
    found = []
    if folder.is_dir():
        for child in sorted(folder.iterdir()):
            if child.is_dir() and (child / "strata").is_file():
                found.append(child.name)
    return found or [_geometry_to_build()]


def requirements(server_id: str = "", model: str = "") -> dict[str, Any]:
    problems: list[str] = []
    arch = host.linux_asset_arch()
    gpus = host.nvidia_gpus()
    floor = cpu_floor()
    archs = cuda_archs(gpus)
    tools = missing_build_tools()
    if host.system() != "Linux":
        problems.append("This Anvil build installs Strata on Linux. A Windows port follows.")
    if not arch:
        problems.append("No Strata prebuilt for this CPU architecture.")
    if floor == "unsupported":
        problems.append("This CPU cannot run Strata. It needs SSE4.2 and POPCNT, or newer.")
    install_problems = list(problems)
    if not gpus:
        problems.append("No NVIDIA GPU was found. Strata's published CUDA engines need one.")
    else:
        major = host.driver_major(gpus)
        if major and major < 525:
            problems.append(f"NVIDIA driver {gpus[0]['driver']} is too old for Strata's CUDA builds.")
    if floor == "unsupported":
        choice = "unsupported"
        reason = "This CPU cannot run Strata. It needs SSE4.2 and POPCNT, or newer."
    elif floor != "avx2" and not archs:
        choice = "unsupported"
        reason = "This CPU needs a Strata build, and no NVIDIA card of compute capability 7.5 or newer was found."
        problems.append(reason)
    elif floor != "avx2":
        choice = "build"
        reason = "This CPU has no AVX2, so the ready-made Strata engine can't run here. Anvil can build one for it. This takes about 10 to 30 minutes, once."
    else:
        choice = "prebuilt"
        reason = ""
    can_build = host.system() == "Linux" and bool(gpus) and floor != "unsupported" and not tools
    binary = find_binary()
    geometry = geometry_for_server(server_id, model) if (server_id or model) else active_geometry()
    geometry = geometry or "q4_lite"
    disk_needed = 400_000_000 if choice != "build" else 4_000_000_000
    cuda_note = ""
    if can_build and _cuda_download_needed(gpus):
        cuda_note = strata_cuda.DOWNLOAD_NOTE
        disk_needed += strata_cuda.TOOLS_DISK_BYTES
        if choice == "build":
            reason = f"{reason} {cuda_note}".strip()
    return {
        "ok": not problems,
        "can_install": not install_problems,
        "problems": problems,
        "licence": LICENCE,
        "repo": f"https://github.com/{REPO}",
        "installed": bool(binary),
        "version": installed_version(),
        "vision_available": bool(vision_status().get("available")),
        "vision": vision_status(),
        "gpus": gpus,
        "cpu_features": sorted(host.cpu_features())[:24],
        "cuda_flavour": ("cuda13" if host.driver_major(gpus) >= 580 else "cuda12") if gpus else "",
        "disk_needed_bytes": disk_needed,
        "disk_free_bytes": host.disk_free_bytes(root()),
        "source_build": can_build,
        "engine_choice": choice,
        "engine_reason": reason,
        "cuda_tools_note": cuda_note,
        "isa_floor": floor,
        "cuda_archs": archs,
        "missing_tools": tools,
        "build_jobs": build_jobs(),
        "job": install.public_job(_JOB),
        "prepare": install.public_job(_PREPARE),
        "defaults": DEFAULTS,
        "fields": ["context", "parallel", "strata_vision", "strata_kv", "strata_layer_split",
                   "strata_vram_reserve_mib", "strata_vram_reserve_later_mib", "strata_spec", "strata_tp"],
        "packs": pack_usage(),
        "geometry": geometry,
        "geometries": _built_geometries(),
        "q4_lite": "q4" in str(geometry),
        "vram_reserve_per_gpu": False,
        "vram_reserve_note": _vram_reserve_note(geometry),
        "tp_supported": tp_flag_supported(),
        "tp_issue": TP_ISSUE,
        "rollback_available": _previous_on_disk(),
        "start_failed_after_update": (root() / "JUST_UPDATED").is_file(),
        "prepare_again": (
            "Prepare needs running again after this Strata update."
            if (root() / "PREPARE_AGAIN").is_file()
            else "Prepare needs running again for a saved config that does not name this model path."
        ),
        "previous_version": (root() / "PREVIOUS").read_text(encoding="utf-8").strip() if (root() / "PREVIOUS").is_file() else "",
    }


def _sm120(gpus: list[dict[str, Any]] | None = None) -> bool:
    cards = gpus if gpus is not None else host.nvidia_gpus()
    for card in cards:
        try:
            if float(card.get("compute_cap") or 0) >= 12.0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _cuda_download_needed(gpus: list[dict[str, Any]] | None = None) -> bool:
    cards = gpus if gpus is not None else host.nvidia_gpus()
    if not cards or host.linux_asset_arch() != "linux-x86_64":
        return False
    return strata_cuda.find_cuda_compiler(root(), host.driver_major(cards), _sm120(cards)) is None


def pack_usage() -> dict[str, Any]:
    folder = data_dir()
    total = 0
    if folder.is_dir():
        for path in folder.rglob("*"):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except OSError:
                    continue
    return {"path": str(folder), "bytes": total}


def preflight(runtime: Any) -> Path:
    binary = find_binary()
    if not binary:
        raise HTTPException(status_code=400, detail="Strata is not installed. Install it from the server's Engine setting.")
    req = requirements()
    if not req["ok"]:
        raise HTTPException(status_code=400, detail="This host cannot run Strata: " + " ".join(req["problems"]))
    model = Path(getattr(runtime, "model", "") or "")
    if not model.exists():
        raise HTTPException(status_code=400, detail="Choose a Strata model file or folder that exists.")
    if getattr(runtime, "rpc_endpoints", None) or (getattr(runtime, "config", None) or {}).get("rpc_workers"):
        raise HTTPException(status_code=400, detail="Cluster (RPC) splitting is llama.cpp only.")
    if not prepared_config(runtime):
        raise HTTPException(status_code=400, detail="Prepare this model with Strata first. The Prepare model step writes the run config.")
    source = prepared_config(runtime)
    exe = ""
    if source:
        try:
            exe = str(json.loads(source.read_text(encoding="utf-8")).get("exe") or "")
        except (OSError, ValueError):
            exe = ""
    geometry = geometry_of(exe) if exe else "q4_lite"
    if not geometry and needs_built_engine():
        raise HTTPException(status_code=400, detail="This model's Strata engine can't be built by Anvil yet, and the ready-made one needs AVX2.")
    engine = built_engine(geometry) if geometry else None
    if engine and not _build_fits(engine):
        engine = None
    if engine is None and needs_built_engine():
        raise HTTPException(status_code=400, detail=f"This model needs the {geometry or 'q4_lite'} Strata engine built for this machine. Build Strata for this machine first.")
    return binary


def _cfg(runtime: Any) -> dict[str, Any]:
    return dict(getattr(runtime, "config", None) or {})


def _gpus_for(runtime: Any) -> list[int]:
    from backend.licensing.gate import feature_allowed

    cfg = _cfg(runtime)
    raw = str(cfg.get("gpu_assignment") or getattr(runtime, "gpu_assignment", "") or "auto")
    if not feature_allowed("multi_gpu"):
        gpus = host.nvidia_gpus()
        return [int(gpus[0]["index"])] if gpus else [0]
    if raw in {"", "auto", "all", "split"}:
        gpus = host.nvidia_gpus()
        return [int(g["index"]) for g in gpus] or [0]
    out = []
    for part in raw.split(","):
        try:
            out.append(int(part))
        except ValueError:
            continue
    return out or [0]


def resolve_model_path(model: str) -> Path | None:
    """Turn what the UI sends into the model's real file.

    Accepts an absolute path, a path relative to a configured models folder
    (for example ``ornith-ai/Model.gguf``), or a Library model id. Returns the
    resolved path when the file or folder exists, otherwise None.
    """
    text = str(model or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    if not text:
        return None
    raw = Path(text).expanduser()
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(Path.cwd() / raw)
        try:
            from backend.config import default_models_dir, get_folders

            candidates.append(Path(default_models_dir()) / raw)
            for folder in get_folders():
                candidates.append(Path(str(folder.get("path") or "")).expanduser() / raw)
        except Exception:  # noqa: BLE001
            pass
    for candidate in candidates:
        try:
            if candidate.exists():
                return candidate.resolve()
        except OSError:
            continue
    if "/" not in text and "\\" not in text and not raw.suffix:
        try:
            from backend.models.scanner import library_path_for_id, scan_all_models

            found_path = library_path_for_id(text)
            if not found_path:
                for item in scan_all_models():
                    if str(item.get("id") or "") == text:
                        found_path = str(item.get("path") or "")
                        break
            if found_path:
                found = Path(found_path)
                if found.exists():
                    return found.resolve()
        except Exception:  # noqa: BLE001
            pass
    return None


def _resolved_model_text(model: str) -> str:
    found = resolve_model_path(model)
    if found is not None:
        return str(found)
    try:
        return str(Path(model).expanduser().resolve())
    except OSError:
        return str(model)


def _model_key_for(resolved: str) -> str:
    import hashlib

    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:24]


def _model_key(model: str) -> str:
    return _model_key_for(_resolved_model_text(model))


def prepared_dir(model: str) -> Path:
    return root() / "prepared" / _model_key(model)


def prepared_config(runtime: Any) -> Path | None:
    model = str(getattr(runtime, "model", "") or "")
    wanted = _resolved_model_text(model)
    folder = root() / "prepared" / _model_key_for(wanted)
    marker = folder / "run.json"
    meta = folder / "model.txt"
    if marker.is_file() and meta.is_file() and meta.read_text(encoding="utf-8").strip() == wanted:
        return marker
    if marker.is_file() and not meta.is_file() and not _config_names_other_model(marker, wanted):
        meta.write_text(wanted, encoding="utf-8")
        return marker
    return None


_SHARD_SUFFIX = re.compile(r"-\d{5}-of-\d{5}(?=\.gguf$)", re.IGNORECASE)


def _path_forms(text: str) -> list[str]:
    forms = [text]
    try:
        resolved = str(Path(text).expanduser().resolve())
    except OSError:
        resolved = text
    if resolved not in forms:
        forms.append(resolved)
    return forms


def _model_key_name(text: str) -> str:
    return _SHARD_SUFFIX.sub("", Path(text).name).lower()


def _same_model_path(text: str, wanted: str) -> bool:
    wanted_forms = set(_path_forms(wanted))
    wanted_names = {_model_key_name(item) for item in wanted_forms}
    for form in _path_forms(text):
        if form in wanted_forms or form == wanted:
            return True
        if _model_key_name(form) and _model_key_name(form) in wanted_names:
            return True
    return False


def _prepared_trunk(text: str) -> bool:
    for form in _path_forms(text):
        path = Path(form)
        if path.name.lower().startswith("trunk"):
            return True
        if any(part.lower() == "prepared" for part in path.parts):
            return True
    return False


def _config_paths(cfg: dict[str, Any], *, include_native: bool) -> list[str]:
    found = [cfg.get("model_path"), cfg.get("model"), cfg.get("gguf")]
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    flags = ("--model", "--ple-gguf", "--native") if include_native else ("--model", "--ple-gguf")
    for flag in flags:
        if flag in args:
            idx = args.index(flag)
            if idx + 1 < len(args):
                found.append(args[idx + 1])
    return [str(item).strip() for item in found if str(item or "").strip()]


def _config_names_other_model(path: Path, wanted: str) -> bool:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    candidates = _config_paths(cfg, include_native=False)
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    if "--native" in args:
        idx = args.index("--native")
        if idx + 1 < len(args):
            native = str(args[idx + 1]).strip()
            if native.lower().endswith(".gguf") and not _prepared_trunk(native):
                candidates.append(native)
    for text in candidates:
        if not text.lower().endswith(".gguf"):
            continue
        if not _same_model_path(text, wanted):
            return True
    return False


def _config_has_exe(path: Path) -> bool:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(isinstance(cfg, dict) and str(cfg.get("exe") or "").strip())


def _config_matches_model(path: Path, wanted: str) -> bool:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    for text in _config_paths(cfg, include_native=True):
        if _prepared_trunk(text):
            continue
        if _same_model_path(text, wanted):
            return True
    return False


def prepared_needs_rerun(runtime: Any) -> bool:
    model = str(getattr(runtime, "model", "") or "")
    folder = prepared_dir(model)
    marker = folder / "run.json"
    return marker.is_file() and prepared_config(runtime) is None


def _set_arg(args: list[Any], flag: str, value: str | None) -> None:
    while flag in args:
        idx = args.index(flag)
        del args[idx]
        if idx < len(args) and not str(args[idx]).startswith("-"):
            del args[idx]
    if value is not None:
        args.extend([flag, value])


def _reserve_by_gpu(user: dict[str, Any]) -> dict[str, int]:
    raw = user.get("strata_vram_reserve_by_gpu") or user.get("strataVramReserveByGpu") or {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int] = {}
    for key, value in raw.items():
        try:
            idx = str(int(key))
            mib = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= mib <= 65536:
            out[idx] = mib
    return out


def _vision_section(cfg: dict[str, Any], runtime: Any, vision: str) -> dict[str, Any] | None:
    helper = find_vision_binary()
    if helper is None:
        return None
    previous = cfg.get("vision") if isinstance(cfg.get("vision"), dict) else {}
    mmproj = str(previous.get("mmproj") or "").strip()
    model = str(getattr(runtime, "model", "") or previous.get("model") or "")
    if not mmproj or not Path(mmproj).is_file():
        try:
            from backend.models.gguf_info import find_mmproj

            found = find_mmproj(model) if model else None
            mmproj = str(found) if found else ""
        except Exception:  # noqa: BLE001
            mmproj = ""
    if not mmproj or not Path(mmproj).is_file():
        return None
    gpu = vision != "cpu"
    section = {
        "exe": str(helper),
        "mmproj": mmproj,
        "model": model,
        "gpu": gpu,
        "device": "gpu" if gpu else "cpu",
    }
    if previous.get("max_tokens"):
        section["max_tokens"] = previous.get("max_tokens")
    return section


def _previous_on_disk() -> bool:
    previous = ""
    try:
        previous = (root() / "PREVIOUS").read_text(encoding="utf-8").strip()
    except OSError:
        previous = ""
    return bool(previous) and (root() / "versions" / previous).is_dir()


def _help_text(binary: Path) -> str:
    import subprocess

    try:
        stamp = f"{binary.resolve()}:{binary.stat().st_mtime}"
    except OSError:
        return ""
    cached = _HELP_CACHE.get(stamp)
    if cached is not None:
        return cached
    text = ""
    for args in ([str(binary), "--help"], [str(binary), "serve", "--help"]):
        try:
            proc = subprocess.run(args, capture_output=True, text=True, timeout=8, check=False, env=vision_env())
        except (OSError, subprocess.SubprocessError):
            continue
        text += "\n" + (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "--tp" in text:
            break
    _HELP_CACHE[stamp] = text
    return text


def tp_flag_supported(exe: str = "") -> bool:
    candidates: list[Path] = []
    if exe:
        path = Path(exe)
        if path.is_file():
            candidates.append(path)
    binary = find_binary()
    if binary:
        candidates.append(binary)
    version = installed_version()
    if version:
        folder = root() / "versions" / version
        if folder.is_dir():
            candidates.extend(sorted(folder.rglob("strata"))[:8])
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen or not path.is_file():
            continue
        seen.add(key)
        if re.search(r"(^|[\s,])--tp([\s=,]|$)", _help_text(path)):
            return True
    return False


def _tp_choice(user: dict[str, Any]) -> str:
    text = str(user.get("strata_tp") or DEFAULTS["strata_tp"]).strip().lower()
    if text in {"off", "0", "1"}:
        return "1"
    if text in {"auto", "2"}:
        return text
    return "1"


def _engine_exe(runtime: Any) -> str:
    try:
        source = prepared_config(runtime)
        if source and source.is_file():
            return str(json.loads(source.read_text(encoding="utf-8")).get("exe") or "")
    except (OSError, ValueError, TypeError):
        return ""
    return ""


def _apply_tp(args: list[Any], cfg: dict[str, Any], user: dict[str, Any]) -> None:
    choice = _tp_choice(user)
    cfg["strata_tp"] = choice
    exe = str(cfg.get("anvil_original_exe") or cfg.get("exe") or "")
    if not tp_flag_supported(exe):
        while "--tp" in args:
            idx = args.index("--tp")
            del args[idx]
            if idx < len(args) and not str(args[idx]).startswith("-"):
                del args[idx]
        return
    _set_arg(args, "--tp", choice)


def _q4_reserve(reserve: int, later: int, by_gpu: dict[str, int], gpus: list[int]) -> int:
    values = [int(reserve), int(later)]
    for gpu in gpus:
        if str(gpu) in by_gpu:
            values.append(int(by_gpu[str(gpu)]))
    values.extend(int(value) for value in by_gpu.values())
    return max(values) if values else int(reserve)


def _vram_reserve_note(geometry: str = "") -> str:
    geometry = geometry or active_geometry() or "q4_lite"
    if "q4" in str(geometry):
        return (
            "q4-lite takes one VRAM reserve for every GPU. Per-card fields are not passed to this engine. "
            "Anvil uses the largest saved reserve."
        )
    return "Strata takes one reserve for the first GPU and one for later GPUs. A separate value for every card is saved, and the first and later values are passed to the engine."


def note_start_failure(error: str) -> str:
    """If a start fails after an update and the previous version is still on disk, say so."""
    if not (root() / "JUST_UPDATED").is_file() or not _previous_on_disk():
        return error
    previous = (root() / "PREVIOUS").read_text(encoding="utf-8").strip()
    hint = f" Roll back Strata to {previous}."
    if hint.strip() in error:
        return error
    return (error or "Strata failed to start.") + hint


def clear_update_marker() -> None:
    marker = root() / "JUST_UPDATED"
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        return


def overlay_config(base: dict[str, Any], runtime: Any) -> dict[str, Any]:
    """Copy Strata's run config and apply only the user's Anvil settings."""
    cfg = json.loads(json.dumps(base))
    user = _cfg(runtime)
    args = list(cfg.get("args") or [])
    context = int(getattr(runtime, "context", 0) or user.get("context") or 0)
    if context:
        _set_arg(args, "--max-context", str(context))
        cfg["max_context"] = context
    kv = str(user.get("strata_kv") or "").strip()
    if kv:
        _set_arg(args, "--kv", kv)
    reserve = _int_setting(user, "strata_vram_reserve_mib", DEFAULTS["strata_vram_reserve_mib"])
    later = _int_setting(user, "strata_vram_reserve_later_mib", DEFAULTS["strata_vram_reserve_later_mib"])
    by_gpu = _reserve_by_gpu(user)
    gpus = _gpus_for(runtime)
    if by_gpu:
        first = str(gpus[0]) if gpus else "0"
        reserve = int(by_gpu.get(first, reserve))
        later_vals = [int(by_gpu[str(gpu)]) for gpu in gpus[1:] if str(gpu) in by_gpu]
        if later_vals:
            later = later_vals[0]
        cfg["vram_reserve_by_gpu"] = {str(gpu): int(by_gpu.get(str(gpu), reserve if gpu == gpus[0] else later)) for gpu in gpus}
    _set_arg(args, "--vram-reserve-mib", str(reserve))
    exe = str(cfg.get("anvil_original_exe") or cfg.get("exe") or "").lower()
    q4 = "q4-lite" in exe or "q4_lite" in exe
    if q4:
        _set_arg(args, "--vram-reserve-later-mib", None)
        applied = _q4_reserve(reserve, later, by_gpu, gpus)
        _set_arg(args, "--vram-reserve-mib", str(applied))
        cfg["vram_reserve_applied_mib"] = applied
        if by_gpu and gpus:
            # q4-lite takes one reserve. Pass the largest saved card value and record every card.
            cfg["vram_reserve_by_gpu"] = {str(gpu): int(by_gpu.get(str(gpu), applied)) for gpu in gpus}
    else:
        _set_arg(args, "--vram-reserve-later-mib", str(later))
    _apply_tp(args, cfg, user)
    cfg["gpu"] = _gpus_for(runtime)
    cfg["parallel"] = int(user.get("parallel") or getattr(runtime, "parallel", 1) or 1)
    cfg["model_name"] = getattr(runtime, "model_name", "") or cfg.get("model_name") or Path(str(runtime.model)).stem
    split = str(user.get("strata_layer_split") or "").strip()
    if split:
        cfg["layer_split"] = split
        _set_arg(args, "--layer-split", split)
    spec = str(user.get("strata_spec") or DEFAULTS["strata_spec"])
    if spec in {"none", "off"}:
        cfg["mtp"] = False
        _set_arg(args, "--spec", None)
    elif spec == "drafting":
        cfg["mtp"] = True
        if "--spec" not in args:
            _set_arg(args, "--spec", "2")
    elif spec == "mtp":
        cfg["mtp"] = True
    vision = str(user.get("strata_vision") or DEFAULTS["strata_vision"]).strip().lower()
    if vision in {"", "off", "no", "none", "false", "0"}:
        cfg.pop("vision", None)
        while "--vision" in args:
            args.remove("--vision")
    else:
        section = _vision_section(cfg, runtime, vision)
        if section:
            cfg["vision"] = section
            if "--vision" not in args:
                args.append("--vision")
        else:
            cfg.pop("vision", None)
            while "--vision" in args:
                args.remove("--vision")
    thinking_on = bool(getattr(runtime, "thinking", user.get("thinking", True)))
    flags = getattr(runtime, "enabled_capabilities", None) or user.get("enabled_capabilities") or {}
    if isinstance(flags, dict) and flags.get("Thinking") is False:
        thinking_on = False
    raw_budget = getattr(runtime, "thinking_budget", None)
    if raw_budget is None:
        raw_budget = user.get("thinking_budget", -1)
    try:
        budget = int(raw_budget)
    except (TypeError, ValueError):
        budget = -1
    if thinking_on and budget > 0 and supports_reasoning_budget():
        cfg["reasoning_budget_tokens"] = budget
    else:
        cfg.pop("reasoning_budget_tokens", None)
    cfg["args"] = args
    cfg.pop("api_key", None)
    return cfg


def write_profile(runtime: Any) -> Path:
    source = prepared_config(runtime)
    if not source:
        raise HTTPException(status_code=400, detail="Prepare this model with Strata first.")
    base = json.loads(source.read_text(encoding="utf-8"))
    if not base.get("exe"):
        raise HTTPException(status_code=400, detail="The prepared Strata config has no engine path. Run Prepare model again.")
    original_exe = str(base.get("exe") or "")
    profile = overlay_config(base, runtime)
    geometry = geometry_of(original_exe)
    if not geometry and needs_built_engine():
        raise HTTPException(status_code=400, detail="This model's Strata engine can't be built by Anvil yet, and the ready-made one needs AVX2.")
    engine = built_engine(geometry) if geometry else None
    if engine and _build_fits(engine):
        profile["exe"] = str(engine.resolve())
        profile["anvil_original_exe"] = original_exe
    elif needs_built_engine():
        raise HTTPException(status_code=400, detail=f"This model needs the {geometry} Strata engine built for this machine. Build Strata for this machine first.")
    folder = root() / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{getattr(runtime, 'id', 'server')}.json"
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return path


def build_command(binary: Path, runtime: Any, api_key: str | None, host_bind: str) -> list[str]:
    profile = write_profile(runtime)
    if not api_key:
        host_bind = "127.0.0.1"
    return [
        str(binary), "serve",
        "--profile", str(profile),
        "--host", host_bind,
        "--port", str(int(runtime.port)),
    ]


def env_for(binary: Path, base: dict[str, str], runtime: Any | None = None) -> dict[str, str]:
    env = dict(base)
    env.pop("LLAMA_API_KEY", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("HIP_VISIBLE_DEVICES", None)
    env.pop("GGML_VK_VISIBLE_DEVICES", None)
    if runtime is not None:
        from backend.inference_key import active_key

        key = active_key()
        if key:
            env["STRATA_API_KEY"] = key
        else:
            env.pop("STRATA_API_KEY", None)
    env["PATH"] = str(binary.parent) + os.pathsep + env.get("PATH", "")
    env["STRATA_DATA_DIR"] = str(data_dir())
    libs = cuda_lib_dirs()
    if libs:
        current = env.get("LD_LIBRARY_PATH") or ""
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(binary.parent)] + libs + ([current] if current else []))
    helper = find_vision_binary()
    if helper:
        ensure_vision_libs(helper)
    if runtime is not None and not tp_flag_supported(_engine_exe(runtime)):
        choice = _tp_choice(_cfg(runtime))
        if choice == "1":
            env["STRATA_TP"] = "1"
        elif choice == "2":
            env["STRATA_TP"] = "2"
    return env


def health_ok(response: httpx.Response) -> bool:
    if response.status_code != 200:
        return False
    try:
        data = response.json()
    except ValueError:
        return False
    return bool(isinstance(data, dict) and data.get("loaded") is True)


def metrics_url(runtime: Any) -> str:
    return f"http://127.0.0.1:{int(runtime.port)}/metrics"


def _launch_flags(runtime_or_body: dict[str, Any], model: str) -> list[str]:
    vision = str(runtime_or_body.get("strata_vision") or runtime_or_body.get("vision") or DEFAULTS["strata_vision"]).strip().lower()
    if vision in {"", "no", "none", "false", "0"}:
        vision = "off"
    spec = str(runtime_or_body.get("strata_spec") or runtime_or_body.get("spec") or DEFAULTS["strata_spec"])
    kv = str(runtime_or_body.get("strata_kv") or runtime_or_body.get("kv") or DEFAULTS["strata_kv"])
    context = int(runtime_or_body.get("context") or 0)
    flags = [
        "--model-path", model,
        "--data-dir", str(data_dir()),
        "--yes", "--no-tui",
        "--vision", "off" if vision == "off" else vision,
        "--kv", kv,
    ]
    if context:
        flags.extend(["--context", str(context)])
    if spec in {"none", "off"}:
        flags.extend(["--mtp", "off", "--drafting", "off"])
    elif spec == "drafting":
        flags.extend(["--mtp", "auto", "--drafting", "auto"])
    else:
        flags.extend(["--mtp", "on", "--drafting", "mtp"])
    return flags


def _plan_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        return {}
    try:
        data, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _plan_architecture(data: dict[str, Any]) -> str:
    plan = data.get("plan") if isinstance(data.get("plan"), dict) else {}
    meta = plan.get("metadata") if isinstance(plan.get("metadata"), dict) else {}
    return str(meta.get("architecture") or "").strip()


def _plan_problem(data: dict[str, Any], text: str) -> str:
    """Short reason from a Strata plan that says the model cannot be used."""
    plan = data.get("plan") if isinstance(data.get("plan"), dict) else {}
    reasons: list[str] = []
    for item in plan.get("plain_issues") or []:
        if str(item).strip():
            reasons.append(str(item).strip())
    error = data.get("error")
    if not reasons and isinstance(error, dict) and error.get("message"):
        reasons.append(str(error["message"]).strip())
    if not reasons:
        for item in plan.get("messages") or []:
            if str(item).strip():
                reasons.append(str(item).strip())
    if not reasons:
        lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("{")]
        if lines:
            reasons.append(lines[-1])
    seen: list[str] = []
    for reason in reasons:
        if reason not in seen:
            seen.append(reason)
    return "; ".join(seen[:3])[:400]


def _plan_unsupported(data: dict[str, Any]) -> bool:
    plan = data.get("plan") if isinstance(data.get("plan"), dict) else {}
    blob = json.dumps(data).lower()
    issues = " ".join(str(item) for item in (plan.get("issues") or [])).lower()
    return "unsupported_architecture" in issues or "not supported by the strata engine" in blob


async def plan_model(model: str, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    binary = find_binary()
    if not binary:
        return {"ok": False, "detail": "Strata is not installed."}
    if not str(model or "").strip():
        return {"ok": False, "detail": "Choose a model first."}
    path = resolve_model_path(model)
    if path is None:
        return {"ok": False, "detail": f"Model path does not exist: {model}"}
    target = str(path)
    settings = settings or {}
    import_proc = await asyncio.create_subprocess_exec(
        str(binary), "models", "import", target, "--plan", "--output", "json",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    import_out, _ = await import_proc.communicate()
    launch_cmd = [str(binary), "launch", "--plan", "--output", "json", *_launch_flags(settings, target)]
    launch_proc = await asyncio.create_subprocess_exec(
        *launch_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    launch_out, _ = await launch_proc.communicate()
    import_text = (import_out or b"").decode("utf-8", "replace")
    launch_text = (launch_out or b"").decode("utf-8", "replace")
    import_data = _plan_json(import_text)
    launch_data = _plan_json(launch_text)
    disk = _disk_from_plan(launch_text) or _disk_from_plan(import_text)
    result: dict[str, Any] = {
        "ok": True,
        "path": target,
        "import_plan": import_text[-6000:],
        "launch_plan": launch_text[-6000:],
        "disk_needed_bytes": disk,
        "disk_free_bytes": host.disk_free_bytes(data_dir()),
        "note": "Strata preparation may write a trunk view and a pack for this model. The original GGUF stays in place.",
    }
    architecture = _plan_architecture(import_data)
    if architecture:
        result["architecture"] = architecture
    launch_plan = launch_data.get("plan") if isinstance(launch_data.get("plan"), dict) else {}
    launch_model = launch_plan.get("model") if isinstance(launch_plan.get("model"), dict) else {}
    family = str(launch_model.get("family") or launch_plan.get("family") or "").strip()
    if family:
        result["family"] = family
    failed = [data for data in (import_data, launch_data) if data and data.get("ok") is False]
    if failed:
        unsupported = any(_plan_unsupported(data) for data in failed)
        source = import_data if import_data.get("ok") is False else launch_data
        reason = _plan_problem(source, import_text if source is import_data else launch_text)
        if not reason and source is not launch_data:
            reason = _plan_problem(launch_data, launch_text)
        if unsupported:
            detail = "Model not supported by Strata"
            if architecture:
                detail += f" (GGUF architecture: {architecture})"
            if reason:
                detail += f": {reason}"
            result.update(ok=False, detail=detail, unsupported=True)
        else:
            # Strata's plan can refuse a model it can still prepare (for example a
            # custom Qwen4 quant: "this is not a model size Strata knows").
            # Warn, but let the user confirm and let prepare try.
            result.update(ok=True, unsupported=False, warning=f"Strata's plan reported: {reason}" if reason else "Strata's plan reported a problem with this model.")
    elif not import_data and not launch_data:
        result.update(ok=False, detail="Strata did not return a plan for this model.")
    return result


def _disk_from_plan(text: str) -> int:
    try:
        data = json.loads(text[text.find("{"):] if "{" in text else text)
    except ValueError:
        return 0
    for key in ("disk_bytes", "needed_bytes", "download_bytes"):
        if isinstance(data, dict) and data.get(key):
            try:
                return int(data[key])
            except (TypeError, ValueError):
                pass
    download = data.get("plan", {}).get("download") if isinstance(data, dict) and isinstance(data.get("plan"), dict) else None
    if isinstance(download, dict):
        try:
            gb = float(download.get("gb") or 0)
        except (TypeError, ValueError):
            gb = 0.0
        if gb > 0:
            return int(gb * 1_000_000_000)
    return 0


def _strata_user_dirs() -> list[Path]:
    """Where Strata keeps per-user run configs: setup's install folder and launch's own folder."""
    home = Path.home()
    if os.name == "nt":
        local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
        return [local / "Strata" / "install", local / "Strata" / "launch"]
    data_home = Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share")
    state_home = Path(os.environ.get("XDG_STATE_HOME") or home / ".local" / "state")
    return [data_home / "strata" / "install", state_home / "strata" / "launch"]


def _find_written_config(model: str = "", since: float | None = None) -> Path | None:
    """Newest Strata run config for this model.

    Strata v0.2.42 writes setup configs to ~/.local/share/strata/install/strata-<model>.json
    and launch configs to ~/.local/state/strata/launch/<name>.json, so both are searched
    beside Anvil's own Strata folders. With a model, only configs that name it are used,
    and with `since`, only configs written or updated during this prepare.
    """
    found: list[Path] = []
    for folder in (data_dir(), root()):
        if folder.is_dir():
            found.extend(folder.rglob("strata-*.json"))
    for folder in _strata_user_dirs():
        if folder.is_dir():
            found.extend(folder.glob("*.json"))
    wanted = _resolved_model_text(model) if model else ""
    candidates: list[Path] = []
    for path in dict.fromkeys(found):
        if (
            not path.is_file()
            or path.name.endswith(".bak")
            or path.name.endswith(".shared-settings.json")
            or path.name.endswith(".choices.json")
        ):
            continue
        try:
            if since is not None and path.stat().st_mtime < since:
                continue
        except OSError:
            continue
        if not _config_has_exe(path):
            continue
        if wanted and not _config_matches_model(path, wanted):
            continue
        candidates.append(path)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _free_prepare_port() -> int:
    """A free local port for `strata launch` during prepare, never 8080 (Anvil's own port)."""
    import socket

    avoid = {8080}
    try:
        from backend.runner.manager import running_servers

        avoid.update(int(item.port) for item in running_servers(include_diffusion=True) if getattr(item, "port", None))
    except Exception:  # noqa: BLE001
        pass
    for _ in range(20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in avoid:
            return port
    raise RuntimeError("Could not find a free port for Strata prepare.")


async def _prepare(model: str, settings: dict[str, Any]) -> None:
    _PREPARE.update(state="running", stage="Preparing model", progress=0, error="", log=[], started_at=time.time())
    try:
        binary = find_binary()
        if not binary:
            raise RuntimeError("Strata is not installed.")
        found = resolve_model_path(model)
        if found is None:
            raise RuntimeError(f"Model path does not exist: {model}")
        model = str(found)
        plan = await plan_model(model, settings)
        if plan.get("ok") is False:
            raise RuntimeError(str(plan.get("detail") or "Strata cannot prepare this model."))
        install.log_line(_PREPARE, plan.get("note") or "")
        if plan.get("warning"):
            install.log_line(_PREPARE, str(plan["warning"]))
        needed = int(plan.get("disk_needed_bytes") or 0)
        install.require_space(data_dir(), needed, _PREPARE)
        data_dir().mkdir(parents=True, exist_ok=True)
        # Strata v0.2.42 has no prepare-only mode: launch writes the pack and run config,
        # then starts serving on --port (default 8080, which Anvil itself uses).
        # Use a free port so that start does not fail with "Port 8080 is already in use".
        port = _free_prepare_port()
        started = time.time() - 2
        cmd = [str(binary), "launch", *_launch_flags(settings, model), "--port", str(port)]
        install.log_line(_PREPARE, " ".join(cmd))
        launch_error: Exception | None = None
        try:
            await install.run_logged(cmd, _PREPARE, keep_prefixes=("strata:",))
        except Exception as exc:  # noqa: BLE001
            launch_error = exc
        # launch --no-tui starts a background server; stop it so Anvil owns serving.
        try:
            await install.run_logged([str(binary), "launch", "--stop", "--data-dir", str(data_dir())], _PREPARE, keep_prefixes=("strata:",))
        except Exception as exc:  # noqa: BLE001
            install.log_line(_PREPARE, f"Could not stop the Strata launch server: {exc}")
        # If the start failed after Strata wrote this model's run config, the model is prepared.
        written = _find_written_config(model, since=started if launch_error else None)
        if launch_error and not written:
            raise launch_error
        if launch_error:
            install.log_line(_PREPARE, f"Strata reported: {launch_error}. Its run config for this model was written, so prepare continues.")
        if not written:
            written = _find_written_config(model)
        if not written:
            raise RuntimeError("Strata finished but wrote no run config.")
        dest = prepared_dir(model)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(written, dest / "run.json")
        resolved = _resolved_model_text(model)
        (dest / "model.txt").write_text(resolved, encoding="utf-8")
        cfg = json.loads((dest / "run.json").read_text(encoding="utf-8"))
        if not cfg.get("exe"):
            raise RuntimeError("Strata's run config has no exe path.")
        _PREPARE.update(state="done", stage="Prepared", progress=100, finished_at=time.time())
        invalidate_prepared_sizes()
        try:
            from backend.models.scanner import invalidate_library_cache

            invalidate_library_cache()
        except Exception:  # noqa: BLE001
            pass
        (root() / "PREPARE_AGAIN").unlink(missing_ok=True)
        install.log_line(_PREPARE, f"Saved run config from {written}")
    except Exception as exc:  # noqa: BLE001
        _PREPARE.update(state="error", error=str(exc)[:400], finished_at=time.time())
        install.log_line(_PREPARE, f"Prepare failed: {exc}")


def _engine_busy(engine: str) -> str:
    from backend.runner.manager import running_servers

    if _JOB.get("state") == "running" or _PREPARE.get("state") == "running":
        return "An install or model prepare is already running."
    for item in running_servers():
        if str((item.config or {}).get("engine") or "") == engine and item.status in {"running", "starting", "loading"}:
            return f"{item.name or item.id} is using {engine}. Stop it first."
    return ""


async def _latest_release() -> dict[str, Any]:
    from backend.net_proxy import client_kwargs

    async with httpx.AsyncClient(timeout=30, follow_redirects=True, **client_kwargs()) as client:
        from backend.updater.anvil import _headers

        resp = await client.get(
            f"https://api.github.com/repos/{REPO}/releases/latest",
            headers=_headers(),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"GitHub release lookup failed ({resp.status_code}): {resp.text[:200]}")
        return resp.json()


def _checksum_for(name: str, sums: dict[str, str], asset: dict[str, Any]) -> str:
    if sums.get(name):
        return sums[name]
    digest = str(asset.get("digest") or "")
    if digest.lower().startswith("sha256:"):
        return digest.split(":", 1)[1].lower()
    raise RuntimeError(f"No checksum for {name} in SHA256SUMS.txt or the release digest.")


async def _install(source_build: bool = False, latest: bool = False) -> None:
    _JOB.update(state="running", stage="Finding the latest release", progress=0, error="", log=[], started_at=time.time())
    staging = None
    try:
        req = requirements()
        choice = req.get("engine_choice")
        if choice == "unsupported":
            raise RuntimeError(req.get("engine_reason") or "This CPU cannot run Strata.")
        want_build = source_build or choice == "build"
        if want_build:
            tools = missing_build_tools()
            if tools:
                raise RuntimeError("Missing build tools: " + ", ".join(tools) + ". Install those packages, then build again.")
            if not cuda_archs():
                raise RuntimeError("No NVIDIA card of compute capability 7.5 or newer is available for a Strata build.")
        install.require_space(root(), int(req["disk_needed_bytes"]), _JOB)
        installed_tag = (root() / "VERSION").read_text(encoding="utf-8").strip() if (root() / "VERSION").is_file() else ""
        if latest or not find_binary() or not want_build:
            tag, staging = await _stage_prebuilt()
        else:
            tag = installed_tag
            if not tag:
                raise RuntimeError("Strata is not installed yet.")
        if want_build:
            geometries = _built_geometries() if installed_tag else [_geometry_to_build()]
            dest_parent = staging if staging is not None else root() / "versions" / tag
            for geometry in geometries:
                if not geometry:
                    raise RuntimeError("This model's Strata engine can't be built by Anvil yet, and the ready-made one needs AVX2.")
                await _build_engine(tag, geometry, dest_parent)
        if staging is not None:
            _activate_version(tag, staging)
            staging = None
        _apply_think_patch()
        try:
            _self_test_installed()
        except Exception as exc:  # noqa: BLE001
            if _previous_on_disk():
                previous = rollback_version()
                raise RuntimeError(
                    f"The new Strata version failed its startup check ({exc}). Strata was rolled back to {previous}."
                ) from exc
            raise
        _JOB.update(state="done", stage="Installed", progress=100, finished_at=time.time())
    except asyncio.CancelledError:
        if staging is not None:
            install.wipe(staging)
        _JOB.update(state="error", error="Build cancelled.", finished_at=time.time())
        raise
    except Exception as exc:  # noqa: BLE001
        if staging is not None:
            install.wipe(staging)
        _JOB.update(state="error", error=str(exc)[:400], finished_at=time.time())
        install.log_line(_JOB, f"Install failed: {exc}")


async def _stage_prebuilt() -> tuple[str, Path]:
    from backend.net_proxy import client_kwargs

    arch = host.linux_asset_arch()
    if not arch:
        raise RuntimeError("No Strata control package for this CPU architecture.")
    rel = await _latest_release()
    tag = str(rel.get("tag_name") or "")
    assets = {str(a.get("name")): a for a in rel.get("assets") or []}
    sums: dict[str, str] = {}
    sums_asset = assets.get("SHA256SUMS.txt")
    async with httpx.AsyncClient(timeout=30, follow_redirects=True, **client_kwargs()) as client:
        if sums_asset:
            sums_resp = await client.get(sums_asset["browser_download_url"])
            if sums_resp.status_code != 200:
                raise RuntimeError(f"Could not download SHA256SUMS.txt ({sums_resp.status_code}).")
            sums = install.parse_sha256sums(sums_resp.text)
    control = next((n for n in assets if n.startswith("strata-control-") and n.endswith(f"{arch}.tar.gz")), "")
    if not control:
        raise RuntimeError("This release has no Strata control package for this computer. Choose a source build if you want to compile.")
    root().mkdir(parents=True, exist_ok=True)
    tag = tag or "latest"
    staging = root() / "versions" / f".staging-{tag}"
    tmp = root() / control
    await install.download(assets[control]["browser_download_url"], tmp, _JOB, expected_sha256=_checksum_for(control, sums, assets[control]))
    install.wipe(staging)
    await asyncio.to_thread(install.extract_archive, tmp, staging)
    tmp.unlink(missing_ok=True)
    _verify_binary(staging)
    _apply_think_patch(staging)
    return tag, staging


async def _prebuilt() -> None:
    tag, staging = await _stage_prebuilt()
    _activate_version(tag, staging)


def _geometry_to_build(runtime_exe: str = "") -> str:
    if runtime_exe:
        return geometry_of(runtime_exe)
    prepared = root() / "prepared"
    if prepared.is_dir():
        for marker in prepared.glob("*/run.json"):
            try:
                exe = str(json.loads(marker.read_text(encoding="utf-8")).get("exe") or "")
            except (OSError, ValueError):
                continue
            if exe:
                return geometry_of(exe)
    return "q4_lite"


async def _build_engine(tag: str, geometry: str, dest_parent: Path | None = None) -> Path:
    tools = missing_build_tools()
    if tools:
        raise RuntimeError("Missing build tools: " + ", ".join(tools) + ". Install those packages, then build again.")
    src = root() / "src" / tag
    if not (src / "engine" / "CMakeLists.txt").is_file():
        install.wipe(src)
        src.parent.mkdir(parents=True, exist_ok=True)
        _JOB.update(stage="Downloading source")
        await install.run_logged(["git", "clone", "--depth", "1", "--branch", tag, f"https://github.com/{REPO}.git", str(src)], _JOB)
    try:
        from backend.runner.strata_avx_patch import apply_to_tree

        apply_to_tree(src, lambda text: install.log_line(_JOB, text))
    except Exception as exc:  # noqa: BLE001
        install.log_line(_JOB, f"Strata AVX2 lookup patch skipped: {exc}")
    engine = src / "engine"
    build = root() / "build" / f"{tag}-{geometry}"
    install.wipe(build)
    build.mkdir(parents=True, exist_ok=True)
    floor = cpu_floor()
    archs = cuda_archs()
    gpus = host.nvidia_gpus()
    nvcc = await strata_cuda.ensure_cuda_tools(root(), _JOB, host.driver_major(gpus), _sm120(gpus))
    args = cmake_args(floor, archs, geometry)
    args.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
    tools = nvcc.parent.parent
    owned = tools.parent == root() and tools.name.startswith("cuda-")
    if owned:
        libs = strata_cuda.lib_dirs(tools)
        if libs:
            joined = ";".join(libs)
            args.append(f"-DCMAKE_BUILD_RPATH={joined}")
            args.append(f"-DCMAKE_INSTALL_RPATH={joined}")
    env = os.environ.copy()
    env["PATH"] = str(nvcc.parent) + os.pathsep + env.get("PATH", "")
    env["CUDACXX"] = str(nvcc)
    _JOB.update(stage="Configuring", progress=5)
    await install.run_logged(["cmake", "-S", str(engine), "-B", str(build), *args], _JOB, env=env)
    jobs = str(build_jobs())
    _JOB.update(stage="Compiling", progress=10)
    await install.run_logged(["nice", "-n", "10", "cmake", "--build", str(build), "--parallel", jobs, "--target", "strata"], _JOB, env=env)
    vision_bin = await _build_vision(tag, floor, archs, nvcc, env, jobs)
    binary = build / "strata"
    if not binary.is_file():
        binary = next((p for p in build.rglob("strata") if p.is_file() and os.access(p, os.X_OK)), None)
    if not binary:
        raise RuntimeError("The Strata build finished but no strata engine was found.")
    _JOB.update(stage="Checking", progress=96)
    await _probe_engine(binary)
    parent = dest_parent or (root() / "versions" / tag)
    dest = parent / "built" / geometry
    staging_dest = parent / "built" / f".staging-{geometry}"
    install.wipe(staging_dest)
    staging_dest.mkdir(parents=True, exist_ok=True)
    target = staging_dest / "strata"
    shutil.copy2(binary, target)
    os.chmod(target, 0o755)
    if vision_bin and vision_bin.is_file():
        vision_target = staging_dest / "strata-vision"
        shutil.copy2(vision_bin, vision_target)
        os.chmod(vision_target, 0o755)
    await _probe_engine(target)
    record = {
        "tag": tag,
        "isa_floor": floor,
        "cuda_archs": archs,
        "geometry": geometry,
        "built_at": time.time(),
        "cuda_compiler": str(nvcc),
        "cuda_tools": str(tools) if owned else "",
    }
    (staging_dest / "build.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if dest.exists():
        install.wipe(dest)
    staging_dest.rename(dest)
    install.wipe(build)
    return dest / "strata"


async def _build_vision(tag: str, floor: str, archs: list[str], nvcc: Path, env: dict[str, str], jobs: str) -> Path | None:
    """Build strata-vision from the Strata source tree. A failure is logged; the engine build still finishes."""
    src = root() / "src" / tag / "terminal" / "tools" / "vision"
    if not (src / "CMakeLists.txt").is_file():
        install.log_line(_JOB, "Strata source has no vision helper project; Vision stays unavailable until that helper is present.")
        return None
    build = root() / "build" / f"{tag}-vision"
    install.wipe(build)
    build.mkdir(parents=True, exist_ok=True)
    args = ["-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_VISION_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={';'.join(archs)}", f"-DCMAKE_CUDA_COMPILER={nvcc}"]
    if floor and floor != "avx2":
        args.extend(["-DSTRATA_PORTABLE=OFF", f"-DSTRATA_ISA_FLOOR={floor if floor in {'none', 'avx'} else 'none'}"])
    _JOB.update(stage="Building vision helper")
    try:
        await install.run_logged(["cmake", "-S", str(src), "-B", str(build), *args], _JOB, env=env)
        await install.run_logged(["nice", "-n", "10", "cmake", "--build", str(build), "--parallel", jobs, "--target", "strata-vision"], _JOB, env=env)
    except Exception as exc:  # noqa: BLE001
        install.log_line(_JOB, f"Strata vision helper build failed: {exc}")
        return None
    binary = build / "bin" / "strata-vision"
    if not binary.is_file():
        binary = next((p for p in build.rglob("strata-vision") if p.is_file() and os.access(p, os.X_OK)), None)
    if not binary:
        install.log_line(_JOB, "Strata vision helper build finished but strata-vision was not found.")
        return None
    install.log_line(_JOB, f"Built Strata vision helper at {binary}")
    return binary


def list_prepared() -> list[dict[str, Any]]:
    folder = root() / "prepared"
    items: list[dict[str, Any]] = []
    if not folder.is_dir():
        return items
    for child in sorted(folder.iterdir()):
        if not child.is_dir():
            continue
        marker = child / "run.json"
        if not marker.is_file():
            continue
        model = ""
        meta = child / "model.txt"
        if meta.is_file():
            try:
                model = meta.read_text(encoding="utf-8").strip()
            except OSError:
                model = ""
        total = _prepared_bytes(child)
        name = Path(model).name if model else child.name
        items.append({
            "id": f"strata-prepared:{child.name}",
            "key": child.name,
            "name": f"{name} (Strata prepared)",
            "model": model,
            "path": str(child),
            "bytes": total,
            "size_human": _human_bytes(total),
            "prepared": True,
        })
    return items


_PREPARED_SIZE_CACHE: dict[tuple[str, float], int] = {}


def invalidate_prepared_sizes() -> None:
    _PREPARED_SIZE_CACHE.clear()


def _engine_install_dir(path: Path) -> bool:
    """True for a Strata install directory, which is not part of a model's prepared size."""
    try:
        resolved = path.resolve()
        base = root().resolve()
    except OSError:
        return False
    if not resolved.is_dir():
        return False
    versions = base / "versions"
    return resolved == base or resolved == versions or versions in resolved.parents or resolved in base.parents


def _dir_bytes(folder: Path) -> int:
    total = 0
    stack = [folder]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _prepared_bytes(folder: Path) -> int:
    """Descriptor folder plus every existing file or directory the run config points at."""
    marker = folder / "run.json"
    try:
        stamp = marker.stat().st_mtime
    except OSError:
        stamp = 0.0
    cache_key = (str(marker), stamp)
    cached = _PREPARED_SIZE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    seen: set[str] = set()
    total = 0

    def add(path: Path) -> None:
        nonlocal total
        try:
            resolved = path.expanduser().resolve()
        except OSError:
            return
        key = str(resolved)
        if key in seen or not resolved.exists():
            return
        seen.add(key)
        if resolved.is_file():
            try:
                total += resolved.stat().st_size
            except OSError:
                return
            return
        if resolved.is_dir():
            if _engine_install_dir(resolved):
                return
            total += _dir_bytes(resolved)

    add(folder)
    try:
        cfg = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _PREPARED_SIZE_CACHE[cache_key] = total
        return total

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and ("/" in value or value.endswith((".gguf", ".bin", ".safetensors"))):
            add(Path(value))

    walk(cfg)
    meta = folder / "model.txt"
    if meta.is_file():
        try:
            add(Path(meta.read_text(encoding="utf-8").strip()))
        except OSError:
            pass
    _PREPARED_SIZE_CACHE[cache_key] = total
    return total


def _human_bytes(n: int) -> str:
    value = float(max(0, int(n)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{n} B"


def prepared_in_use(key: str) -> str:
    from backend.runner.manager import running_servers

    folder = root() / "prepared" / key
    model = ""
    meta = folder / "model.txt"
    if meta.is_file():
        try:
            model = meta.read_text(encoding="utf-8").strip()
        except OSError:
            model = ""
    for runtime in running_servers():
        if str((runtime.config or {}).get("engine") or "") != "strata":
            continue
        current = _resolved_model_text(str(runtime.model or ""))
        if model and current == model:
            return runtime.name or runtime.id
        if prepared_dir(str(runtime.model or "")).name == key:
            return runtime.name or runtime.id
    return ""


def delete_prepared(key: str) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Fa-f0-9]{8,64}", str(key or "")):
        raise HTTPException(status_code=400, detail="Unknown prepared model.")
    folder = root() / "prepared" / key
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="That prepared Strata model was not found.")
    busy = prepared_in_use(key)
    if busy:
        raise HTTPException(status_code=409, detail=f"{busy} is using this prepared model. Stop that server first.")
    install.wipe(folder)
    invalidate_prepared_sizes()
    return {"ok": True, "removed": key}


async def _probe_engine(binary: Path) -> None:
    probe = await asyncio.create_subprocess_exec(str(binary), "--version", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        await asyncio.wait_for(probe.communicate(), timeout=30)
    except asyncio.TimeoutError:
        probe.kill()
        await probe.wait()
        raise RuntimeError("The built Strata engine did not answer --version within 30 seconds.")
    if probe.returncode != 0:
        raise RuntimeError("The built Strata engine did not start on this CPU.")


def _apply_think_patch(base: Path | None = None) -> None:
    """Patch Strata's think-tag parser when the installed file is a known original. Never fails install."""
    try:
        from backend.runner.strata_think_patch import apply_to_tree

        apply_to_tree(base or root(), lambda text: install.log_line(_JOB, text))
    except Exception as exc:  # noqa: BLE001
        install.log_line(_JOB, f"Strata think-tag patch skipped: {exc}")


def _verify_binary(version_dir: Path) -> Path:
    found = version_dir / "bin" / "strata"
    if not found.is_file():
        found = next((p for p in version_dir.rglob("strata") if p.is_file() and p.name == "strata"), None)
    if not found or not os.access(found, os.X_OK):
        raise RuntimeError("The installed Strata package has no strata binary.")
    return found


def _link_binaries(version_dir: Path) -> None:
    bindir = root() / "bin"
    bindir.mkdir(parents=True, exist_ok=True)
    found = _verify_binary(version_dir)
    target = bindir / "strata"
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(found.resolve())
    vision = version_dir / "bin" / "strata-vision"
    if not vision.is_file():
        vision = next((p for p in version_dir.rglob("strata-vision") if p.is_file() and os.access(p, os.X_OK)), None)
    link = bindir / "strata-vision"
    if link.exists() or link.is_symlink():
        link.unlink()
    if vision and vision.is_file():
        link.symlink_to(vision.resolve())


def _activate_version(tag: str, staging: Path) -> None:
    from backend.runner.engines.versions import activate_dir, keep_current_and_previous, read_marker, write_marker

    current = read_marker(root() / "VERSION")
    final = root() / "versions" / tag
    activate_dir(staging, final)
    _link_binaries(final)
    previous = read_marker(root() / "PREVIOUS")
    if current and current != tag:
        previous = current
        write_marker(root() / "PREVIOUS", previous)
    write_marker(root() / "VERSION", tag)
    invalidate_prepared_sizes()
    if current and current != tag:
        write_marker(root() / "JUST_UPDATED", current)
    keep_current_and_previous(root() / "versions", tag, previous)
    _apply_think_patch(final)
    sources = root() / "src"
    if sources.is_dir():
        for child in list(sources.iterdir()):
            if child.name not in {tag, previous}:
                install.wipe(child)
    if (root() / "prepared").is_dir() and any((root() / "prepared").iterdir()):
        write_marker(root() / "PREPARE_AGAIN", "1")


def _self_test_installed() -> None:
    import subprocess

    binary = find_binary()
    if binary is None:
        raise RuntimeError("Strata is not installed.")
    proc = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=30, check=False, env=vision_env())
    if proc.returncode != 0:
        detail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()
        raise RuntimeError(detail[-1] if detail else "strata --version failed")
    helper = find_vision_binary()
    if helper:
        ensure_vision_libs(helper)
        _vision_probe(helper)


def rollback_version() -> str:
    from backend.runner.engines.versions import read_marker, write_marker

    previous = read_marker(root() / "PREVIOUS")
    current = read_marker(root() / "VERSION")
    folder = root() / "versions" / previous
    if not previous or not folder.is_dir():
        raise RuntimeError("No previous Strata version is kept.")
    _link_binaries(folder)
    write_marker(root() / "VERSION", previous)
    invalidate_prepared_sizes()
    if current:
        write_marker(root() / "PREVIOUS", current)
    _apply_think_patch(folder)
    clear_update_marker()
    return previous


@router.get("/status")
def status(server_id: str = "", model: str = "") -> dict:
    return requirements(server_id=server_id, model=model)


@router.post("/install")
async def start_install(source_build: bool = False, latest: bool = False) -> dict:
    global _TASK
    if _JOB.get("state") == "running" or (_TASK is not None and not _TASK.done()):
        raise HTTPException(status_code=409, detail="A Strata install or build is already running.")
    busy = _engine_busy("strata")
    if busy:
        raise HTTPException(status_code=409, detail=busy)
    _JOB.update(state="running", stage="Starting", progress=0, error="", log=[], started_at=time.time())
    _TASK = asyncio.create_task(_install(source_build=source_build, latest=latest))
    return install.public_job(_JOB)


@router.post("/cancel")
async def cancel_install() -> dict:
    global _TASK
    if _TASK and not _TASK.done():
        _TASK.cancel()
        _JOB.update(state="error", error="Build cancelled.", finished_at=time.time())
        install.log_line(_JOB, "Build cancelled.")
    return install.public_job(_JOB)


@router.post("/rollback")
def rollback_engine() -> dict:
    busy = _engine_busy("strata")
    if busy:
        raise HTTPException(status_code=409, detail=busy)
    try:
        version = rollback_version()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"ok": True, "version": version, **requirements()}


@router.post("/uninstall")
def uninstall(delete_packs: bool = False) -> dict:
    busy = _engine_busy("strata")
    if busy:
        raise HTTPException(status_code=409, detail=busy)
    packs = pack_usage()
    if not delete_packs:
        # Engine files go; prepared packs stay unless the caller confirmed.
        for child in list(root().iterdir()) if root().is_dir() else []:
            if child.name not in {"data", "prepared", "profiles"}:
                install.wipe(child)
        return {**requirements(), "packs_kept": packs}
    install.wipe(root())
    return requirements()


@router.get("/packs")
def packs() -> dict:
    return pack_usage()


@router.get("/prepared")
def prepared_models() -> dict:
    return {"models": list_prepared()}


@router.delete("/prepared/{key}")
def remove_prepared(key: str) -> dict:
    return delete_prepared(key)


def shared_configs() -> list[dict[str, str]]:
    folder = Path.home() / ".local" / "share" / "strata"
    if not folder.is_dir():
        return []
    out = []
    for path in folder.rglob("strata-*.json"):
        if (
            path.is_file()
            and not path.name.endswith(".bak")
            and not path.name.endswith(".shared-settings.json")
            and not path.name.endswith(".choices.json")
            and _config_has_exe(path)
        ):
            out.append({"path": str(path), "name": path.name})
    return out[:40]


@router.get("/shared-configs")
def list_shared() -> dict:
    return {"configs": shared_configs()}


@router.post("/import-shared")
def import_shared(body: dict) -> dict:
    src = Path(str(body.get("path") or ""))
    model = str(body.get("model") or "")
    allowed = {item["path"] for item in shared_configs()}
    if str(src) not in allowed or not model:
        raise HTTPException(status_code=400, detail="Choose a shared Strata config and the model it belongs to.")
    dest = prepared_dir(model)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest / "run.json")
    (dest / "model.txt").write_text(_resolved_model_text(model), encoding="utf-8")
    return {"ok": True, "prepared": str(dest / "run.json")}


@router.post("/import-plan")
async def import_plan(body: dict) -> dict:
    return await plan_model(str(body.get("model") or ""), body)


@router.post("/prepare")
async def prepare(body: dict) -> dict:
    global _PREPARE_TASK
    if _PREPARE.get("state") == "running" or _JOB.get("state") == "running":
        raise HTTPException(status_code=409, detail="A Strata install or prepare is already running.")
    model = str(body.get("model") or "")
    resolved = resolve_model_path(model)
    if resolved is None:
        raise HTTPException(status_code=400, detail="Choose a model file or folder that exists.")
    model = str(resolved)
    _PREPARE.update(state="running", stage="Starting prepare", progress=0, error="", log=[], started_at=time.time())
    _PREPARE_TASK = asyncio.create_task(_prepare(model, body))
    return install.public_job(_PREPARE)
