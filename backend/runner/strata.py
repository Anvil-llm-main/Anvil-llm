"""Strata engine adapter (https://github.com/Niko1221/Strata), MIT licence.

Launch follows upstream: write a run profile, then ``strata serve --profile``.
Health is ready only when ``/health`` reports ``loaded: true``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException

from backend.config import DATA_DIR
from backend.runner.engines import host, install

REPO = "Niko1221/Strata"
LICENCE = "MIT"
router = APIRouter(prefix="/api/engines/strata", tags=["engines"])
_JOB: dict[str, Any] = {"state": "idle", "log": []}

# Upstream published defaults; the UI can change every one of these.
DEFAULTS = {
    "strata_vram_reserve_mib": 700,
    "strata_vram_reserve_later_mib": 700,
    "strata_vision": "gpu",
    "strata_kv": "int8",
    "strata_layer_split": "",
    "strata_spec": "mtp",
}


def root() -> Path:
    return Path(DATA_DIR) / "engines" / "strata"


def find_binary() -> Path | None:
    env = host.env_bin("ANVIL_STRATA_BIN")
    if env:
        return env
    for candidate in (root() / "bin" / "strata", root() / "strata", *root().glob("**/strata")):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return host.which("strata")


def _cuda_flavour(gpus: list[dict]) -> str:
    major = host.driver_major(gpus)
    # CUDA 13 prebuilts need a 580-series driver; older drivers use the CUDA 12 build.
    return "cuda13" if major >= 580 else "cuda12"


def requirements() -> dict[str, Any]:
    problems: list[str] = []
    arch = host.linux_asset_arch()
    gpus = host.nvidia_gpus()
    if host.system() != "Linux":
        problems.append("This Anvil build installs Strata on Linux. A Windows port follows.")
    if not arch:
        problems.append("No Strata prebuilt for this CPU architecture.")
    if gpus:
        major = host.driver_major(gpus)
        if major and major < 525:
            problems.append(f"NVIDIA driver {gpus[0]['driver']} is too old for Strata's CUDA builds.")
    binary = find_binary()
    disk_needed = 1_200_000_000
    return {
        "ok": not problems,
        "problems": problems,
        "licence": LICENCE,
        "repo": f"https://github.com/{REPO}",
        "installed": bool(binary),
        "version": (root() / "VERSION").read_text().strip() if (root() / "VERSION").is_file() else "",
        "gpus": gpus,
        "cpu_features": sorted(host.cpu_features())[:24],
        "cuda_flavour": _cuda_flavour(gpus) if gpus else "",
        "disk_needed_bytes": disk_needed,
        "disk_free_bytes": host.disk_free_bytes(root()),
        "source_build": not bool(arch),
        "job": install.public_job(_JOB),
        "defaults": DEFAULTS,
        "fields": ["context", "parallel", "strata_vision", "strata_kv", "strata_layer_split",
                   "strata_vram_reserve_mib", "strata_vram_reserve_later_mib", "strata_spec"],
    }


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
    return binary


def _cfg(runtime: Any) -> dict[str, Any]:
    return dict(getattr(runtime, "config", None) or {})


def _gpus_for(runtime: Any) -> list[int]:
    from backend.licensing.gate import feature_allowed

    cfg = _cfg(runtime)
    raw = str(cfg.get("gpu_assignment") or getattr(runtime, "gpu_assignment", "") or "auto")
    if not feature_allowed("multi_gpu"):
        return [0]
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


def write_profile(runtime: Any) -> Path:
    cfg = _cfg(runtime)
    folder = root() / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{getattr(runtime, 'id', 'server')}.json"
    gpus = _gpus_for(runtime)
    reserve = int(cfg.get("strata_vram_reserve_mib") or DEFAULTS["strata_vram_reserve_mib"])
    later = int(cfg.get("strata_vram_reserve_later_mib") or DEFAULTS["strata_vram_reserve_later_mib"])
    profile = {
        "model_name": getattr(runtime, "model_name", "") or Path(str(runtime.model)).stem,
        "model_path": str(runtime.model),
        "gpu": gpus,
        "parallel": int(cfg.get("parallel") or getattr(runtime, "parallel", 1) or 1),
        "max_context": int(getattr(runtime, "context", 0) or cfg.get("context") or 8192),
        "vision": str(cfg.get("strata_vision") or DEFAULTS["strata_vision"]),
        "args": [
            "--max-context", str(int(getattr(runtime, "context", 0) or 8192)),
            "--kv", str(cfg.get("strata_kv") or DEFAULTS["strata_kv"]),
            "--vram-reserve-mib", str(reserve),
            "--vram-reserve-later-mib", str(later),
        ],
    }
    split = str(cfg.get("strata_layer_split") or "").strip()
    if split:
        profile["layer_split"] = split
        profile["args"].extend(["--layer-split", split])
    spec = str(cfg.get("strata_spec") or DEFAULTS["strata_spec"])
    if spec == "mtp":
        profile["args"].append("--mtp")
    elif spec.startswith("spec:"):
        profile["args"].extend(["--spec", spec.split(":", 1)[1]])
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return path


def build_command(binary: Path, runtime: Any, api_key: str | None, host_bind: str) -> list[str]:
    profile = write_profile(runtime)
    cfg = _cfg(runtime)
    command = [
        str(binary), "serve",
        "--profile", str(profile),
        "--host", host_bind,
        "--port", str(int(runtime.port)),
        "--vision", str(cfg.get("strata_vision") or DEFAULTS["strata_vision"]),
    ]
    if api_key:
        command.extend(["--api-key", api_key])
    return command


def env_for(binary: Path, base: dict[str, str]) -> dict[str, str]:
    env = dict(base)
    env.pop("LLAMA_API_KEY", None)
    env["PATH"] = str(binary.parent) + os.pathsep + env.get("PATH", "")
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


async def prepare_model(model: str) -> dict[str, Any]:
    """Import a custom / abliterated GGUF through Strata when the binary is present."""
    binary = find_binary()
    path = Path(model)
    if not binary:
        return {"ok": False, "detail": "Strata is not installed."}
    if not path.exists():
        return {"ok": False, "detail": "Model path does not exist."}
    target = path.resolve() if path.exists() else path
    proc = await asyncio.create_subprocess_exec(
        str(binary), "models", "import", "--plan", "--model-path", str(target),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    out, _ = await proc.communicate()
    text = (out or b"").decode("utf-8", "replace")
    return {"ok": proc.returncode == 0, "plan": text[-4000:], "path": str(target)}


async def _install(source_build: bool = False) -> None:
    _JOB.update(state="running", stage="Finding the latest release", progress=0, error="", log=[], started_at=__import__("time").time())
    try:
        req = requirements()
        install.require_space(root(), int(req["disk_needed_bytes"]), _JOB)
        if source_build or req["source_build"]:
            await _source_build()
        else:
            await _prebuilt()
        _JOB.update(state="done", stage="Installed", progress=100, finished_at=__import__("time").time())
    except Exception as exc:  # noqa: BLE001
        _JOB.update(state="error", error=str(exc)[:400], finished_at=__import__("time").time())
        install.log_line(_JOB, f"Install failed: {exc}")


async def _prebuilt() -> None:
    from backend.net_proxy import client_kwargs

    arch = host.linux_asset_arch()
    gpus = host.nvidia_gpus()
    flavour = _cuda_flavour(gpus)
    async with httpx.AsyncClient(timeout=30, follow_redirects=True, **client_kwargs()) as client:
        rel = (await client.get(f"https://api.github.com/repos/{REPO}/releases/latest", headers={"Accept": "application/vnd.github+json"})).json()
        tag = str(rel.get("tag_name") or "")
        assets = {str(a.get("name")): a for a in rel.get("assets") or []}
        sums_asset = assets.get("SHA256SUMS.txt")
        sums = {}
        if sums_asset:
            sums = install.parse_sha256sums((await client.get(sums_asset["browser_download_url"])).text)
        control = next((n for n in assets if n.startswith("strata-control-") and n.endswith(f"{arch}.tar.gz")), "")
        engine = next((n for n in assets if n.startswith("strata-q4-lite-") and arch in n and flavour in n), "")
        if not engine:
            engine = next((n for n in assets if n.startswith("strata-engine-") and arch in n and flavour in n), "")
        if not control or not engine:
            install.log_line(_JOB, "No matching prebuilt; offering a source build.")
            await _source_build()
            return
        root().mkdir(parents=True, exist_ok=True)
        for name in (control, engine):
            tmp = root() / name
            await install.download(assets[name]["browser_download_url"], tmp, _JOB, expected_sha256=sums.get(name, ""))
            dest = root() / name.replace(".tar.gz", "")
            install.wipe(dest)
            install.extract_archive(tmp, dest)
            tmp.unlink(missing_ok=True)
        _link_binaries()
        (root() / "VERSION").write_text(tag)


async def _source_build() -> None:
    src = root() / "src"
    install.wipe(src)
    root().mkdir(parents=True, exist_ok=True)
    await install.run_logged(["git", "clone", "--depth", "1", f"https://github.com/{REPO}.git", str(src)], _JOB)
    setup = src / "setup.sh"
    if setup.is_file():
        await install.run_logged(["bash", str(setup), "--yes"], _JOB, cwd=src)
    _link_binaries()
    (root() / "VERSION").write_text("source")


def _link_binaries() -> None:
    bindir = root() / "bin"
    bindir.mkdir(parents=True, exist_ok=True)
    found = next((p for p in root().glob("**/strata") if p.is_file()), None)
    if found:
        target = bindir / "strata"
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(found)


@router.get("/status")
def status() -> dict:
    return requirements()


@router.post("/install")
async def start_install(source_build: bool = False) -> dict:
    if _JOB.get("state") == "running":
        raise HTTPException(status_code=409, detail="A Strata install is already running.")
    asyncio.create_task(_install(source_build=source_build))
    return install.public_job(_JOB)


@router.post("/uninstall")
def uninstall() -> dict:
    install.wipe(root())
    return requirements()


@router.post("/import-plan")
async def import_plan(body: dict) -> dict:
    return await prepare_model(str(body.get("model") or ""))
