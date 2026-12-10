"""v1.5.6: MoE (Mixture of Experts) options for llama-server and the MoE cache tuner.

* ``--cpu-moe`` / ``--n-cpu-moe N`` keep expert weights in system RAM.
* ``--moe-cache-mib N`` / ``--moe-cache-cpu-share F`` keep the most used experts in a GPU
  cache (llama.cpp ``docs/moe-cache.md``). The cache lives in VRAM, so these two are only
  passed on a GPU host.

Flag names were checked against ``common/arg.cpp`` of llama.cpp ``b12774``. At runtime every
flag is only passed when the installed ``llama-server --help`` lists it, so an older core never
fails to start because of an unknown flag.

``scripts/moe-cache-tune.py`` (vendored in ``backend/vendor/llama_cpp``) runs llama-server 6
times and prints the recommended ``--moe-cache-mib`` / ``--moe-cache-cpu-share``.
"""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/moe", tags=["moe"])

# key -> (flag Anvil passes, aliases a user may type in Extra flags)
MOE_FLAGS: dict[str, tuple[str, ...]] = {
    "cpu_moe": ("--cpu-moe", "-cmoe"),
    "n_cpu_moe": ("--n-cpu-moe", "-ncmoe"),
    "moe_cache_mib": ("--moe-cache-mib",),
    "moe_cache_cpu_share": ("--moe-cache-cpu-share",),
}
GPU_ONLY = {"moe_cache_mib", "moe_cache_cpu_share"}
VERIFIED_BUILD = "b12774"
VENDORED_SCRIPT = Path(__file__).resolve().parent.parent / "vendor" / "llama_cpp" / "moe-cache-tune.py"

_HELP_CACHE: dict[tuple[str, float, int], tuple[set[str], str]] = {}
_HELP_LOCK = Lock()
_FLAG_RE = re.compile(r"(?<![\w-])(--?[a-zA-Z][a-zA-Z0-9-]*)")


def parse_help_flags(text: str) -> set[str]:
    """Every ``-x`` / ``--long-flag`` token in ``llama-server --help`` output."""
    return {match.group(1) for match in _FLAG_RE.finditer(text or "")}


def help_output(binary: Path | None) -> tuple[set[str], str] | None:
    """``(flags, --help text)`` for the installed llama-server, or None if it cannot be read."""
    if binary is None:
        return None
    try:
        stat = binary.stat()
    except OSError:
        return None
    key = (str(binary), stat.st_mtime, stat.st_size)
    with _HELP_LOCK:
        if key in _HELP_CACHE:
            return _HELP_CACHE[key]
    try:
        from backend.runner.llama import _env_for

        proc = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=15, check=False, env=_env_for(binary))
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return None
    flags = parse_help_flags(text)
    if "--model" not in flags and "-m" not in flags:
        return None  # not a llama-server help page
    with _HELP_LOCK:
        if len(_HELP_CACHE) > 16:
            _HELP_CACHE.clear()
        _HELP_CACHE[key] = (flags, text)
    return flags, text


def help_flags(binary: Path | None) -> set[str] | None:
    """Flags the installed llama-server supports (None when no binary / --help failed)."""
    result = help_output(binary)
    return None if result is None else result[0]


def _binary() -> Path | None:
    try:
        from backend.runner.llama import find_binary

        return find_binary()
    except Exception:  # noqa: BLE001
        return None


def _has_gpu() -> bool:
    try:
        from backend.runner.llama import host_has_gpu

        return host_has_gpu()
    except Exception:  # noqa: BLE001
        return False


def flag_support(binary: Path | None = None, flags: set[str] | None = None) -> dict[str, Any]:
    binary = binary or _binary()
    flags = flags if flags is not None else help_flags(binary)
    gpu = _has_gpu()
    out: dict[str, Any] = {}
    for key, names in MOE_FLAGS.items():
        supported = None if flags is None else names[0] in flags
        hint = ""
        if supported is False:
            hint = f"{names[0]} is not supported by the installed llama.cpp core; update llama.cpp in Settings → Updates."
        elif key in GPU_ONLY and not gpu:
            hint = "Needs a GPU: the MoE cache lives in VRAM. Ignored on this CPU-only host."
        out[key] = {"flag": names[0], "supported": supported, "usable": bool(supported is not False and (key not in GPU_ONLY or gpu)), "hint": hint}
    version = None
    if binary is not None:
        try:
            from backend.updater.core import llama_server_version

            version = llama_server_version(binary)
        except Exception:  # noqa: BLE001
            version = None
    return {
        "binary": str(binary) if binary else None,
        "version": version,
        "detected": flags is not None,
        "gpu": gpu,
        "verified_build": VERIFIED_BUILD,
        "flags": out,
        "tuner": {"available": VENDORED_SCRIPT.is_file(), "script": str(VENDORED_SCRIPT), "needs_gpu": True},
    }


def _num(value: Any, cast, low: float, high: float):
    try:
        number = cast(value)
    except (TypeError, ValueError):
        return None
    if number != number or number < low or number > high:
        return None
    return number


def moe_args(cfg: dict[str, Any], user_flags: set[str], *, flags: set[str] | None, gpu: bool) -> tuple[list[str], list[str]]:
    """(argv, skipped-notes) for the instance's MoE settings.

    A flag typed in Extra flags wins; unsupported flags are skipped (never break a start);
    the GPU cache flags are skipped on CPU-only hosts.
    """
    args: list[str] = []
    skipped: list[str] = []

    def ok(key: str) -> bool:
        names = MOE_FLAGS[key]
        if user_flags & set(names):
            return False
        if flags is not None and names[0] not in flags:
            skipped.append(f"{names[0]} (not supported by this llama.cpp core)")
            return False
        if key in GPU_ONLY and not gpu:
            skipped.append(f"{names[0]} (needs a GPU)")
            return False
        return True

    cpu_all = bool(cfg.get("cpu_moe"))
    if cpu_all and ok("cpu_moe"):
        args.append("--cpu-moe")
    n_cpu = _num(cfg.get("n_cpu_moe"), int, 0, 4096)
    if not cpu_all and n_cpu and ok("n_cpu_moe"):
        args += ["--n-cpu-moe", str(int(n_cpu))]
    mib = _num(cfg.get("moe_cache_mib"), int, 0, 1_048_576)
    if mib and ok("moe_cache_mib"):
        args += ["--moe-cache-mib", str(int(mib))]
        share = _num(cfg.get("moe_cache_cpu_share"), float, 0.0, 1.0)
        if share is not None and ok("moe_cache_cpu_share"):
            args += ["--moe-cache-cpu-share", f"{float(share):g}"]
    return args, skipped


# ---------------------------------------------------------------------------------------------
# Tune MoE cache (scripts/moe-cache-tune.py)
# ---------------------------------------------------------------------------------------------
_RECOMMEND_RE = re.compile(r"recommended:\s*`?--moe-cache-mib\s+(\d+)\s+--moe-cache-cpu-share\s+([0-9.]+)`?\s*\(([0-9.]+) t/s")
_ALL_FIT_RE = re.compile(r"all experts fit on (\S+) \((\d+) MiB\)")
_ANSI_RE = re.compile(r"\033\[[0-9;]*m")
_JOBS: dict[str, dict[str, Any]] = {}
_PROCS: dict[str, asyncio.subprocess.Process] = {}
_LOG_LINES = 400


def parse_tune_output(text: str) -> dict[str, Any]:
    clean = _ANSI_RE.sub("", text or "")
    match = _RECOMMEND_RE.search(clean)
    if match:
        return {"kind": "recommended", "moe_cache_mib": int(match.group(1)), "moe_cache_cpu_share": float(match.group(2)), "tokens_per_sec": float(match.group(3))}
    fit = _ALL_FIT_RE.search(clean)
    if fit:
        return {"kind": "all-fit", "device": fit.group(1), "full_mib": int(fit.group(2)),
                "message": "Every expert fits in VRAM: turn off CPU MoE (--cpu-moe) instead of using the cache."}
    return {}


def _job_dir(server_id: str) -> Path:
    from backend import config

    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in server_id)[:80] or "server"
    return Path(config.DATA_DIR) / "moe-cache-tune" / safe


def tune_command(binary: Path, body: "TuneBody", out_dir: Path, script: Path) -> list[str]:
    from backend.runner.llama import _extra_args, default_threads

    server = [str(binary), "-m", body.model, "-c", str(max(256, int(body.context or 4096))),
              "-t", str(int(body.threads or 0) or default_threads()), "-ngl", "999"]
    if body.n_cpu_moe and not body.cpu_moe:
        server += ["--n-cpu-moe", str(int(body.n_cpu_moe))]
    else:
        server.append("--cpu-moe")
    skip = {"--moe-cache-mib", "--moe-cache-cpu-share", "--host", "--port", "-m", "--model", "-c", "--ctx-size", "-ngl", "--n-gpu-layers", "-t", "--threads"}
    extra = _extra_args(body.extra_flags or "")
    i = 0
    while i < len(extra):
        flag = extra[i].split("=", 1)[0]
        if flag in skip:
            i += 1 if "=" in extra[i] else 2
            continue
        server.append(extra[i])
        i += 1
    cmd = [sys.executable, str(script), "--out", str(out_dir)]
    if body.max_mib:
        cmd += ["--max-mib", str(int(body.max_mib))]
    return cmd + ["--"] + server


class TuneBody(BaseModel):
    model: str = Field(min_length=1, max_length=4096)
    context: int = Field(default=4096, ge=256, le=1_048_576)
    threads: int = Field(default=0, ge=0, le=256)
    cpu_moe: bool = True
    n_cpu_moe: int = Field(default=0, ge=0, le=4096)
    max_mib: int = Field(default=0, ge=0, le=1_048_576)
    extra_flags: str = Field(default="", max_length=2000)


def job_status(server_id: str) -> dict[str, Any]:
    job = _JOBS.get(server_id)
    if not job:
        return {"server_id": server_id, "state": "idle", "log": [], "result": {}}
    return {k: v for k, v in job.items() if k != "command"} | {"command": shlex.join(job.get("command") or [])}


async def _run_job(server_id: str, cmd: list[str], env: dict[str, str]) -> None:
    job = _JOBS[server_id]
    try:
        proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env,
                                                    start_new_session=True)
    except OSError as exc:
        job.update(state="error", error=f"Could not start the tuner: {exc}", finished_at=time.time())
        return
    _PROCS[server_id] = proc
    text: list[str] = []
    assert proc.stdout is not None
    while True:
        raw = await proc.stdout.readline()
        if not raw:
            break
        line = _ANSI_RE.sub("", raw.decode("utf-8", "replace").rstrip())
        text.append(line)
        job["log"] = (job["log"] + [line])[-_LOG_LINES:]
    code = await proc.wait()
    _PROCS.pop(server_id, None)
    result = parse_tune_output("\n".join(text))
    if job.get("state") == "cancelled":
        return
    if code == 0 and result:
        job.update(state="done", result=result, finished_at=time.time())
    else:
        last = next((line for line in reversed(text) if line.strip()), "")
        job.update(state="error", result=result, error=last or f"moe-cache-tune.py exited with code {code}", finished_at=time.time())


@router.get("/flags")
def get_flags() -> dict:
    return flag_support()


@router.get("/speed-flags")
def get_speed_flags() -> dict:
    """v1.6.1: which op-offload / -ot / n-gram lookup flags the installed llama-server takes."""
    from backend.runner.speed import flag_support as speed_support

    return speed_support(_binary())


@router.get("/tune/{server_id}")
def get_tune(server_id: str) -> dict:
    return job_status(server_id)


@router.post("/tune/{server_id}")
async def start_tune(server_id: str, body: TuneBody) -> dict:
    from backend.runner.llama import _env_for
    from backend.runner.manager import get_runtime

    if not re.fullmatch(r"[A-Za-z0-9_.\-]{1,80}", server_id):
        raise HTTPException(status_code=400, detail="Invalid server id.")
    if (_JOBS.get(server_id) or {}).get("state") == "running":
        raise HTTPException(status_code=409, detail="A tuning run is already in progress for this server.")
    runtime = get_runtime(server_id)
    if runtime and runtime.status in {"running", "loading"}:
        raise HTTPException(status_code=409, detail="Stop this server first: the tuner starts llama-server itself 6 times and measures the free VRAM.")
    binary = _binary()
    if binary is None:
        raise HTTPException(status_code=400, detail="llama-server is not installed yet (Settings → Updates).")
    support = flag_support(binary)
    if support["flags"]["moe_cache_mib"]["supported"] is False:
        raise HTTPException(status_code=400, detail="The installed llama.cpp core has no --moe-cache-mib; update llama.cpp first.")
    if not support["gpu"]:
        raise HTTPException(
            status_code=400,
            detail="MoE cache tuning needs a GPU: the cache lives in VRAM and the tuner reads the GPU's free memory. "
                   "This host is CPU-only, so --moe-cache-mib does nothing here. It will work once a GPU (e.g. the T4) is installed.",
        )
    model = Path(body.model)
    if not model.is_file():
        raise HTTPException(status_code=400, detail="Model file was not found.")
    script = VENDORED_SCRIPT
    if not script.is_file():
        raise HTTPException(status_code=500, detail="moe-cache-tune.py is missing from this install.")
    out_dir = _job_dir(server_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = tune_command(binary, body, out_dir, script)
    _JOBS[server_id] = {"server_id": server_id, "state": "running", "log": [], "result": {}, "error": "",
                        "started_at": time.time(), "finished_at": None, "command": cmd, "out_dir": str(out_dir)}
    env = _env_for(binary)
    env["PYTHONUNBUFFERED"] = "1"
    asyncio.create_task(_run_job(server_id, cmd, env))
    return job_status(server_id)


@router.post("/tune/{server_id}/cancel")
async def cancel_tune(server_id: str) -> dict:
    job = _JOBS.get(server_id)
    proc = _PROCS.get(server_id)
    if job and job.get("state") == "running":
        job.update(state="cancelled", error="Cancelled.", finished_at=time.time())
        if proc and proc.returncode is None:
            # the tuner runs llama-server children: stop the whole process group
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except (ProcessLookupError, PermissionError):
                pass
    return job_status(server_id)

