"""Run the local multi-modal engines (subprocess, no shell) and the embeddings proxy."""

from __future__ import annotations

import asyncio
import base64
import contextvars
import hashlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import tempfile
import time
from email.parser import BytesParser
from email.policy import default as email_policy
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from backend.engines import registry

log = logging.getLogger("anvil.image")
IMAGE_TIMEOUT = 5400.0  # default wait; the media setting image_timeout_seconds overrides this
IMAGE_TIMEOUT_MAX = 7200.0  # 2 hours
AUDIO_TIMEOUT = 300.0
_IMAGE_JOBS: dict[str, dict[str, Any]] = {}
MAX_AUDIO_BYTES = 50 * 1024 * 1024
MAX_TTS_CHARS = 4096
_locks = {name: asyncio.Lock() for name in ("image", "stt", "tts")}
_current_image_job: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("current_image_job", default=None)


def _not_ready(engine: str) -> HTTPException:
    status = registry.engine_status(engine)
    return HTTPException(status_code=503, detail=f"{status['label']} is not ready: {status['message']}")


def image_timeout() -> float | None:
    """Seconds to wait for an image before the HTTP request gives up. 0 / None = no limit.

    Generation itself keeps running after this wait so the picture can still be saved
    and shown in the Image Generation tab.
    """
    try:
        from backend.media.settings import get_settings

        raw = get_settings().get("image_timeout_seconds")
        value = int(IMAGE_TIMEOUT if raw is None else raw)
    except Exception:
        value = int(IMAGE_TIMEOUT)
    if value <= 0:
        return None
    return float(min(int(IMAGE_TIMEOUT_MAX), value))


def get_image_job(job_id: str) -> dict[str, Any] | None:
    job = _IMAGE_JOBS.get(str(job_id or ""))
    if not job:
        return None
    return {k: v for k, v in job.items() if not str(k).startswith("_")}


def running_image_job_count() -> int:
    return sum(1 for job in _IMAGE_JOBS.values() if job.get("status") == "running")


def list_running_image_jobs() -> list[dict[str, Any]]:
    """Public views of in-flight image jobs, for the Active Requests list."""
    now = time.time()
    items: list[dict[str, Any]] = []
    for job in list(_IMAGE_JOBS.values()):
        if job.get("status") != "running":
            continue
        started = float(job.get("started") or now)
        size = str(job.get("size") or "")
        try:
            steps = int(job.get("steps") or 0)
        except (TypeError, ValueError):
            steps = 0
        items.append({
            "id": f"img-{job.get('id') or ''}",
            "path": "/v1/images/generations",
            "model": str(job.get("model") or "image")[:160],
            "instance_id": str(job.get("server") or ""),
            "instance": str(job.get("server_name") or job.get("server") or "image"),
            "client": str(job.get("source") or ""),
            "source": str(job.get("source") or ""),
            "stream": False,
            "state": "generating",
            "kind": "image",
            "tokens": 0,
            "elapsed_s": round(max(0.0, now - started), 1),
            "tps": 0.0,
            "started_at": started,
            "size": size,
            "steps": steps,
        })
    items.sort(key=lambda item: item.get("started_at") or 0)
    return items


def _save_job_image(job: dict[str, Any], result: dict[str, Any], *, source: str = "test", force: bool = False) -> None:
    """File the finished PNG in Generated content (and when the client has already disconnected)."""
    if job.get("saved"):
        if result is not None and not result.get("saved"):
            result["saved"] = list(job["saved"])
        return
    from backend.media import generated
    from backend.media import settings as media_settings

    cfg = media_settings.get_settings()
    if not force:
        if not cfg["save_generated"]:
            return
        if source != "test" and not cfg["save_api_generated"]:
            return

    saved = []
    image = ""
    for item in result.get("data") or []:
        b64 = item.get("b64_json") or str(item.get("url") or "").split("base64,", 1)[-1]
        if not b64:
            continue
        if not image:
            image = f"data:image/png;base64,{b64}"
        try:
            import base64 as _b64

            data = _b64.b64decode(b64)
        except ValueError:
            continue
        record = generated.save_safely(
            "images", data, ext="png",
            label=str(job.get("prompt") or result.get("prompt") or "image")[:80],
            meta={"prompt": job.get("prompt") or "", "model": result.get("model"),
                  "size": result.get("size"), "steps": result.get("steps"), "seed": result.get("seed"),
                  "mode": result.get("mode"), "strength": result.get("strength"), "source": source,
                  "job_id": job.get("id")},
        )
        if record:
            saved.append(record["url"])
    job["image"] = image or job.get("image") or ""
    job["url"] = saved[0] if saved else job.get("url") or ""
    job["saved"] = saved
    if result is not None:
        result["saved"] = saved


async def _run(argv: list[str], *, timeout: float | None, stdin: bytes | None = None, cwd: str | None = None, env: dict[str, str] | None = None) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
        env={**os.environ, **env} if env else None,
    )
    job = _current_image_job.get()
    if job is not None:
        job["_proc"] = proc
        if cwd:
            job["_tmp"] = cwd
    try:
        if timeout is None or timeout <= 0:
            out, err = await proc.communicate(stdin)
        else:
            out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise HTTPException(status_code=504, detail=f"The engine timed out after {int(timeout)} s.") from None
    except asyncio.CancelledError:
        await _terminate_proc(proc)
        raise
    finally:
        if job is not None and job.get("_proc") is proc:
            job["_proc"] = None
    return proc.returncode or 0, out or b"", err or b""


async def _terminate_proc(proc) -> None:
    if proc is None or proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=3.0)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        await proc.wait()
    except ProcessLookupError:
        return


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


async def _kill_pid(pid: int) -> bool:
    """SIGTERM, wait up to 3s, then SIGKILL. Returns True if a signal was sent."""
    if pid <= 0 or pid == os.getpid() or not _pid_alive(pid):
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        await asyncio.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return True
    return True


def _orphan_sd_cli_pids(exclude: set[int] | None = None) -> list[int]:
    """sd-cli processes started from this app's image engine dir, owned by the service user."""
    if os.name != "posix" or not Path("/proc").is_dir():
        return []
    uid = os.getuid()
    me = os.getpid()
    skip = set(exclude or ())
    skip.add(me)
    roots: list[Path] = []
    try:
        roots.append(registry.engine_dir("image").resolve())
    except Exception:  # noqa: BLE001
        pass
    try:
        binary = registry.find_binary("image")
        if binary:
            roots.append(Path(binary).resolve())
    except Exception:  # noqa: BLE001
        pass
    if not roots:
        return []

    def _matches(exe: Path) -> bool:
        for root in roots:
            try:
                if exe == root:
                    return True
                if root.is_dir() and root in exe.parents:
                    return True
            except Exception:  # noqa: BLE001
                continue
        return False

    pids: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in skip:
            continue
        try:
            uid_line = next((line for line in (entry / "status").read_text().splitlines() if line.startswith("Uid:")), "")
            real_uid = int(uid_line.split()[1])
            if real_uid != uid:
                continue
            exe = Path(os.readlink(entry / "exe")).resolve()
        except (OSError, ValueError, IndexError, PermissionError):
            continue
        if _matches(exe):
            pids.append(pid)
    return pids


async def stop_all_image_jobs() -> dict[str, int]:
    """Cancel tracked image jobs, then kill leftover sd-cli processes from this app's engine dir."""
    cancelled = 0
    tracked_pids: set[int] = set()
    for job in list(_IMAGE_JOBS.values()):
        if job.get("status") != "running":
            continue
        job["cancel_requested"] = True
        proc = job.get("_proc")
        if proc is not None and getattr(proc, "pid", None):
            tracked_pids.add(int(proc.pid))
        await _terminate_proc(proc)
        job["status"] = "cancelled"
        job["error"] = "Cancelled."
        tmp = job.get("_tmp")
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        cancelled += 1
    orphans = 0
    for pid in _orphan_sd_cli_pids(tracked_pids):
        if await _kill_pid(pid):
            orphans += 1
    return {"image_jobs": cancelled, "orphan_sd_cli": orphans}


def _extra(engine: str) -> list[str]:
    text = registry.get_config(engine).get("extra_args") or ""
    try:
        return shlex.split(text)
    except ValueError:
        return []


def _tail(data: bytes, chars: int = 400) -> str:
    return data.decode("utf-8", "replace").strip()[-chars:]


# --------------------------------------------------------------------------------------------
# Image generation (stable-diffusion.cpp)
# --------------------------------------------------------------------------------------------
def parse_size(value: Any, default: tuple[int, int] = (512, 512)) -> tuple[int, int]:
    text = str(value or "").lower().strip()
    if not text:
        return default
    try:
        w, h = (int(part) for part in text.split("x", 1))
    except ValueError:
        raise HTTPException(status_code=400, detail="size must look like 512x512.") from None
    if not (64 <= w <= 3840 and 64 <= h <= 3840):
        raise HTTPException(status_code=400, detail="size must be between 64 and 3840 pixels per side.")
    # v1.6.1: round to the NEAREST multiple of 64 (social sizes like 1080x1350 → 1088x1344 keep their shape).
    return max(64, int(round(w / 64.0)) * 64), max(64, int(round(h / 64.0)) * 64)


def resolve_image_server(model: Any = None):
    """v1.5.5: the running diffusion server for an image request (by name/model), else the first one."""
    from backend.runner.manager import diffusion_servers

    running = diffusion_servers()
    if not running:
        return None
    needle = str(model or "").strip()
    if needle:
        for item in running:
            names = {item.id, item.name, item.model_name, item.model, Path(str(item.model or "")).name, Path(str(item.model or "")).stem}
            if needle in {name for name in names if name}:
                return item
    return running[0]


async def generate_images(
    body: dict[str, Any], *, server_override: Any = None, timeout: float | None = None, error_chars: int = 400
) -> dict[str, Any]:
    """Run stable-diffusion.cpp and return the image.

    ``timeout`` is how long the caller waits (default: Image Generation setting,
    5400 s). 0 / None on the setting means wait as long as it takes. The subprocess
    is not killed when that wait expires: the job keeps running and the tab can
    pick the picture up from ``GET /api/engines/image/jobs/{id}`` or Generated content.
    """
    import uuid

    # None = use the Image Generation setting; 0 = wait as long as it takes.
    wait = image_timeout() if timeout is None else (None if timeout <= 0 else float(timeout))
    from backend.media.prompts import apply_negative_prompt

    body = apply_negative_prompt(dict(body))
    job_id = uuid.uuid4().hex[:12]
    size_hint = str(body.get("size") or "")
    if not size_hint and body.get("width") and body.get("height"):
        size_hint = f"{body['width']}x{body['height']}"
    try:
        steps_hint = int(body["steps"]) if body.get("steps") not in (None, "") else 0
    except (TypeError, ValueError):
        steps_hint = 0
    job: dict[str, Any] = {
        "id": job_id, "status": "running", "prompt": str(body.get("prompt") or "")[:4000],
        "started": time.time(), "image": "", "url": "", "error": "", "saved": [],
        "size": size_hint, "steps": steps_hint, "elapsed_seconds": 0,
        "model": str(body.get("model") or "")[:160],
        "source": str(body.get("_anvil_source") or ""),
    }
    _IMAGE_JOBS[job_id] = job

    async def work() -> None:
        token = _current_image_job.set(job)
        try:
            # No subprocess kill cap: the HTTP wait (below) is what the user configured.
            result = await _generate_images_impl(
                body, server_override=server_override, timeout=None, error_chars=error_chars
            )
            job["_result"] = result
            if job.get("cancel_requested"):
                job["status"] = "cancelled"
                job["error"] = "Cancelled."
            else:
                job["status"] = "completed"
            job["size"] = result.get("size") or ""
            job["steps"] = result.get("steps") or 0
            job["elapsed_seconds"] = result.get("elapsed_seconds") or 0
            job["model"] = result.get("model") or ""
            image = ""
            for item in result.get("data") or []:
                b64 = item.get("b64_json") or str(item.get("url") or "").split("base64,", 1)[-1]
                if b64:
                    image = f"data:image/png;base64,{b64}"
                    break
            job["image"] = image
            _save_job_image(job, result, source=str(body.get("_anvil_source") or "test"), force=bool(job.get("orphaned")))
        except HTTPException as exc:
            if job.get("cancel_requested"):
                job["status"] = "cancelled"
                job["error"] = "Cancelled."
            else:
                job["status"] = "error"
                detail = exc.detail
                job["error"] = detail.get("message", str(detail)) if isinstance(detail, dict) else str(detail)
                job["_exc"] = exc
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            job["error"] = "Cancelled."
            raise
        except Exception as exc:  # noqa: BLE001
            if job.get("cancel_requested"):
                job["status"] = "cancelled"
                job["error"] = "Cancelled."
            else:
                job["status"] = "error"
                job["error"] = str(exc) or "Image generation failed."
        finally:
            _current_image_job.reset(token)

    task = asyncio.create_task(work())
    job["_task"] = task
    try:
        if wait is None:
            await asyncio.shield(task)
        else:
            await asyncio.wait_for(asyncio.shield(task), timeout=wait)
    except asyncio.TimeoutError:
        if task.done() and job.get("status") == "completed":
            return job["_result"]
        job["orphaned"] = True
        if task.done() and job.get("status") == "completed":
            _save_job_image(job, job["_result"], source=str(body.get("_anvil_source") or "test"), force=True)
            return job["_result"]
        raise HTTPException(
            status_code=504,
            detail={
                "code": "image_still_running",
                "message": (
                    f"Timed out after {int(wait)} s. The image is still being generated "
                    "and will appear here (and in Generated content) when it finishes."
                ),
                "job_id": job_id,
                "timeout_seconds": int(wait),
            },
        ) from None
    except asyncio.CancelledError:
        # v1.5.9h: the browser (or a proxy) dropped the request; keep rendering and save
        # the PNG to Generated content when it finishes.
        job["orphaned"] = True
        if task.done() and job.get("status") == "completed" and job.get("_result"):
            _save_job_image(job, job["_result"], source=str(body.get("_anvil_source") or "test"), force=True)
        raise
    if job.get("status") == "cancelled" or job.get("cancel_requested"):
        raise HTTPException(status_code=409, detail="Cancelled.")
    if job.get("status") == "error":
        if job.get("_exc") is not None:
            raise job["_exc"]
        raise HTTPException(status_code=500, detail=job.get("error") or "Image generation failed.")
    if "_result" not in job:
        raise HTTPException(status_code=500, detail=job.get("error") or "Image generation failed.")
    return job["_result"]


async def _generate_images_impl(
    body: dict[str, Any], *, server_override: Any = None, timeout: float | None = None, error_chars: int = 400
) -> dict[str, Any]:
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required.")
    from backend.engines.image_device import run_env, select_binary
    from backend.media.images import (
        cpu_vae_already,
        cpu_vae_flag_args,
        low_vram_vae_args,
        resolve_image_gpu,
        vae_oom_failure,
    )

    binary = select_binary()
    gpu_choice = resolve_image_gpu()
    try:
        from backend.plugins.hooks import request_release_vram

        gpu_index = gpu_choice.get("index") if isinstance(gpu_choice, dict) else None
        await request_release_vram(gpu_index=gpu_index if isinstance(gpu_index, int) else None, reason="image_generation")
    except Exception:  # noqa: BLE001
        pass
    image_env = run_env()
    from backend.models.diffusion import is_video_model, video_rejection

    requested = str(body.get("model") or "").strip()
    if requested and is_video_model(requested):
        # v1.5.9: refuse video-only models (Wan 2.x, LTX-Video …) before sd.cpp does.
        raise HTTPException(status_code=400, detail=video_rejection(requested))
    notice = ""
    server = server_override if server_override is not None else resolve_image_server(body.get("model"))
    requested_model = str(body.get("model") or "").strip()
    if server is not None and requested_model:
        names = {server.id, server.name, server.model_name, server.model, Path(str(server.model or "")).name, Path(str(server.model or "")).stem}
        if requested_model not in {name for name in names if name}:
            server = None  # configured txt2img / img2img model is not the running image server
    if server is not None:
        from backend.runner import diffusion

        if is_video_model(str(server.model or "")):
            raise HTTPException(status_code=400, detail=f"{server.name or 'Image server'}: " + video_rejection(str(server.model)))
        defaults = diffusion.settings(server)
        model = Path(server.model)
        model_argv = diffusion.model_args(server)  # logs a WARN for ignored companions
        _, ignored = diffusion.plan_model_args(str(server.model), diffusion.settings(server))
        notice = diffusion.companion_notice(str(server.model), ignored)
        extra = diffusion.extra_args(server)
        if re.search(r"flux[-_.]?2[-_.]?klein", model.name, re.I):
            for flag in ("--offload-to-cpu", "--vae-tiling", "--diffusion-fa"):
                if flag not in extra:
                    extra.append(flag)
        if not model.is_file():
            raise HTTPException(status_code=503, detail=f"{server.name or 'Diffusion server'}: model file not found ({model}).")
    else:
        # Legacy path: no diffusion server running, use the Image Generation engine settings.
        defaults = dict(_LEGACY_IMAGE_DEFAULTS)
        model = registry.find_model("image")
        model_argv = []
        chosen = str(body.get("model") or "").strip()
        if chosen and Path(chosen).is_file():
            model = Path(chosen)
        if model:
            # v1.5.7: the built-in engine can carry companions too (Qwen-Image / FLUX split weights).
            from backend.runner import diffusion

            sd_cfg = registry.image_sd_config()
            configured = str(registry.get_config("image").get("model") or "")
            if str(model) != configured:
                from backend.models.diffusion import sd_config_for
                from backend.models.scanner import scan_all_models

                sd_cfg = sd_config_for(str(model), scan_all_models())
            if is_video_model(str(model)):
                # v1.5.9: a video model saved as the image model (picked before this check existed):
                # fall back to the best image model in the library, and say so.
                from backend.models.diffusion import image_fallback, sd_config_for
                from backend.models.scanner import scan_all_models

                library = scan_all_models()
                alt = image_fallback(library, exclude=str(model))
                if alt is None:
                    raise HTTPException(status_code=400, detail=video_rejection(str(model)) + " No image model was found to use instead.")
                notice = (f"{model.name} is a video model and can't make images; used "
                          f"{alt.get('name') or Path(alt['path']).name} instead. Pick an image model under Image Generation → Image model.")
                try:
                    from backend.runner.manager import append_log

                    append_log("WARN", "image", "image", notice)
                except Exception:  # noqa: BLE001
                    pass
                model = Path(alt["path"])
                sd_cfg = sd_config_for(str(model), library, alt.get("architecture") or "")
            model_argv = diffusion.model_args_for(str(model), sd_cfg)
            _, ignored = diffusion.plan_model_args(str(model), sd_cfg)
            extra_notice = diffusion.companion_notice(str(model), ignored)
            notice = " ".join(part for part in (notice, extra_notice) if part)
            missing = diffusion.missing_components_for(str(model), sd_cfg)
            if missing and binary:
                names = ", ".join(f"{item['label']} ({item['flag']})" for item in missing)
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "diffusion_missing_components",
                        "message": f"{model.name} needs {names}. Pick the model again in Image Generation → Image model and use the Download buttons.",
                        "missing": missing,
                    },
                )
        extra = _extra("image")
        if model and re.search(r"flux[-_.]?2[-_.]?klein", model.name, re.I):
            for flag in ("--offload-to-cpu", "--vae-tiling", "--diffusion-fa"):
                if flag not in extra:
                    extra.append(flag)
    if not binary or not model:
        raise _not_ready("image")
    # v1.8.1c: pin sd-cli to the chosen GPU. v1.8.1d: VAE mode / cutoff come from Image Engine settings.
    gpu_index = gpu_choice.get("index")
    gpu_free = gpu_choice.get("free_mib")
    if image_env.get("CUDA_VISIBLE_DEVICES"):
        free_text = f"{gpu_free} MiB free" if gpu_free is not None else "free VRAM unknown"
        gpu_note = f"sd-cli GPU {gpu_index} ({free_text}), CUDA_VISIBLE_DEVICES={image_env['CUDA_VISIBLE_DEVICES']}"
        log.info("%s", gpu_note)
        try:
            from backend.runner.manager import append_log

            append_log("INFO", "image", "image", gpu_note)
        except Exception:  # noqa: BLE001
            pass
    vae_args = low_vram_vae_args(binary, extra, gpu_free if isinstance(gpu_free, int) else None)
    if vae_args:
        extra = [*extra, *vae_args]
        vae_note = f"VAE on CPU for GPU {gpu_index}: passing {' '.join(vae_args)}"
        log.info("%s", vae_note)
        try:
            from backend.runner.manager import append_log

            append_log("INFO", "image", "image", vae_note)
        except Exception:  # noqa: BLE001
            pass
    # v1.5.9u: Pony quality tags, applied once the resolved model name is known,
    # after any prompt rewrite, so Telegram / WebUI / OpenBot / the API all get them.
    try:
        from backend.media.prompts import apply_pony_quality_tags
        from backend.media import settings as media_settings

        model_name = (
            (server.model_name if server is not None and getattr(server, "model_name", None) else "")
            or (model.name if model is not None else "")
            or str(body.get("model") or "")
        )
        enabled = bool(media_settings.get_settings().get("pony_quality_tags", True))
        if "pony_quality_tags" in body and body.get("pony_quality_tags") is not None:
            enabled = bool(body.get("pony_quality_tags"))
        body = apply_pony_quality_tags(dict(body), model_name, enabled=enabled)
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required.")
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        pass
    # v1.6.1 (LDP-107): "loras": [{"name": ..., "weight": ...}] → <lora:name:weight> prompt tags
    # (added after any prompt rewrite so the enhancer never mangles them). Max 6.
    raw_loras = body.get("loras")
    if isinstance(raw_loras, list) and raw_loras:
        tags = []
        for item in raw_loras[:6]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not re.fullmatch(r"[A-Za-z0-9._+\-]{1,160}", name):
                continue
            try:
                weight = max(-2.0, min(3.0, float(item.get("weight", 1.0))))
            except (TypeError, ValueError):
                weight = 1.0
            if f"<lora:{name}:" not in prompt:
                tags.append(f"<lora:{name}:{weight:g}>")
        if tags:
            prompt = f"{prompt} {' '.join(tags)}".strip()
    # v1.5.7: img2img / edit — an init (or reference) image from the request.
    from backend.media import images as media_images

    init_value = body.get("_init_image_bytes") or body.get("init_image") or body.get("image")
    init_bytes = media_images.decode(init_value) if init_value else None
    init_flag = media_images.image_flag(body.get("image_mode"), str(model)) if init_bytes else ""
    strength = media_images.parse_strength(body.get("strength")) if init_bytes else None
    width, height = parse_size(body.get("size"), default=(int(defaults["sd_width"]), int(defaults["sd_height"])))
    if body.get("width") and body.get("height"):
        width, height = parse_size(f"{body['width']}x{body['height']}")
    elif init_bytes and not body.get("size"):
        if body.get("match_source_aspect") is False:
            width, height = 768, 768
        else:
            dims = media_images.dimensions(init_bytes)
            if dims:
                width, height = media_images.fit_size(*dims)
    # v1.8.1g: optional per-mode size threshold turns on CPU offload for large images.
    try:
        from backend.media import settings as media_settings

        kind = "img2img" if init_bytes else "txt2img"
        threshold = body.get("cpu_offload_size")
        if threshold in (None, ""):
            threshold = media_settings.get_settings().get(f"{kind}_cpu_offload_size") or "off"
        if media_images.size_meets_cpu_offload(width, height, threshold):
            if "--offload-to-cpu" not in extra:
                extra = [*extra, "--offload-to-cpu"]
            vae_cpu = cpu_vae_flag_args(binary, extra, fallback_unknown=True)
            if vae_cpu:
                extra = [*extra, *vae_cpu]
            offload_note = (
                f"{kind} {width}x{height} meets CPU-offload threshold {threshold}: "
                f"passing --offload-to-cpu{' ' + ' '.join(vae_cpu) if vae_cpu else ''}"
            )
            log.info("%s", offload_note)
            try:
                from backend.runner.manager import append_log

                append_log("INFO", "image", "image", offload_note)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    from backend.models.diffusion import STOCK_CFG, STOCK_STEPS, generation_defaults

    # v1.5.9h: architecture-aware cfg / sampler / steps when the caller did not set them
    # (or only sent the stock CFG 7 / 20 steps that the old test box always injected).
    # A running diffusion server keeps its saved steps / CFG; model defaults fill gaps only
    # on the legacy engine path (no diffusion server).
    profile = generation_defaults(str(model))
    body = dict(body)
    raw_cfg = body.get("cfg_scale")
    raw_steps = body.get("steps")
    raw_sampler = str(body.get("sampler") or body.get("sampling_method") or "").strip()
    try:
        looks_stock_cfg = raw_cfg not in (None, "") and float(raw_cfg) == STOCK_CFG
    except (TypeError, ValueError):
        looks_stock_cfg = False
    try:
        looks_stock_steps = raw_steps not in (None, "") and int(raw_steps) == STOCK_STEPS
    except (TypeError, ValueError):
        looks_stock_steps = False
    if server is None:
        if raw_cfg in (None, "") or (looks_stock_cfg and profile["cfg_scale"] != STOCK_CFG):
            body.pop("cfg_scale", None)
            defaults = {**defaults, "sd_cfg_scale": profile["cfg_scale"]}
        if raw_steps in (None, "") or (looks_stock_steps and profile["steps"] != STOCK_STEPS):
            body.pop("steps", None)
            defaults = {**defaults, "sd_steps": profile["steps"]}
        if not raw_sampler and profile["sampler"]:
            defaults = {**defaults, "sd_sampler": profile["sampler"]}
    elif not raw_sampler and not str(defaults.get("sd_sampler") or "").strip() and profile["sampler"]:
        defaults = {**defaults, "sd_sampler": profile["sampler"]}
    try:
        steps = max(1, min(150, int(body.get("steps") or defaults["sd_steps"])))
        count = max(1, min(4, int(body.get("n") or 1)))
        cfg = float(body.get("cfg_scale") if body.get("cfg_scale") not in (None, "") else defaults["sd_cfg_scale"])
        seed_value = body.get("seed")
        seed = int(seed_value if seed_value is not None else defaults.get("sd_seed", -1))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="steps, n, cfg_scale and seed must be numbers.") from None
    negative = str(body.get("negative_prompt") or defaults.get("sd_negative_prompt") or "")[:2000]
    sampler = str(body.get("sampler") or body.get("sampling_method") or defaults.get("sd_sampler") or "").strip()
    current = _current_image_job.get()
    if current is not None:
        current["size"] = f"{width}x{height}"
        current["steps"] = steps
        if server is not None:
            current["model"] = server.model_name or Path(str(server.model or "")).name or current.get("model") or ""
            current["server"] = server.id
            current["server_name"] = server.name or server.id
        elif model:
            current["model"] = current.get("model") or model.name
    # v1.6.1 (LDP-107): LoRA folder for <lora:name:weight> tags, and CLIP skip.
    lora_argv: list[str] = []
    try:
        from backend.media.loras import lora_args

        if "--lora-model-dir" not in extra:
            lora_argv = lora_args(server, prompt)
    except Exception:  # noqa: BLE001
        lora_argv = []
    try:
        clip_skip = int(body.get("clip_skip") if body.get("clip_skip") not in (None, "") else defaults.get("sd_clip_skip") or 0)
    except (TypeError, ValueError):
        clip_skip = 0
    if 0 < clip_skip <= 12 and "--clip-skip" not in extra:
        lora_argv.extend(["--clip-skip", str(clip_skip)])
    started = time.perf_counter()
    images = []
    async with _locks["image"]:
        with tempfile.TemporaryDirectory(prefix="anvil-sd-") as tmp:
            current = _current_image_job.get()
            if current is not None:
                current["_tmp"] = tmp
            init_path = None
            if init_bytes:
                init_path = Path(tmp) / f"init.{media_images.sniff(init_bytes)}"
                init_path.write_bytes(init_bytes)
            for index in range(count):
                out = Path(tmp) / f"image-{index}.png"
                argv = [
                    str(binary), *model_argv, "-p", prompt[:4000], "-W", str(width), "-H", str(height),
                    "--steps", str(steps), "--cfg-scale", f"{cfg:g}", "-s", str(seed + index if seed >= 0 else -1),
                    "-o", str(out),
                ]
                if negative:
                    argv.extend(["-n", negative])
                if sampler and re.fullmatch(r"[a-z0-9_+]{1,20}", sampler):
                    argv.extend(["--sampling-method", sampler])
                if init_path is not None:
                    argv.extend([init_flag, str(init_path)])
                    if init_flag == "--init-img":
                        argv.extend(["--strength", f"{strength:g}"])
                argv.extend(lora_argv)
                argv.extend(extra)
                code, std_out, err = await _run(argv, timeout=timeout, cwd=tmp, env=image_env)
                if (code != 0 or not out.is_file()) and not cpu_vae_already(argv):
                    fail_text = f"{_tail(err, error_chars)}\n{_tail(std_out, error_chars)}"
                    retry_args = cpu_vae_flag_args(binary, argv, fallback_unknown=True) if vae_oom_failure(fail_text) else []
                    if retry_args:
                        retry_note = (
                            f"sd-cli VAE/OOM failure; retrying once with {' '.join(retry_args)}"
                        )
                        log.warning("%s: %s", retry_note, fail_text.strip() or f"exit {code}")
                        try:
                            from backend.runner.manager import append_log

                            append_log("WARN", "image", "image", retry_note)
                        except Exception:  # noqa: BLE001
                            pass
                        if out.is_file():
                            out.unlink(missing_ok=True)
                        argv = [*argv, *retry_args]
                        extra = [*extra, *retry_args]
                        code, std_out, err = await _run(argv, timeout=timeout, cwd=tmp, env=image_env)
                if code != 0 or not out.is_file():
                    detail = _tail(err, error_chars) or _tail(std_out, error_chars) or f"exit {code}"
                    log.error("sd-cli failed (exit %s): %s", code, detail)
                    try:
                        from backend.runner.manager import append_log

                        append_log("ERROR", "image", "image", f"sd-cli failed (exit {code}): {detail}")
                    except Exception:  # noqa: BLE001
                        pass
                    raise HTTPException(status_code=500, detail=f"stable-diffusion.cpp failed: {detail}")
                images.append(base64.b64encode(out.read_bytes()).decode("ascii"))
    fmt = str(body.get("response_format") or "b64_json")
    data = [{"b64_json": item, "revised_prompt": prompt} for item in images]
    if fmt == "url":
        data = [{"url": f"data:image/png;base64,{item}", "revised_prompt": prompt} for item in images]
    result = {
        "created": int(time.time()),
        "data": data,
        "model": (server.model_name if server is not None and server.model_name else model.name),
        "size": f"{width}x{height}",
        **({"notice": notice} if notice else {}),
        "steps": steps,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "seed": seed,
        "mode": ("edit" if init_flag in {"--ref-image", "-r"} else "img2img") if init_bytes else "txt2img",
        "cfg_scale": cfg,
        "sampler": sampler,
        "applied_defaults": {k: profile[k] for k in ("architecture", "cfg_scale", "sampler", "steps", "hint")},
        "hint": profile.get("hint") or "",
        **({"gpu": gpu_index, "gpu_free_mib": gpu_free} if gpu_index is not None else {}),
    }
    if strength is not None and init_flag == "--init-img":
        result["strength"] = strength
    if server is not None:
        result["server"] = server.id
    # v1.6.1: token usage tracking — image requests are counted (sd.cpp reports no token counts).
    from backend import token_usage

    token_usage.record(server.id if server is not None else "image-engine", 0, 0, kind="image", model=str(result["model"]))
    return result


_LEGACY_IMAGE_DEFAULTS = {
    "sd_width": 512, "sd_height": 512, "sd_steps": 20, "sd_cfg_scale": 7.0, "sd_seed": -1,
    "sd_negative_prompt": "", "sd_sampler": "",
}


# --------------------------------------------------------------------------------------------
# Speech-to-text (whisper.cpp)
# --------------------------------------------------------------------------------------------
def parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Minimal multipart/form-data parser (no python-multipart dependency)."""
    if "multipart/form-data" not in (content_type or "").lower():
        raise HTTPException(status_code=400, detail="Expected multipart/form-data.")
    message = BytesParser(policy=email_policy).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    )
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    if not message.is_multipart():
        raise HTTPException(status_code=400, detail="Malformed multipart body.")
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[str(name)] = (str(filename), payload)
        else:
            fields[str(name)] = payload.decode("utf-8", "replace")
    return fields, files


async def _to_wav(src: Path, tmp: Path) -> Path:
    if src.suffix.lower() == ".wav":
        return src
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return src  # recent whisper-cli reads mp3/ogg/flac directly
    out = tmp / "input-16k.wav"
    code, _, err = await _run([ffmpeg, "-nostdin", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(out)], timeout=120.0)
    if code != 0:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {_tail(err)}")
    return out


async def transcribe(audio: bytes, filename: str = "audio.wav", *, language: str | None = None, response_format: str = "json", prompt: str | None = None):
    if not audio:
        raise HTTPException(status_code=400, detail="An audio file is required (form field 'file').")
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file is too large (50 MB max).")
    from backend.engines import stt_device

    plan = stt_device.plan_run()
    binary = plan.binary if plan else None
    model = registry.find_model("stt")
    if not binary or not model:
        raise _not_ready("stt")
    if plan.warning:
        stt_device.set_notice(plan.warning)
    suffix = Path(filename or "audio.wav").suffix.lower() or ".wav"
    if suffix not in {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm", ".mp4", ".mpeg", ".mpga", ".oga", ".opus"}:
        suffix = ".wav"
    started = time.perf_counter()
    async with _locks["stt"]:
        with tempfile.TemporaryDirectory(prefix="anvil-stt-") as tmp_name:
            tmp = Path(tmp_name)
            src = tmp / f"input{suffix}"
            src.write_bytes(audio)
            wav = await _to_wav(src, tmp)
            base = tmp / "transcript"
            argv = [str(binary), "-m", str(model), "-f", str(wav), "-nt", "-np", "-otxt", "-of", str(base)]
            if language and language.isalpha() and len(language) <= 8:
                argv.extend(["-l", language.lower()])
            if prompt:
                argv.extend(["--prompt", prompt[:800]])
            argv.extend(_extra("stt"))
            code, out, err = await _run(argv, timeout=AUDIO_TIMEOUT, cwd=tmp_name, env=plan.env)
            if code != 0 and plan.env.get("CUDA_VISIBLE_DEVICES") and plan.kind != "cpu":
                # v1.6.2k: the GPU run failed; retry once on the CPU (CPU build when there is one) and warn.
                reason = _tail(err) or f"exit {code}"
                warn = f"Speech-to-Text on the GPU failed ({reason[-160:]}); fell back to the CPU for this request."
                stt_device.set_notice(warn)
                try:
                    from backend.runner.manager import append_log

                    append_log("WARN", "engines", "whisper.cpp", warn)
                except Exception:  # noqa: BLE001
                    pass
                argv[0] = str(plan.fallback_binary or binary)
                code, out, err = await _run(argv, timeout=AUDIO_TIMEOUT, cwd=tmp_name, env={"CUDA_VISIBLE_DEVICES": ""})
            if code != 0:
                raise HTTPException(status_code=502, detail=f"whisper.cpp failed: {_tail(err) or f'exit {code}'}")
            txt = base.with_suffix(".txt")
            text = txt.read_text(encoding="utf-8", errors="replace") if txt.is_file() else out.decode("utf-8", "replace")
    text = " ".join(line.strip() for line in text.splitlines() if line.strip())
    elapsed = round(time.perf_counter() - started, 2)
    if response_format == "text":
        return text
    payload: dict[str, Any] = {"text": text}
    if response_format == "verbose_json":
        payload.update(task="transcribe", language=language or "auto", duration=None, elapsed_seconds=elapsed, model=model.name)
    return payload


# --------------------------------------------------------------------------------------------
# Text-to-speech (Piper / Kokoro)
# --------------------------------------------------------------------------------------------
async def speak(text: str, *, voice: str | None = None, response_format: str = "wav", speed: float | None = None) -> tuple[bytes, str]:
    text = str(text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="input is required.")
    if len(text) > MAX_TTS_CHARS:
        raise HTTPException(status_code=400, detail=f"input is limited to {MAX_TTS_CHARS} characters.")
    # v1.6.2g: a plugin TTS backend (ctx.register_tts_provider) handles every request while it is selected.
    from backend.engines import tts_providers

    provider = registry.tts_plugin_provider()
    if provider is not None and not tts_providers.in_provider(provider.key):
        audio, media = await tts_providers.synthesize(provider, text, voice=voice, response_format=response_format, speed=speed)
        return await _convert_plugin_audio(audio, media, response_format)
    cfg = registry.get_config("tts")
    backend = cfg["backend"]
    binary = registry.find_binary("tts")
    model = registry.find_model("tts")
    kokoro_voices = registry.find_voices_file("tts") if backend == "kokoro" else None
    if not binary or not model or (backend == "kokoro" and not kokoro_voices):
        raise _not_ready("tts")
    async with _locks["tts"]:
        with tempfile.TemporaryDirectory(prefix="anvil-tts-") as tmp_name:
            tmp = Path(tmp_name)
            out = tmp / "speech.wav"
            if backend == "piper":
                from backend.engines import voices

                chosen = voices.resolve_installed_model(voice)
                if chosen is not None:
                    model = chosen
                voices._sanitize_piper_config(voices._piper_config_path(model))
                argv = [str(binary), "--model", str(model), "--output_file", str(out)]
                if speed and 0.25 <= float(speed) <= 4.0:
                    argv.extend(["--length_scale", f"{1.0 / float(speed):.3f}"])
                argv.extend(_extra("tts"))
                code, _, err = await _run(argv, timeout=AUDIO_TIMEOUT, stdin=text.encode("utf-8"), cwd=tmp_name)
            else:
                from backend.engines import kokoro

                requested = str(voice).strip() if voice else ""
                chosen_voice = requested if requested and (kokoro.catalog_voice(requested) or re.fullmatch(kokoro.VOICE_ID_PATTERN, requested)) else None
                chosen_voice = chosen_voice or registry.kokoro_voice()
                argv = [
                    str(binary), "--model", str(model), "--voices", str(kokoro_voices),
                    "--voice", chosen_voice, "--output", str(out),
                ]
                if speed and 0.5 <= float(speed) <= 2.0:
                    argv.extend(["--speed", f"{float(speed):g}"])
                argv.extend(_extra("tts"))
                code, _, err = await _run(argv, timeout=AUDIO_TIMEOUT, stdin=text.encode("utf-8"), cwd=tmp_name)
            if code != 0 or not out.is_file():
                raise HTTPException(status_code=502, detail=f"{backend} failed: {_tail(err) or f'exit {code}'}")
            fmt = (response_format or "wav").lower()
            if fmt in {"mp3", "opus", "aac", "flac"} and shutil.which("ffmpeg"):
                converted = tmp / f"speech.{fmt}"
                code, _, _ = await _run([shutil.which("ffmpeg"), "-nostdin", "-y", "-i", str(out), str(converted)], timeout=120.0)
                if code == 0 and converted.is_file():
                    media = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac"}[fmt]
                    return converted.read_bytes(), media
            return out.read_bytes(), "audio/wav"


synthesize_speech = speak  # descriptive alias used by tests and docs


async def _convert_plugin_audio(audio: bytes, media: str, response_format: str | None) -> tuple[bytes, str]:
    """Convert a plugin's WAV to the requested mp3/opus/aac/flac when ffmpeg is on PATH (else return it as is)."""
    fmt = (response_format or "wav").lower()
    targets = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac"}
    if fmt not in targets or media != "audio/wav" or not shutil.which("ffmpeg"):
        return audio, media
    with tempfile.TemporaryDirectory(prefix="anvil-tts-plugin-") as tmp_name:
        src = Path(tmp_name) / "speech.wav"
        dst = Path(tmp_name) / f"speech.{fmt}"
        src.write_bytes(audio)
        code, _, _ = await _run([shutil.which("ffmpeg"), "-nostdin", "-y", "-i", str(src), str(dst)], timeout=120.0)
        if code == 0 and dst.is_file() and dst.stat().st_size:
            return dst.read_bytes(), targets[fmt]
    return audio, media


# --------------------------------------------------------------------------------------------
# Embeddings (llama-server --embedding)
# --------------------------------------------------------------------------------------------
def embedding_runtimes() -> list:
    from backend.runner.manager import running_servers

    out = []
    for item in running_servers():
        if item.status != "running":
            continue
        from backend.runner.llama import runtime_capabilities

        caps = runtime_capabilities(item)
        flags = item.enabled_capabilities or {}
        if "Embedding" in caps and flags.get("Embedding", True) is not False:
            out.append(item)
        elif "--embedding" in (item.extra_flags or "") or "--embeddings" in (item.extra_flags or ""):
            out.append(item)
    return out


def resolve_embedding_runtime(model: str | None = None):
    candidates = embedding_runtimes()
    if not candidates:
        raise HTTPException(
            status_code=503,
            detail="No embedding server is running. Start a server with an embedding model (e.g. nomic-embed-text, bge-m3) "
                   "— Anvil-LLM launches it with --embedding automatically.",
        )
    needle = str(model or "").strip()
    if not needle:
        return candidates[0]
    for item in candidates:
        names = {item.id, item.model_name, item.model, Path(str(item.model or "")).name, Path(str(item.model or "")).stem}
        if needle in {n for n in names if n}:
            return item
    return candidates[0]


def emulated_embeddings(inputs: list[str], model: str, dims: int = 384) -> dict[str, Any]:
    data = []
    for index, text in enumerate(inputs):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [((digest[i % len(digest)] / 255.0) - 0.5) * math.sin(i + 1) for i in range(dims)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        data.append({"object": "embedding", "index": index, "embedding": [round(v / norm, 6) for v in raw]})
    tokens = sum(max(1, len(text.split())) for text in inputs)
    return {"object": "list", "data": data, "model": model, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}


def normalize_inputs(value: Any) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        items = list(value)
    else:
        raise HTTPException(status_code=400, detail="input must be a string or a list of strings.")
    if not items or len(items) > 256:
        raise HTTPException(status_code=400, detail="input must contain 1-256 strings.")
    return items


async def create_embeddings(body: dict[str, Any]) -> dict[str, Any]:
    import httpx

    inputs = normalize_inputs(body.get("input"))
    runtime = resolve_embedding_runtime(body.get("model"))
    model_id = runtime.model_name or Path(str(runtime.model or "")).name or runtime.id
    if runtime.emulated:
        return emulated_embeddings(inputs, model_id)
    from backend.runner.llama import get_runner
    from backend.runner.router import _base_url

    headers = {"Content-Type": "application/json", **get_runner().upstream_headers(runtime)}
    payload = {**body, "input": inputs, "model": body.get("model") or model_id}
    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            resp = await client.post(f"{_base_url(runtime)}/embeddings", json=payload, headers=headers)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach the embedding server: {exc}") from exc
    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail=resp.text[:500] or "Embedding server returned an error.")
    try:
        return resp.json()
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="Embedding server returned invalid JSON.") from None
