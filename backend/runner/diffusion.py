"""v1.5.5: Stable Diffusion (stable-diffusion.cpp) as a regular server in the Servers list.

A diffusion server is a saved card with ``kind="diffusion"``: one image model plus optional
companions (VAE, CLIP-L/G, T5-XXL, LLM text encoder) and generation defaults (steps, CFG,
size, sampler, negative prompt). stable-diffusion.cpp runs once per request, so "Start"
validates the binary and files and marks the server Ready; ``/v1/images/generations`` then
uses the running diffusion server's model and defaults. With no diffusion server running the
old Image Generation engine settings are used, so existing image clients keep working.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from backend.runner.base import Runner, ServerRuntime

KIND = "diffusion"
SAMPLERS = (
    "euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v",
    "lcm", "ddim_trailing", "tcd",
)
COMPANION_FLAGS = (
    ("sd_vae", "--vae"),
    ("sd_clip_l", "--clip_l"),
    ("sd_clip_g", "--clip_g"),
    ("sd_t5xxl", "--t5xxl"),
    ("sd_llm", "--llm"),
)
MODEL_MODES = ("auto", "full", "diffusion")
DEFAULTS = {
    "sd_steps": 20,
    "sd_cfg_scale": 7.0,
    "sd_width": 512,
    "sd_height": 512,
    "sd_sampler": "",
    "sd_negative_prompt": "",
    "sd_seed": -1,
    "sd_model_mode": "auto",
    "sd_lora_dir": "",
    "sd_clip_skip": 0,
}


def is_diffusion(runtime_or_body: Any) -> bool:
    kind = getattr(runtime_or_body, "kind", None)
    if kind is None and isinstance(runtime_or_body, dict):
        kind = runtime_or_body.get("kind")
    return str(kind or "").lower() == KIND


def settings(runtime: ServerRuntime) -> dict[str, Any]:
    cfg = runtime.config or {}
    return {**DEFAULTS, **{key: cfg[key] for key in (*DEFAULTS, *(k for k, _ in COMPANION_FLAGS)) if key in cfg}}


def model_args(runtime: ServerRuntime) -> list[str]:
    """``-m`` for a full checkpoint, ``--diffusion-model`` for split FLUX / Qwen-Image weights."""
    return model_args_for(str(runtime.model), settings(runtime))


def fill_companions(model: str, cfg: dict[str, Any], library: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """v1.5.9a: fill required companions that have no file selected from the models library.

    Companions used to be wired only when the model was picked, so a VAE / text encoder downloaded
    *afterwards* (e.g. the Qwen2.5-VL 7B encoder for Qwen-Image via the Download button) was on disk
    and shown as found, yet generation still failed with diffusion_missing_components until the
    server or picker was saved again. Explicit selections always win; ``full`` mode adds nothing."""
    out = dict(cfg or {})
    if str(out.get("sd_model_mode") or "auto") == "full" or not model:
        return out
    from backend.models import diffusion as catalog

    needed = []
    for cid, required in catalog.required_components(Path(str(model)).name, model_architecture(str(model))):
        key = FLAG_TO_CONFIG.get(catalog.COMPONENTS[cid][1], "")
        if required and key and not str(out.get(key) or "").strip():
            needed.append(key)
    if not needed:
        return out
    if library is None:
        try:
            from backend.models.scanner import scan_all_models

            library = scan_all_models()
        except Exception:  # noqa: BLE001
            return out
    found = catalog.sd_config_for(str(model), library, model_architecture(str(model)))
    for key in needed:
        if found.get(key) and Path(found[key]).is_file():
            out[key] = found[key]
    return out


def compatible_companions(model: str, cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """v1.5.9b: drop selected companions the model's architecture does not use.

    Aibackend: an image server switched from Wan to SD1.5 kept a Wan VAE and a UMT5 encoder; they were
    passed to sd.cpp and (see model_args_for) flipped it into split mode, which failed with
    "get sd version from file failed: ''". Returns (cleaned cfg, ignored [{key, flag, path, label}])."""
    from backend.models import diffusion as catalog

    out = dict(cfg or {})
    allowed = catalog.allowed_components(Path(str(model)).name, model_architecture(str(model)))
    ignored = []
    for key, flag in COMPANION_FLAGS:
        value = str(out.get(key) or "").strip()
        if value and not catalog.companion_fits(value, flag, allowed):
            ignored.append({"key": key, "flag": flag, "path": value, "label": Path(value).name})
            out[key] = ""
    return out, ignored


def companion_notice(model: str, ignored: list[dict[str, str]]) -> str:
    if not ignored:
        return ""
    from backend.models import diffusion as catalog

    arch = catalog.architecture_for(Path(str(model)).name, model_architecture(str(model)))
    names = ", ".join(f"{item['label']} ({item['flag']})" for item in ignored)
    return f"Ignored {names}: not used by {arch} models (left over from an earlier model). Clear it in the server's Image generation defaults."


def plan_model_args(model: str, cfg: dict[str, Any]) -> tuple[list[str], list[dict[str, str]]]:
    """sd.cpp model argv plus the companions that were ignored as incompatible."""
    if not str(model or "").strip():
        raise HTTPException(status_code=400, detail="No image model is selected for this server — pick a diffusion model first.")
    cfg, ignored = compatible_companions(model, fill_companions(model, cfg))
    from backend.models import diffusion as catalog

    companions: list[str] = []
    for key, flag in COMPANION_FLAGS:
        value = str(cfg.get(key) or "").strip()
        if value:
            companions.extend([flag, value])
    mode = str(cfg.get("sd_model_mode") or "auto")
    has_encoders = any(str(cfg.get(key) or "").strip() for key in ("sd_clip_l", "sd_t5xxl", "sd_llm", "sd_clip_g"))
    arch = catalog.architecture_for(Path(str(model)).name, model_architecture(str(model)))
    if mode == "diffusion":
        split = True
    elif mode == "full" or arch in catalog.CHECKPOINT_ARCHS:
        split = False  # SD 1.x / 2.x / SDXL are always full checkpoints (-m)
    elif arch in catalog.SPLIT_ARCHS:
        split = has_encoders  # separate encoders → --diffusion-model; an all-in-one file → -m
    else:
        split = has_encoders
    return [("--diffusion-model" if split else "-m"), str(model), *companions], ignored


def model_args_for(model: str, cfg: dict[str, Any]) -> list[str]:
    """v1.5.7: shared by diffusion servers and the built-in Image Generation engine."""
    argv, ignored = plan_model_args(model, cfg)
    if ignored:
        try:
            from backend.runner.manager import append_log

            append_log("WARN", "image", "image", companion_notice(model, ignored))
        except Exception:  # noqa: BLE001
            pass
    return argv


def extra_args(runtime: ServerRuntime) -> list[str]:
    text = str(runtime.extra_flags or "")
    try:
        args = shlex.split(text)
    except ValueError:
        return []
    threads = int((runtime.config or {}).get("threads") or 0)
    if threads > 0 and "-t" not in args and "--threads" not in args:
        args = ["-t", str(threads), *args]
    return args


def missing_files(runtime: ServerRuntime) -> list[str]:
    cfg, _ignored = compatible_companions(str(runtime.model or ""), settings(runtime))
    paths = [runtime.model] + [str(cfg.get(key) or "") for key, _ in COMPANION_FLAGS]
    return [item for item in paths if item and not Path(item).is_file()]


# v1.5.6: server-card key per sd.cpp flag (frontend SD_COMPANIONS / config keys).
FLAG_TO_CONFIG = {flag: key for key, flag in COMPANION_FLAGS}
TEST_PROMPT = "a red apple on a wooden table, studio light"
TEST_SIZE = 256
TEST_STEPS = 4
TEST_TIMEOUT = 1200.0  # big models on CPU (e.g. Qwen-Image) can take many minutes even at 256 px


def model_architecture(path: str) -> str:
    if not str(path).lower().endswith(".gguf"):
        return ""
    try:
        from backend.models.gguf_info import read_gguf_metadata

        return str(read_gguf_metadata(Path(path)).get("general.architecture") or "")
    except Exception:  # noqa: BLE001
        return ""


def missing_components(runtime: ServerRuntime) -> list[dict[str, Any]]:
    """Required companions (by architecture) that this server has no file selected for."""
    return missing_components_for(str(runtime.model), settings(runtime))


def missing_components_for(model: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """v1.5.7: shared by diffusion servers and the built-in Image Generation engine."""
    from backend.models import diffusion as catalog
    from backend.models.diffusion_components import CATALOGUE

    if str(cfg.get("sd_model_mode") or "auto") == "full":
        return []
    cfg = fill_companions(model, cfg)
    out = []
    for cid, required in catalog.required_components(Path(str(model)).name, model_architecture(str(model))):
        if not required:
            continue
        label, flag, _ = catalog.COMPONENTS[cid]
        key = FLAG_TO_CONFIG.get(flag, "")
        if key and str(cfg.get(key) or "").strip():
            continue
        out.append({"id": cid, "label": label, "flag": flag, "downloadable": cid in CATALOGUE})
    return out


def preflight(runtime: ServerRuntime) -> Path:
    """Validate binary, model file, companion files and required components; return the binary."""
    from backend.engines import registry

    if not runtime.model:
        raise HTTPException(status_code=400, detail="Pick a diffusion model for this server first.")
    from backend.models.diffusion import is_video_model, video_rejection

    if is_video_model(str(runtime.model)):
        raise HTTPException(status_code=400, detail=video_rejection(str(runtime.model)))
    missing = missing_files(runtime)
    if missing:
        raise HTTPException(status_code=400, detail=f"Model file not found: {missing[0]}")
    binary = registry.find_binary("image")
    if not binary:
        raise HTTPException(
            status_code=503,
            detail="stable-diffusion.cpp is not installed — install it from Settings → Add-ons → Image Generation.",
        )
    components = missing_components(runtime)
    if components:
        names = ", ".join(f"{item['label']} ({item['flag']})" for item in components)
        raise HTTPException(
            status_code=409,
            detail={
                "code": "diffusion_missing_components",
                "message": f"This model needs {names}. Download them from the server's Image generation defaults (Download buttons), then test again.",
                "missing": components,
            },
        )
    return Path(binary)


async def run_test(runtime: ServerRuntime) -> dict[str, Any]:
    """v1.5.6: Test for a diffusion server — never an HTTP health check (there is no port).

    Validates binary + files + components, then renders one tiny low-step image with
    stable-diffusion.cpp and returns it (or the real sd.cpp stderr on failure).
    """
    import time

    from backend.engines import runners

    preflight(runtime)
    started = time.perf_counter()
    result = await runners.generate_images(
        {"prompt": TEST_PROMPT, "size": f"{TEST_SIZE}x{TEST_SIZE}", "steps": TEST_STEPS, "n": 1, "seed": 42},
        server_override=runtime,
        error_chars=2000,
    )
    image = (result.get("data") or [{}])[0].get("b64_json") or ""
    elapsed = time.perf_counter() - started
    return {
        **({"notice": result["notice"]} if result.get("notice") else {}),
        "ok": True,
        "kind": KIND,
        "image": f"data:image/png;base64,{image}",
        "size": result.get("size"),
        "steps": result.get("steps"),
        "elapsed_seconds": round(elapsed, 2),
        "latency_ms": round(elapsed * 1000.0, 1),
        "model": result.get("model"),
    }


class DiffusionRunner(Runner):
    name = "stable-diffusion.cpp"

    async def start(self, runtime: ServerRuntime) -> ServerRuntime:
        # v1.5.6: Start runs the same checks as Test (incl. required VAE / text encoders), so
        # "Ready" really means an image request can run.
        preflight(runtime)
        runtime.status = "running"
        runtime.progress = 100
        runtime.error = ""
        runtime.endpoint = "/v1/images/generations"
        runtime.status_text = f"Ready · {runtime.model_name or Path(runtime.model).name} (runs per request)"
        return runtime

    async def stop(self, runtime: ServerRuntime) -> ServerRuntime:
        runtime.status = "stopped"
        runtime.progress = 0
        runtime.endpoint = ""
        return runtime

    def openai_models(self, runtime: ServerRuntime) -> dict[str, Any]:
        model = runtime.model_name or Path(str(runtime.model or "")).name or runtime.id
        return {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "anvilllm", "kind": KIND}]}


_runner: DiffusionRunner | None = None


def get_runner() -> DiffusionRunner:
    global _runner
    if _runner is None:
        _runner = DiffusionRunner()
    return _runner
