"""v1.5.7: media settings (image prompt modes + generated-content storage and auto-purge).

Stored in the normal settings table under ``media_*`` keys. Every value is validated here so
the API, the UI and the background purge loop all read the same, clamped numbers.
"""

from __future__ import annotations

from typing import Any

from backend import config

PROMPT_MODES = ("original", "enhanced", "advanced")
API_PROMPT_MODES = ("original", "enhanced")
MAX_LIMIT_MB = 1024 * 1024  # 1 TB, just a sanity cap
MAX_AGE_DAYS = 3650

DEFAULTS: dict[str, Any] = {
    # Image prompt enhancement
    "enhance_enabled": True,          # master switch: off = prompts are always sent unchanged
    "prompt_mode": "original",        # Image Generation test box: original | enhanced | advanced
    "api_prompt_mode": "original",    # /v1/images/generations + /v1/images/edits (API clients)
    "enhance_model": "",              # "" = first running chat server; else a server id / model name
    # Generated content (images, audio, scripts, files)
    "save_generated": True,
    "save_api_generated": True,
    "generated_max_mb": 15360,        # 15 GB (v1.7.0d; was 2048). 0 = no size limit
    "generated_max_age_days": 30,     # 0 = keep forever
    # How long the Image Generation tab waits for a picture (seconds). 0 = no limit; max 7200 (2 hours).
    # The engine keeps running after this, so a late image can still be shown.
    "image_timeout_seconds": 5400,
    # When the image model name looks like a Pony model, add quality / negative score tags.
    "pony_quality_tags": True,
    # v1.8.1b: separate built-in models. Empty img2img_model means "same as txt2img".
    "txt2img_model": "",
    "img2img_model": "",
    # v1.8.1c: sd-cli GPU. "auto" = most free VRAM; else a GPU index such as "0" or "1".
    "image_gpu": "auto",
    # v1.8.1d: VAE placement. auto = CPU when free VRAM is below the cutoff; gpu / cpu force it.
    "image_vae_mode": "auto",
    "image_vae_cpu_threshold_gb": 3.0,
    # v1.8.1g: per-mode size threshold that turns on CPU offload. "off" disables it.
    "txt2img_cpu_offload_size": "off",
    "img2img_cpu_offload_size": "off",
}


VAE_MODES = ("auto", "gpu", "cpu")
VAE_THRESHOLD_GB_MIN = 0.0
VAE_THRESHOLD_GB_MAX = 32.0
CPU_OFFLOAD_SIZES = ("off", "768x768", "1024x1024", "1280x1280", "1536x1536", "2048x2048")


def _key(name: str) -> str:
    return f"media_{name}"


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _as_float(value: Any, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(low, min(high, number))


def get_settings() -> dict[str, Any]:
    raw = {name: config.get_setting(_key(name), None) for name in DEFAULTS}
    mode = str(raw["prompt_mode"] or DEFAULTS["prompt_mode"]).lower()
    api_mode = str(raw["api_prompt_mode"] or DEFAULTS["api_prompt_mode"]).lower()
    return {
        "enhance_enabled": _as_bool(raw["enhance_enabled"], DEFAULTS["enhance_enabled"]),
        "prompt_mode": mode if mode in PROMPT_MODES else DEFAULTS["prompt_mode"],
        "api_prompt_mode": api_mode if api_mode in API_PROMPT_MODES else DEFAULTS["api_prompt_mode"],
        "enhance_model": str(raw["enhance_model"] or "")[:200],
        "save_generated": _as_bool(raw["save_generated"], DEFAULTS["save_generated"]),
        "save_api_generated": _as_bool(raw["save_api_generated"], DEFAULTS["save_api_generated"]),
        "generated_max_mb": _as_int(raw["generated_max_mb"], DEFAULTS["generated_max_mb"], 0, MAX_LIMIT_MB),
        "generated_max_age_days": _as_int(raw["generated_max_age_days"], DEFAULTS["generated_max_age_days"], 0, MAX_AGE_DAYS),
        "image_timeout_seconds": _as_int(raw["image_timeout_seconds"], DEFAULTS["image_timeout_seconds"], 0, 7200),
        "pony_quality_tags": _as_bool(raw["pony_quality_tags"], DEFAULTS["pony_quality_tags"]),
        "txt2img_model": str(raw["txt2img_model"] or "")[:4096],
        "img2img_model": str(raw["img2img_model"] or "")[:4096],
        "image_gpu": _as_image_gpu(raw["image_gpu"], DEFAULTS["image_gpu"]),
        "image_vae_mode": _as_vae_mode(raw["image_vae_mode"], DEFAULTS["image_vae_mode"]),
        "image_vae_cpu_threshold_gb": _as_float(
            raw["image_vae_cpu_threshold_gb"],
            DEFAULTS["image_vae_cpu_threshold_gb"],
            VAE_THRESHOLD_GB_MIN,
            VAE_THRESHOLD_GB_MAX,
        ),
        "txt2img_cpu_offload_size": _as_cpu_offload_size(
            raw["txt2img_cpu_offload_size"], DEFAULTS["txt2img_cpu_offload_size"]
        ),
        "img2img_cpu_offload_size": _as_cpu_offload_size(
            raw["img2img_cpu_offload_size"], DEFAULTS["img2img_cpu_offload_size"]
        ),
    }


def _as_vae_mode(value: Any, default: str) -> str:
    text = str(value if value is not None else default).strip().lower()
    return text if text in VAE_MODES else default


def _as_cpu_offload_size(value: Any, default: str) -> str:
    text = str(value if value is not None else default).strip().lower()
    return text if text in CPU_OFFLOAD_SIZES else default


def _as_image_gpu(value: Any, default: str) -> str:
    text = str(value if value is not None else default).strip().lower()
    if text in {"", "auto"}:
        return "auto"
    if text.isdigit():
        return str(int(text))
    return default


def update_settings(patch: dict[str, Any]) -> dict[str, Any]:
    for name in ("enhance_enabled", "save_generated", "save_api_generated", "pony_quality_tags"):
        if patch.get(name) is not None:
            config.set_setting(_key(name), "true" if _as_bool(patch[name], False) else "false")
    if patch.get("prompt_mode") is not None:
        mode = str(patch["prompt_mode"]).strip().lower()
        if mode not in PROMPT_MODES:
            raise ValueError("prompt_mode must be original, enhanced or advanced.")
        config.set_setting(_key("prompt_mode"), mode)
    if patch.get("api_prompt_mode") is not None:
        mode = str(patch["api_prompt_mode"]).strip().lower()
        if mode not in API_PROMPT_MODES:
            raise ValueError("api_prompt_mode must be original or enhanced.")
        config.set_setting(_key("api_prompt_mode"), mode)
    if patch.get("enhance_model") is not None:
        value = str(patch["enhance_model"]).strip()
        if len(value) > 200 or "\x00" in value:
            raise ValueError("enhance_model is too long.")
        config.set_setting(_key("enhance_model"), value)
    if patch.get("generated_max_mb") is not None:
        mb = _as_int(patch["generated_max_mb"], -1, -1, MAX_LIMIT_MB + 1)
        if not 0 <= mb <= MAX_LIMIT_MB:
            raise ValueError("generated_max_mb must be 0 (no limit) or a positive number of MB.")
        config.set_setting(_key("generated_max_mb"), str(mb))
    if patch.get("generated_max_age_days") is not None:
        days = _as_int(patch["generated_max_age_days"], -1, -1, MAX_AGE_DAYS + 1)
        if not 0 <= days <= MAX_AGE_DAYS:
            raise ValueError(f"generated_max_age_days must be between 0 (keep forever) and {MAX_AGE_DAYS}.")
        config.set_setting(_key("generated_max_age_days"), str(days))
    for name in ("txt2img_model", "img2img_model"):
        if patch.get(name) is not None:
            value = str(patch[name] or "").strip()
            if len(value) > 4096 or "\x00" in value:
                raise ValueError(f"{name} is too long.")
            config.set_setting(_key(name), value)
    if patch.get("image_timeout_seconds") is not None:
        seconds = _as_int(patch["image_timeout_seconds"], -1, -1, 7201)
        if not 0 <= seconds <= 7200:
            raise ValueError("image_timeout_seconds must be 0 (no limit) or up to 7200 (2 hours).")
        config.set_setting(_key("image_timeout_seconds"), str(seconds))
    if patch.get("image_gpu") is not None:
        value = str(patch["image_gpu"]).strip().lower()
        if value in {"", "auto"}:
            config.set_setting(_key("image_gpu"), "auto")
        elif value.isdigit() and 0 <= int(value) <= 15:
            index = int(value)
            try:
                from backend.media.images import list_image_gpus

                known = [int(item["index"]) for item in list_image_gpus()]
            except Exception:  # noqa: BLE001
                known = []
            if known and index not in known:
                raise ValueError(f"GPU {index} was not found.")
            config.set_setting(_key("image_gpu"), str(index))
            try:
                from backend.engines.image_device import KEY_GPU

                config.set_setting(KEY_GPU, str(index))
            except Exception:  # noqa: BLE001
                pass
        else:
            raise ValueError('image_gpu must be "auto" or a GPU index.')
    if patch.get("image_vae_mode") is not None:
        mode = str(patch["image_vae_mode"]).strip().lower()
        if mode not in VAE_MODES:
            raise ValueError('image_vae_mode must be "auto", "gpu" or "cpu".')
        config.set_setting(_key("image_vae_mode"), mode)
    if patch.get("image_vae_cpu_threshold_gb") is not None:
        try:
            gb = float(patch["image_vae_cpu_threshold_gb"])
        except (TypeError, ValueError):
            raise ValueError("image_vae_cpu_threshold_gb must be a number of GB.") from None
        if gb != gb or not VAE_THRESHOLD_GB_MIN <= gb <= VAE_THRESHOLD_GB_MAX:
            raise ValueError(
                f"image_vae_cpu_threshold_gb must be between {VAE_THRESHOLD_GB_MIN:g} and {VAE_THRESHOLD_GB_MAX:g}."
            )
        config.set_setting(_key("image_vae_cpu_threshold_gb"), str(gb))
    for name in ("txt2img_cpu_offload_size", "img2img_cpu_offload_size"):
        if patch.get(name) is not None:
            value = _as_cpu_offload_size(patch[name], "")
            if value not in CPU_OFFLOAD_SIZES:
                raise ValueError(f"{name} must be off or one of: {', '.join(CPU_OFFLOAD_SIZES[1:])}.")
            config.set_setting(_key(name), value)
    return get_settings()
