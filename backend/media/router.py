"""v1.5.7 (Stage 4c-4): /api/media — prompt modes, image model picker, generated content."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.media import generated
from backend.media import settings as media_settings

router = APIRouter(prefix="/api/media", tags=["media"])


class MediaSettingsBody(BaseModel):
    enhance_enabled: bool | None = None
    prompt_mode: str | None = Field(default=None, max_length=10)
    api_prompt_mode: str | None = Field(default=None, max_length=10)
    enhance_model: str | None = Field(default=None, max_length=200)
    save_generated: bool | None = None
    save_api_generated: bool | None = None
    generated_max_mb: int | None = None
    generated_max_age_days: int | None = None
    image_timeout_seconds: int | None = Field(default=None, ge=0, le=7200)
    pony_quality_tags: bool | None = None
    txt2img_model: str | None = Field(default=None, max_length=4096)
    img2img_model: str | None = Field(default=None, max_length=4096)
    image_gpu: str | None = Field(default=None, max_length=8)
    image_vae_mode: str | None = Field(default=None, max_length=8)
    image_vae_cpu_threshold_gb: float | None = Field(default=None, ge=0, le=32)
    txt2img_cpu_offload_size: str | None = Field(default=None, max_length=16)
    img2img_cpu_offload_size: str | None = Field(default=None, max_length=16)


@router.get("/settings")
def read_media_settings() -> dict:
    from backend.media import enhance
    from backend.media import images as media_images

    chat = [
        {"id": item.id, "name": item.name, "model": item.model_name or Path(str(item.model or "")).name}
        for item in enhance.chat_runtimes()
    ]
    payload = {
        **media_settings.get_settings(),
        "chat_servers": chat,
        "image_sizes": media_images.sizes_payload(),
        "image_gpus": media_images.list_image_gpus(),
    }
    choice = media_images.resolve_image_gpu()
    payload["image_gpu_resolved"] = choice.get("index")
    payload["image_gpu_free_mib"] = choice.get("free_mib")
    return payload


@router.post("/settings")
def write_media_settings(body: MediaSettingsBody) -> dict:
    try:
        media_settings.update_settings(body.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if body.generated_max_mb is not None or body.generated_max_age_days is not None:
        generated.purge()
    return read_media_settings()


class EnhanceBody(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    model: str | None = Field(default=None, max_length=200)


@router.post("/enhance")
async def enhance_prompt(body: EnhanceBody) -> dict:
    from backend.media import enhance

    return await enhance.enhance_prompt(body.prompt, model=body.model or "")


# ---------------------------------------------------------------- image model picker
def _component_key(flag: str) -> str:
    return {"--vae": "vae", "--clip_l": "clip_l", "--clip_g": "clip_g", "--t5xxl": "t5xxl", "--llm": "llm"}.get(flag, "")


def image_models_payload() -> dict[str, Any]:
    from backend.engines import registry
    from backend.models.diffusion_components import CATALOGUE
    from backend.models.scanner import scan_all_models
    from backend.runner.manager import diffusion_servers

    from backend.models.diffusion import VIDEO_NOTE, generation_defaults, image_fallback, is_video_model

    cfg = registry.get_config("image")
    current = cfg.get("model") or ""
    library = scan_all_models()
    models = []
    for item in library:
        if item.get("kind") != "diffusion" or item.get("diffusion_role") != "model":
            continue
        if item.get("video_model"):
            # v1.5.9: listed so Ben can see why it is not offered, but never selectable.
            models.append({
                "path": item["path"], "name": item.get("name"), "filename": item.get("filename"),
                "size_human": item.get("size_human"), "quantisation": item.get("quantisation"),
                "location": item.get("location"), "architecture": item.get("video_family") or "Video",
                "components": [], "missing": [], "current": item["path"] == current,
                "video": True, "selectable": False, "note": VIDEO_NOTE,
            })
            continue
        components = []
        for comp in item.get("diffusion_components") or []:
            key = _component_key(comp.get("flag", ""))
            selected = cfg.get(key, "") if item["path"] == current else ""
            components.append({**comp, "config_key": key, "selected": selected, "downloadable": comp["id"] in CATALOGUE})
        models.append({
            "path": item["path"],
            "name": item.get("name"),
            "filename": item.get("filename"),
            "size_human": item.get("size_human"),
            "quantisation": item.get("quantisation"),
            "location": item.get("location"),
            "architecture": item.get("diffusion_arch") or "Unknown",
            "components": components,
            "missing": [c["label"] for c in components if c.get("required") and not c.get("present")],
            "generation_defaults": generation_defaults(item.get("filename") or item["path"], item.get("diffusion_arch") or ""),
            "current": item["path"] == current,
            "video": False,
            "selectable": True,
        })
    running = [{"id": s.id, "name": s.name, "model": s.model_name or s.model} for s in diffusion_servers()]
    notice = ""
    fallback = None
    if current and is_video_model(current):
        alt = image_fallback(library, exclude=current)
        fallback = alt["path"] if alt else None
        notice = (f"{Path(current).name} is a video model and can't make images. "
                  + (f"Using {alt.get('name') or Path(alt['path']).name} instead until you pick an image model."
                     if alt else "Pick an image model (SD / SDXL / Flux / Qwen-Image) to generate images."))
    return {
        "models": models,
        "current_is_video": bool(current and is_video_model(current)),
        "fallback": fallback,
        "notice": notice,
        "current": {k: cfg.get(k, "") for k in ("model", "vae", "clip_l", "clip_g", "t5xxl", "llm", "model_mode")},
        "served_by": running[0] if running else None,
    }


@router.get("/image-models")
def list_image_models() -> dict:
    return image_models_payload()


class ImageModelBody(BaseModel):
    model: str = Field(..., min_length=1, max_length=4096)
    # v1.5.9f: optional companion overrides so "Use this model" keeps a version the user picked
    # (e.g. T5-XXL Q8_0 instead of whichever file describe_requirements lists first).
    vae: str = Field(default="", max_length=4096)
    clip_l: str = Field(default="", max_length=4096)
    clip_g: str = Field(default="", max_length=4096)
    t5xxl: str = Field(default="", max_length=4096)
    llm: str = Field(default="", max_length=4096)


def _valid_companion_path(raw: str) -> str:
    path = Path(str(raw or "").strip())
    if not path.is_absolute() or not path.is_file():
        raise HTTPException(status_code=404, detail="That companion file was not found.")
    return str(path.resolve())


class ImageCompanionBody(BaseModel):
    component: str = Field(..., min_length=1, max_length=40)
    path: str = Field(default="", max_length=4096)
    variant: str = Field(default="", max_length=40)


@router.post("/image-model/companion")
def set_image_companion(body: ImageCompanionBody) -> dict:
    """Wire one already-on-disk companion (VAE / CLIP / T5 / LLM) into the built-in image engine."""
    from backend.engines import registry
    from backend.models import diffusion
    from backend.models.diffusion_components import CATALOGUE, locate_variant, pick_variant

    component = body.component.strip()
    variant_id = body.variant.strip()
    raw_path = body.path.strip()
    if component not in CATALOGUE:
        raise HTTPException(status_code=400, detail="Unknown component.")
    label, flag, _ = diffusion.COMPONENTS[component]
    key = _component_key(flag)
    if not key:
        raise HTTPException(status_code=400, detail="That component has no image-engine slot.")
    path = raw_path
    if not path and variant_id:
        item = pick_variant(component, variant_id)
        found = locate_variant(component, item)
        if not found:
            raise HTTPException(status_code=404, detail="That version is not on disk.")
        path = found["path"]
    path = _valid_companion_path(path)
    if diffusion.component_for_file(path) not in {"", component}:
        raise HTTPException(status_code=400, detail=f"That file is not a {label}.")
    cfg = registry.get_config("image")
    if not cfg.get("model"):
        raise HTTPException(status_code=400, detail="Pick an image model first.")
    try:
        registry.set_config("image", {key: path})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = image_models_payload()
    return {**payload, "wired": path, "component": component, "key": key}


@router.post("/image-model")
def select_image_model(body: ImageModelBody) -> dict:
    """Use a diffusion model for the built-in engine and wire up the companions already on disk.

    Required companions that are present are filled in; ones not needed by this architecture are
    cleared (so a Qwen-Image text encoder is never passed to an SDXL checkpoint). Missing ones
    are reported so the UI can offer the Download buttons.
    """
    from backend.engines import registry
    from backend.models.diffusion import describe_requirements
    from backend.models.scanner import scan_all_models

    path = Path(body.model)
    if not path.is_absolute() or not path.is_file():
        raise HTTPException(status_code=404, detail="That model file was not found.")
    library = scan_all_models()
    record = next((item for item in library if item.get("path") == str(path)), None)
    if record is None or record.get("kind") != "diffusion":
        raise HTTPException(status_code=400, detail="That file is not a diffusion (image) model.")
    from backend.models.diffusion import is_video_model, video_rejection

    if record.get("video_model") or is_video_model(path.name, record.get("architecture") or ""):
        raise HTTPException(status_code=400, detail=video_rejection(path.name, record.get("architecture") or ""))
    info = describe_requirements(record.get("filename") or path.name, record.get("architecture") or "", library)
    patch: dict[str, Any] = {"model": str(path), "vae": "", "clip_l": "", "clip_g": "", "t5xxl": "", "llm": ""}
    filled = []
    for comp in info["components"]:
        key = _component_key(comp["flag"])
        if key and comp["required"] and comp["present"] and comp["matches"]:
            override = str(getattr(body, key, "") or "").strip()
            patch[key] = _valid_companion_path(override) if override else comp["matches"][0]
            filled.append(comp["label"])
    patch["model_mode"] = "auto"
    try:
        registry.set_config("image", patch)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = image_models_payload()
    return {**payload, "selected": str(path), "architecture": info["architecture"], "filled": filled, "missing": info["missing"]}


# ---------------------------------------------------------------- generated content
@router.get("/generated")
def generated_usage() -> dict:
    return generated.usage()


@router.get("/generated/recent")
def generated_recent(category: str = Query(default="images", max_length=10), limit: int = Query(default=24, ge=1, le=200)) -> dict:
    if category not in generated.CATEGORIES:
        raise HTTPException(status_code=400, detail="Unknown category.")
    return {"category": category, "items": generated.recent(category, limit)}


class ClearBody(BaseModel):
    category: str | None = Field(default=None, max_length=10)


@router.post("/generated/clear")
def generated_clear(body: ClearBody | None = None) -> dict:
    try:
        return generated.clear((body.category if body else None) or None)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/generated/purge")
def generated_purge() -> dict:
    return {**generated.purge(), "usage": generated.usage()}


@router.get("/generated/{category}/{name}")
def generated_file(category: str, name: str):
    path = generated.file_path(category, name)
    if path is None:
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"})
