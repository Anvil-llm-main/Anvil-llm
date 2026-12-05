"""v1.5.6: one-click downloads for missing diffusion companion files (VAE / text encoders).

Every entry below was checked against Hugging Face (HEAD on ``/resolve/main/<file>``: 302 to
the CDN with ``x-linked-size`` equal to ``size``, not gated) and against the
stable-diffusion.cpp model docs (``docs/models/<arch>.md``) for the format sd.cpp expects.
Verified 2026-12-04. Files go to ``<main models folder>/diffusion/{vae,text_encoders}`` via
the Marketplace download engine (parallel, resumable, de-duplicated).

HiDream's Llama 3.1 8B encoder is deliberately not listed: sd.cpp has no HiDream (I1) guide,
so no file could be verified as the format it expects.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.models import diffusion

router = APIRouter(prefix="/api/diffusion", tags=["diffusion"])

# component id -> list of variants; the one with "default": True is preselected.
CATALOGUE: dict[str, list[dict[str, Any]]] = {
    "vae_qwen": [
        {"id": "bf16", "label": "Qwen-Image VAE", "repo": "Comfy-Org/Qwen-Image",
         "file": "split_files/vae/qwen_image_vae.safetensors", "size": 253_806_246, "default": True,
         "doc": "docs/models/qwen_image.md"},
    ],
    "qwen25vl": [
        {"id": "Q4_K_M", "label": "Qwen2.5-VL 7B Q4_K_M (GGUF)", "repo": "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF",
         "file": "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf", "size": 4_683_072_512, "default": True,
         "note": "Good quality, light on RAM.", "doc": "docs/models/qwen_image.md"},
        {"id": "Q6_K", "label": "Qwen2.5-VL 7B Q6_K (GGUF)", "repo": "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF",
         "file": "Qwen2.5-VL-7B-Instruct.Q6_K.gguf", "size": 6_254_197_760},
        {"id": "Q8_0", "label": "Qwen2.5-VL 7B Q8_0 (GGUF, sd.cpp docs)", "repo": "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF",
         "file": "Qwen2.5-VL-7B-Instruct.Q8_0.gguf", "size": 8_098_524_160, "note": "The quant used in the sd.cpp Qwen-Image guide."},
    ],
    "vae_ae": [
        {"id": "ae", "label": "FLUX autoencoder (ae.safetensors)", "repo": "Comfy-Org/Z-Image-Turbo",
         "file": "split_files/vae/ae.safetensors", "size": 335_304_388, "default": True,
         "note": "Ungated copy of black-forest-labs ae.safetensors (the BFL repo needs a login).", "doc": "docs/models/flux.md"},
    ],
    "clip_l": [
        {"id": "clip_l", "label": "CLIP-L", "repo": "comfyanonymous/flux_text_encoders",
         "file": "clip_l.safetensors", "size": 246_144_152, "default": True, "doc": "docs/models/flux.md"},
    ],
    "clip_g": [
        {"id": "clip_g", "label": "CLIP-G", "repo": "Comfy-Org/stable-diffusion-3.5",
         "file": "text_encoders/clip_g.safetensors", "size": 1_389_382_176, "default": True, "doc": "docs/models/sd3.md"},
    ],
    "t5xxl": [
        # v1.5.9d: Q8_0 is the default (and 'Download all missing' default). sd.cpp accepts a GGUF
        # on --t5xxl; city96's llama.cpp-named files work since sd.cpp PR #654 (merged 2025-07).
        # Sizes checked 2026-12-05 against Hugging Face HEAD x-linked-size /api/models tree.
        {"id": "Q8_0", "label": "T5-XXL Q8_0 (GGUF, recommended for CPU)", "repo": "city96/t5-v1_1-xxl-encoder-gguf",
         "file": "t5-v1_1-xxl-encoder-Q8_0.gguf", "size": 5_061_584_064, "default": True,
         "note": "Lighter than the full fp16 file (5.06 GB vs 9.79 GB). Recommended on CPU.",
         "doc": "docs/models/flux.md"},
        {"id": "fp16", "label": "T5-XXL fp16 (full safetensors, sd.cpp docs)", "repo": "comfyanonymous/flux_text_encoders",
         "file": "t5xxl_fp16.safetensors", "size": 9_787_841_024, "doc": "docs/models/flux.md"},
        {"id": "Q4_K_M", "label": "T5-XXL Q4_K_M (GGUF, smallest)", "repo": "city96/t5-v1_1-xxl-encoder-gguf",
         "file": "t5-v1_1-xxl-encoder-Q4_K_M.gguf", "size": 2_896_123_072},
    ],
    "umt5": [
        {"id": "Q8_0", "label": "UMT5-XXL Q8_0 (GGUF, sd.cpp docs)", "repo": "city96/umt5-xxl-encoder-gguf",
         "file": "umt5-xxl-encoder-Q8_0.gguf", "size": 6_043_068_256, "default": True, "doc": "docs/models/wan.md"},
        {"id": "fp16", "label": "UMT5-XXL fp16", "repo": "Comfy-Org/Wan-2.1",
         "file": "split_files/text_encoders/umt5_xxl_fp16.safetensors", "size": 11_366_399_385},
    ],
    "vae_wan": [
        {"id": "wan21", "label": "Wan 2.1 VAE", "repo": "Comfy-Org/Wan-2.1",
         "file": "split_files/vae/wan_2.1_vae.safetensors", "size": 253_815_318, "default": True, "doc": "docs/models/wan.md"},
    ],
    "qwen3_4b": [
        {"id": "Q4_K_M", "label": "Qwen3 4B Q4_K_M (GGUF, sd.cpp docs)", "repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
         "file": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "size": 2_497_281_120, "default": True, "doc": "docs/models/z_image.md"},
        {"id": "Q8_0", "label": "Qwen3 4B Q8_0 (GGUF)", "repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
         "file": "Qwen3-4B-Instruct-2507-Q8_0.gguf", "size": 4_280_405_600},
    ],
}
# Server card key the downloaded file is wired to (frontend SD_COMPANIONS).
SERVER_KEYS = {"--vae": "sdVae", "--clip_l": "sdClipL", "--clip_g": "sdClipG", "--t5xxl": "sdT5xxl", "--llm": "sdLlm"}


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit not in {"B", "KB"} else f"{value:.0f} {unit}"
        value /= 1024
    return f"{size} B"


def subfolder_for(component: str) -> str:
    return "vae" if component.startswith("vae") else "text_encoders"


def catalogue() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cid, variants in CATALOGUE.items():
        label, flag, _ = diffusion.COMPONENTS[cid]
        out[cid] = {
            "id": cid,
            "label": label,
            "flag": flag,
            "server_key": SERVER_KEYS.get(flag, ""),
            "subfolder": subfolder_for(cid),
            "variants": [
                {**{k: v for k, v in item.items() if k != "default"}, "default": bool(item.get("default")),
                 "size_human": human_size(int(item["size"])), "filename": Path(item["file"]).name,
                 "url": f"https://huggingface.co/{item['repo']}/resolve/main/{item['file']}"}
                for item in variants
            ],
        }
    return out


def pick_variant(component: str, variant: str = "") -> dict[str, Any]:
    variants = CATALOGUE.get(component)
    if not variants:
        raise HTTPException(status_code=404, detail="No verified download is known for that component.")
    if variant:
        for item in variants:
            if item["id"].lower() == variant.lower():
                return item
        raise HTTPException(status_code=400, detail=f"Unknown variant {variant!r} for {component}.")
    return next((item for item in variants if item.get("default")), variants[0])


def target_folder(component: str) -> Path:
    folder = diffusion.migration_target() / subfolder_for(component)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class ComponentDownloadBody(BaseModel):
    component: str = Field(min_length=1, max_length=40)
    variant: str = Field(default="", max_length=40)


@router.get("/components")
def get_components() -> dict:
    return {"components": catalogue()}


@router.post("/components/download")
async def download_component(body: ComponentDownloadBody) -> dict:
    from backend.marketplace import downloads

    if not re.fullmatch(r"[a-z0-9_]{1,40}", body.component):
        raise HTTPException(status_code=400, detail="Invalid component id.")
    item = pick_variant(body.component, body.variant)
    label, flag, _ = diffusion.COMPONENTS[body.component]
    folder = target_folder(body.component)
    dest = downloads._dest_path(folder, item["repo"], Path(item["file"]).name)
    info = {"component": body.component, "variant": item["id"], "flag": flag, "server_key": SERVER_KEYS.get(flag, ""),
            "label": label, "size": item["size"]}
    try:
        if dest.is_file() and dest.stat().st_size == int(item["size"]):
            return {"ok": True, "already_present": True, "path": str(dest), **info}
    except OSError:
        pass
    result = await downloads.start_download(
        downloads.DownloadStart(repo_id=item["repo"], filename=item["file"], target_folder=str(folder)),
        suffixes=downloads.COMPONENT_SUFFIXES,
    )
    return {**result, "already_present": False, **info}
