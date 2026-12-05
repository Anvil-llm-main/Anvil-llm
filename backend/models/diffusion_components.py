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


def expected_dest(component: str, item: dict[str, Any]) -> Path:
    """Where a download of this variant is placed, without creating folders."""
    folder = diffusion.migration_target() / subfolder_for(component)
    name = Path(item["file"]).name
    author = str(item.get("repo") or "").split("/", 1)[0]
    if author and re.fullmatch(r"[A-Za-z0-9._+-]+", author):
        return folder / author / name
    return folder / name


def locate_variant(component: str, item: dict[str, Any], *, library: list[dict[str, Any]] | None = None) -> dict[str, str] | None:
    """Find a completed copy of this catalogue variant on disk (exact size).

    Checks the usual download path (``text_encoders/<author>/<file>``), then the
    models library, then a filename search under the component folder — so a file
    already fetched (for example T5-XXL fp16 on 1.5.9c) is seen even if the
    layout differs slightly.
    """
    name = Path(item["file"]).name
    expected = int(item["size"])
    found: list[tuple[int, Path, str]] = []

    def consider(path: Path, model_id: str = "", priority: int = 2) -> None:
        try:
            resolved = path.resolve()
            if not resolved.is_file() or resolved.name != name or resolved.stat().st_size != expected:
                return
        except OSError:
            return
        found.append((priority, resolved, model_id))

    consider(expected_dest(component, item), priority=0)
    for model in library or []:
        path = Path(str(model.get("path") or ""))
        if path.name == name:
            consider(path, str(model.get("id") or ""), priority=1)
    folder = diffusion.migration_target() / subfolder_for(component)
    if folder.is_dir():
        try:
            for path in folder.rglob(name):
                consider(path, priority=2)
        except OSError:
            pass
    if not found:
        return None
    found.sort(key=lambda row: (row[0], len(str(row[1]))))
    path, model_id = found[0][1], found[0][2]
    if not model_id:
        for model in library or []:
            try:
                if Path(str(model.get("path") or "")).resolve() == path:
                    model_id = str(model.get("id") or "")
                    break
            except OSError:
                pass
    return {"path": str(path), "model_id": model_id}


def _library_models() -> list[dict[str, Any]]:
    try:
        from backend.models.scanner import scan_all_models

        return scan_all_models()
    except Exception:
        return []


def path_in_use(path: Path) -> bool:
    """True when a saved image/LLM server still points at this file."""
    try:
        from backend import servers_store

        resolved = path.resolve()
    except Exception:
        return False
    keys = (
        "model", "standbyModel", "standby_model",
        "sdVae", "sdClipL", "sdClipG", "sdT5xxl", "sdLlm",
        "sd_vae", "sd_clip_l", "sd_clip_g", "sd_t5xxl", "sd_llm",
    )
    try:
        configs = servers_store.list_configs()
    except Exception:
        return False
    for item in configs:
        values = [item.get("model"), item.get("standby_model")]
        for blob in (item.get("card") or {}, item.get("start_payload") or {}):
            values.extend(blob.get(key) for key in keys)
        for raw in values:
            if not raw:
                continue
            try:
                if Path(str(raw)).resolve() == resolved:
                    return True
            except OSError:
                if str(raw) == str(path):
                    return True
    return False


def catalogue() -> dict[str, Any]:
    library = _library_models()
    out: dict[str, Any] = {}
    for cid, variants in CATALOGUE.items():
        label, flag, _ = diffusion.COMPONENTS[cid]
        enriched = []
        for item in variants:
            located = locate_variant(cid, item, library=library)
            enriched.append({
                **{k: v for k, v in item.items() if k != "default"},
                "default": bool(item.get("default")),
                "size_human": human_size(int(item["size"])),
                "filename": Path(item["file"]).name,
                "url": f"https://huggingface.co/{item['repo']}/resolve/main/{item['file']}",
                "present": bool(located),
                "path": (located or {}).get("path") or "",
                "model_id": (located or {}).get("model_id") or "",
            })
        out[cid] = {
            "id": cid,
            "label": label,
            "flag": flag,
            "server_key": SERVER_KEYS.get(flag, ""),
            "subfolder": subfolder_for(cid),
            "variants": enriched,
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
    info = {"component": body.component, "variant": item["id"], "flag": flag, "server_key": SERVER_KEYS.get(flag, ""),
            "label": label, "size": item["size"]}
    located = locate_variant(body.component, item, library=_library_models())
    if located:
        return {"ok": True, "already_present": True, "path": located["path"], **info}
    folder = target_folder(body.component)
    result = await downloads.start_download(
        downloads.DownloadStart(repo_id=item["repo"], filename=item["file"], target_folder=str(folder)),
        suffixes=downloads.COMPONENT_SUFFIXES,
    )
    return {**result, "already_present": False, **info}


class ComponentDeleteBody(BaseModel):
    component: str = Field(min_length=1, max_length=40)
    variant: str = Field(min_length=1, max_length=40)


@router.post("/components/delete")
def delete_component_variant(body: ComponentDeleteBody) -> dict:
    """Remove an unused catalogue variant. The file currently wired to a server is refused."""
    from backend.models.scanner import _configured_root_for, _unlink_model_file, is_folder_writable

    if not re.fullmatch(r"[a-z0-9_]{1,40}", body.component):
        raise HTTPException(status_code=400, detail="Invalid component id.")
    item = pick_variant(body.component, body.variant)
    located = locate_variant(body.component, item, library=_library_models())
    if not located:
        raise HTTPException(status_code=404, detail="That version is not on disk.")
    path = Path(located["path"])
    try:
        path = path.resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Could not resolve that file: {exc}") from exc
    if path_in_use(path):
        raise HTTPException(status_code=409, detail="That file is in use by a server. Switch to another version first.")
    root = _configured_root_for(path)
    if root is None:
        raise HTTPException(status_code=403, detail="Refusing to delete a file outside the configured model folders.")
    if not is_folder_writable(root):
        raise HTTPException(status_code=403, detail="This file is on a read-only mount and cannot be deleted.")
    _unlink_model_file(path)
    return {"ok": True, "deleted": str(path), "component": body.component, "variant": item["id"],
            "filename": Path(item["file"]).name}
