"""HTTP routes for the Hugging Face marketplace (GGUF and image safetensors)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.marketplace.downloads import (
    COMPONENT_SUFFIXES,
    DownloadStart,
    acknowledge_download,
    cancel_download,
    pause_download,
    resume_download,
    get_download,
    list_downloads,
    start_download,
)
from backend.marketplace.huggingface import list_repo_files, normalize_format
from backend.marketplace.modelscope import ModelScopeListError, list_modelscope_files
from backend.marketplace.ollama import list_ollama_files
from backend.marketplace.sources import (
    add_source,
    combined_search,
    delete_source,
    list_custom_files,
    list_sources,
    patch_source,
)

router = APIRouter(prefix="/api/marketplace", tags=["marketplace"])


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


class SourceCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    url: str = Field(..., min_length=8, max_length=2000)


class SourcePatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    enabled: bool | None = None


@router.get("/search")
async def marketplace_search(
    q: str = "",
    sort: str = "downloads",
    limit: int = 24,
    offset: int = 0,
    category: str = "",
    source: str = "all",
    max_vram_gb: float | None = None,
    fit_hardware: bool = False,
    format: str = "gguf",
    nsfw: bool = False,
) -> dict:
    try:
        result = await combined_search(
            q=q,
            sort=sort,
            limit=limit,
            offset=offset,
            category=category,
            source=source,
            max_vram_gb=max_vram_gb,
            fit_hardware=fit_hardware,
            file_format=format,
        )
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise _http_error(502, f"Could not reach the marketplace: {exc}") from exc
    if not nsfw:
        # v1.6.2: Marketplace NSFW switch (default off) hides repos tagged not-for-all-audiences.
        models = result.get("models") or []
        kept = [m for m in models if not _is_nsfw_card(m)]
        if len(kept) != len(models):
            result = {**result, "models": kept, "count": len(kept), "nsfw_hidden": len(models) - len(kept)}
    return result


def _is_nsfw_card(card: dict) -> bool:
    tags = {str(t).strip().lower() for t in (card.get("tags") or [])}
    return "not-for-all-audiences" in tags or "nsfw" in tags or bool(card.get("nsfw"))


@router.get("/files")
async def marketplace_files(
    repo_id: str = Query(..., min_length=1),
    source: str = "huggingface",
    format: str = "gguf",
) -> dict:
    try:
        source_key = (source or "huggingface").strip() or "huggingface"
        fmt = normalize_format(format)
        if source_key in {"huggingface", "hf", "all", ""}:
            return await list_repo_files(repo_id, file_format=fmt)
        if source_key == "ollama":
            return await list_ollama_files(repo_id)
        if source_key == "modelscope":
            return await list_modelscope_files(repo_id)
        return await list_custom_files(source_key, repo_id)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    except KeyError as exc:
        raise _http_error(404, exc.args[0] if exc.args else "Not found.") from exc
    except ModelScopeListError as exc:
        raise HTTPException(
            status_code=502,
            detail={"message": exc.message, "page_url": exc.page_url, "source": "modelscope"},
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise _http_error(502, f"Could not list files: {exc}") from exc


@router.get("/sources")
def marketplace_sources() -> dict:
    return list_sources()


@router.post("/sources")
def marketplace_add_source(body: SourceCreate) -> dict:
    try:
        return add_source(body.name, body.url)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc


@router.patch("/sources/{source_id}")
def marketplace_patch_source(source_id: str, body: SourcePatch) -> dict:
    try:
        return patch_source(source_id, name=body.name, enabled=body.enabled)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    except KeyError as exc:
        raise _http_error(404, exc.args[0] if exc.args else "Not found.") from exc


@router.delete("/sources/{source_id}")
def marketplace_delete_source(source_id: str) -> dict:
    try:
        return delete_source(source_id)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    except KeyError as exc:
        raise _http_error(404, exc.args[0] if exc.args else "Not found.") from exc


@router.get("/downloads")
def marketplace_downloads() -> dict:
    return list_downloads()


@router.get("/downloads/{download_id}")
def marketplace_download(download_id: str) -> dict:
    job = get_download(download_id)
    if not job:
        raise _http_error(404, "Download was not found.")
    return {"download": job}


@router.post("/downloads")
async def marketplace_start_download(body: DownloadStart) -> dict:
    try:
        # v1.5.9y: allow .safetensors / .sft image checkpoints as well as GGUF.
        return await start_download(body, suffixes=COMPONENT_SUFFIXES)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc


@router.post("/downloads/{download_id}/ack")
def marketplace_ack_download(download_id: str) -> dict:
    """v1.5.5: the "Download finished" notice was shown; never show it again for this job."""
    return acknowledge_download(download_id)


@router.post("/downloads/{download_id}/pause")
async def marketplace_pause_download(download_id: str) -> dict:
    return await pause_download(download_id)


@router.post("/downloads/{download_id}/resume")
async def marketplace_resume_download(download_id: str) -> dict:
    return await resume_download(download_id)


@router.delete("/downloads/{download_id}")
async def marketplace_cancel_download(download_id: str) -> dict:
    return await cancel_download(download_id)
