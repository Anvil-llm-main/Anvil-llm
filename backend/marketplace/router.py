"""Marketplace HTTP routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.marketplace.downloads import (
    DownloadStart,
    cancel_download,
    get_download,
    list_downloads,
    start_download,
)
from backend.marketplace.huggingface import list_repo_files, search_models

router = APIRouter(prefix="/api/marketplace", tags=["marketplace"])


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


@router.get("/search")
async def marketplace_search(
    q: str = "",
    sort: str = "downloads",
    limit: int = 12,
    category: str = "",
) -> dict:
    try:
        return await search_models(q=q, sort=sort, limit=limit, category=category)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise _http_error(502, f"Could not reach Hugging Face: {exc}") from exc


@router.get("/files")
async def marketplace_files(repo_id: str = Query(..., min_length=3)) -> dict:
    try:
        return await list_repo_files(repo_id)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise _http_error(502, f"Could not list files on Hugging Face: {exc}") from exc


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
        return await start_download(body)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc


@router.delete("/downloads/{download_id}")
async def marketplace_cancel_download(download_id: str) -> dict:
    return await cancel_download(download_id)
