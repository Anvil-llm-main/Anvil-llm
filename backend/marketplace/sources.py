"""Custom JSON marketplace catalogs, stored in SQLite."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from threading import Lock
from typing import Any
from urllib.parse import urlparse

import httpx

from backend.config import _init_schema, connect
from backend.marketplace.huggingface import (
    CACHE_TTL,
    USER_AGENT,
    enrich_size_fields,
    host_memory_budget,
    infer_quant,
    marketplace_capabilities,
    search_models,
    normalize_format,
    vram_fit_badge,
    _public_budget,
)
from backend.marketplace.modelscope import search_modelscope
from backend.marketplace.ollama import search_ollama
from backend.models.scanner import size_human

HF_SOURCE = {
    "id": "huggingface",
    "name": "Hugging Face",
    "url": "https://huggingface.co",
    "enabled": True,
    "builtin": True,
    "created_at": "",
}
OLLAMA_SOURCE = {
    "id": "ollama",
    "name": "Ollama Library",
    "url": "https://ollama.com/library",
    "enabled": True,
    "builtin": True,
    "created_at": "",
}
MODELSCOPE_SOURCE = {
    "id": "modelscope",
    "name": "ModelScope",
    "url": "https://modelscope.cn",
    "enabled": True,
    "builtin": True,
    "created_at": "",
}
BUILTIN_SOURCES = [HF_SOURCE, OLLAMA_SOURCE, MODELSCOPE_SOURCE]
RESERVED_IDS = {"huggingface", "hf", "ollama", "modelscope", "all"}
SOURCE_ID_RE = re.compile(r"^src_[a-f0-9]{8,12}$")
REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,198}[A-Za-z0-9]$|^[A-Za-z0-9]$")
FEED_TIMEOUT = 8.0
PROVIDER_TIMEOUT_DEFAULT = 10.0

_FEED_CACHE: dict[str, tuple[float, Any]] = {}
_FEED_LOCK = Lock()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_http_url(raw: str, *, what: str = "URL") -> str:
    text = str(raw or "").strip()
    if not text:
        raise ValueError(f"{what} is required.")
    parsed = urlparse(text)
    if parsed.scheme in {"file", "javascript", "data", "vbscript", "about", "blob"} or parsed.scheme not in {
        "http",
        "https",
    } or not parsed.netloc:
        raise ValueError(f"{what} must be an http:// or https:// address.")
    return text


def validate_custom_repo_id(raw: str) -> str:
    repo_id = str(raw or "").strip().strip("/")
    if not repo_id or ".." in repo_id.split("/") or "\x00" in repo_id or not REPO_ID_RE.fullmatch(repo_id):
        raise ValueError("repo_id is not valid.")
    return repo_id


def _row_to_source(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "url": row["url"],
        "enabled": bool(row["enabled"]),
        "builtin": False,
        "created_at": row["created_at"] or "",
    }


def list_custom_sources() -> list[dict[str, Any]]:
    with connect() as conn:
        _init_schema(conn)
        rows = conn.execute(
            "SELECT id, name, url, enabled, created_at FROM marketplace_sources ORDER BY created_at ASC, name COLLATE NOCASE"
        ).fetchall()
    return [_row_to_source(row) for row in rows]


def list_sources() -> dict[str, Any]:
    sources = [dict(item) for item in BUILTIN_SOURCES] + list_custom_sources()
    return {"sources": sources, "count": len(sources)}


def get_custom_source(source_id: str) -> dict[str, Any] | None:
    sid = str(source_id or "").strip()
    if not sid or sid in RESERVED_IDS:
        return None
    with connect() as conn:
        _init_schema(conn)
        row = conn.execute(
            "SELECT id, name, url, enabled, created_at FROM marketplace_sources WHERE id = ?",
            (sid,),
        ).fetchone()
    return _row_to_source(row) if row else None


def patch_source(source_id: str, *, name: str | None = None, enabled: bool | None = None) -> dict[str, Any]:
    sid = str(source_id or "").strip()
    if sid in RESERVED_IDS:
        raise ValueError("Built-in marketplace sources cannot be changed.")
    current = get_custom_source(sid)
    if not current:
        raise KeyError("Source was not found.")
    label = current["name"]
    if name is not None:
        label = str(name).strip()
        if not label or len(label) > 80:
            raise ValueError("Name must be between 1 and 80 characters.")
    flag = current["enabled"] if enabled is None else bool(enabled)
    with connect() as conn:
        _init_schema(conn)
        conn.execute(
            "UPDATE marketplace_sources SET name = ?, enabled = ? WHERE id = ?",
            (label, 1 if flag else 0, sid),
        )
    updated = get_custom_source(sid)
    if not updated:
        raise KeyError("Source was not found.")
    return {"ok": True, "source": updated}


def delete_source(source_id: str) -> dict[str, Any]:
    sid = str(source_id or "").strip()
    if sid in RESERVED_IDS:
        raise ValueError("Built-in marketplace sources cannot be deleted.")
    current = get_custom_source(sid)
    if not current:
        raise KeyError("Source was not found.")
    with connect() as conn:
        _init_schema(conn)
        conn.execute("DELETE FROM marketplace_sources WHERE id = ?", (sid,))
    with _FEED_LOCK:
        _FEED_CACHE.pop(current["url"], None)
    return {"ok": True, "id": sid}


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _catalog_rows(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("models", "repos", "items"):
            if isinstance(raw.get(key), list):
                return list(raw[key])
    return []


def parse_catalog(raw: Any, source_id: str, source_name: str) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for entry in _catalog_rows(raw):
        if not isinstance(entry, dict):
            continue
        repo_id = str(entry.get("id") or entry.get("repo_id") or "").strip().strip("/")
        if not repo_id:
            continue
        try:
            repo_id = validate_custom_repo_id(repo_id)
        except ValueError:
            continue
        name = str(entry.get("name") or repo_id).strip() or repo_id
        author = str(entry.get("author") or "")
        if not author and "/" in repo_id:
            author = repo_id.split("/", 1)[0]
        tags = entry.get("tags") if isinstance(entry.get("tags"), list) else []
        tags = [str(tag) for tag in tags if str(tag).strip()]
        page_url = str(entry.get("url") or entry.get("hf_url") or entry.get("page_url") or "").strip()
        if page_url:
            try:
                page_url = validate_http_url(page_url, what="Model URL")
            except ValueError:
                page_url = ""
        files = []
        raw_files = entry.get("files") if isinstance(entry.get("files"), list) else []
        for item in raw_files:
            if not isinstance(item, dict):
                continue
            filename = str(item.get("filename") or item.get("name") or item.get("path") or "").strip()
            file_url = str(item.get("url") or item.get("download_url") or "").strip()
            if not filename or not filename.lower().endswith(".gguf"):
                continue
            try:
                file_url = validate_http_url(file_url, what="File URL")
            except ValueError:
                continue
            size = _as_int(item.get("size_bytes") if item.get("size_bytes") is not None else item.get("size"))
            files.append(
                {
                    "filename": filename,
                    "basename": filename.rsplit("/", 1)[-1],
                    "size_bytes": size,
                    "size_human": size_human(size),
                    "quant": infer_quant(filename),
                    "download_url": file_url,
                }
            )
        card = {
            "repo_id": repo_id,
            "author": author,
            "name": name,
            "description": str(entry.get("description") or ""),
            "downloads": _as_int(entry.get("downloads")),
            "likes": _as_int(entry.get("likes")),
            "last_modified": str(entry.get("last_modified") or entry.get("lastModified") or ""),
            "tags": tags,
            "pipeline_tag": str(entry.get("pipeline_tag") or ""),
            "capabilities": marketplace_capabilities(repo_id, tags, str(entry.get("pipeline_tag") or "")),
            "hf_url": page_url,
            "source_id": source_id,
            "source_name": source_name,
            "files": files,
            "file_count": len(files),
        }
        models.append(enrich_size_fields(card))
    return models


def _cache_get(url: str):
    with _FEED_LOCK:
        hit = _FEED_CACHE.get(url)
        if not hit:
            return None
        expires, value = hit
        if expires < time.time():
            _FEED_CACHE.pop(url, None)
            return None
        return value


def _cache_set(url: str, value: Any) -> Any:
    with _FEED_LOCK:
        _FEED_CACHE[url] = (time.time() + CACHE_TTL, value)
    return value


async def fetch_feed(source: dict[str, Any]) -> list[dict[str, Any]]:
    url = source["url"]
    cached = _cache_get(url)
    if cached is not None:
        # Re-tag in case the source was renamed.
        models = []
        for item in cached:
            models.append({**item, "source_id": source["id"], "source_name": source["name"]})
        return models
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    async with httpx.AsyncClient(timeout=FEED_TIMEOUT, follow_redirects=True, headers=headers) as client:
        response = await client.get(url)
        response.raise_for_status()
        try:
            raw = response.json()
        except Exception as exc:  # noqa: BLE001
            raise ValueError("Feed did not return valid JSON.") from exc
    models = parse_catalog(raw, source["id"], source["name"])
    return _cache_set(url, models)


def preview_feed_url(url: str) -> tuple[int, str]:
    """Synchronous check used when saving a source."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    try:
        with httpx.Client(timeout=FEED_TIMEOUT, follow_redirects=True, headers=headers) as client:
            response = client.get(url)
            response.raise_for_status()
            raw = response.json()
    except Exception as exc:  # noqa: BLE001
        return 0, str(exc) or "Could not load that JSON feed."
    models = parse_catalog(raw, "preview", "preview")
    return len(models), ""


def add_source(name: str, url: str) -> dict[str, Any]:
    label = str(name or "").strip()
    if not label or len(label) > 80:
        raise ValueError("Name must be between 1 and 80 characters.")
    feed_url = validate_http_url(url, what="JSON URL")
    source_id = f"src_{uuid.uuid4().hex[:10]}"
    created = _now()
    with connect() as conn:
        _init_schema(conn)
        conn.execute(
            "INSERT INTO marketplace_sources (id, name, url, enabled, created_at) VALUES (?, ?, ?, 1, ?)",
            (source_id, label, feed_url, created),
        )
    source = {
        "id": source_id,
        "name": label,
        "url": feed_url,
        "enabled": True,
        "builtin": False,
        "created_at": created,
    }
    count, warning = preview_feed_url(feed_url)
    return {"ok": True, "source": source, "model_count": count, "warning": warning}


def public_card(card: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in card.items() if key != "files"}


def _matches_query(card: dict[str, Any], query: str) -> bool:
    if not query:
        return True
    needle = query.lower()
    hay = " ".join(
        [
            str(card.get("repo_id") or ""),
            str(card.get("name") or ""),
            str(card.get("author") or ""),
            str(card.get("description") or ""),
            " ".join(card.get("tags") or []),
        ]
    ).lower()
    return needle in hay


def _sort_models(models: list[dict[str, Any]], sort_key: str) -> list[dict[str, Any]]:
    def key(item: dict[str, Any]):
        if sort_key == "likes":
            return int(item.get("likes") or 0)
        if sort_key == "lastModified":
            return str(item.get("last_modified") or "")
        return int(item.get("downloads") or 0)

    return sorted(models, key=key, reverse=True)


def hardware_budget_gb(budget: dict[str, Any] | None = None) -> float | None:
    info = budget or host_memory_budget()
    if info.get("has_gpu") and int(info.get("vram_bytes") or 0) > 0:
        return int(info["vram_bytes"]) / (1024 ** 3)
    ram = int(info.get("ram_bytes") or 0)
    if ram > 0:
        return ram / (1024 ** 3)
    return None


def _file_payload(file: dict[str, Any], budget: dict[str, Any]) -> dict[str, Any]:
    fit = vram_fit_badge(int(file.get("size_bytes") or 0), budget)
    return {
        **{key: value for key, value in file.items()},
        "fit": fit["label"],
        "fit_kind": fit["kind"],
    }


async def list_custom_files(source_id: str, repo_id: str) -> dict[str, Any]:
    source = get_custom_source(source_id)
    if not source:
        raise KeyError("Source was not found.")
    if not source["enabled"]:
        raise ValueError("That source is disabled.")
    repo = validate_custom_repo_id(repo_id)
    models = await fetch_feed(source)
    match = next((item for item in models if item.get("repo_id") == repo), None)
    if not match:
        raise KeyError("Repository was not found in that catalog.")
    budget = host_memory_budget()
    files = [_file_payload(item, budget) for item in match.get("files") or []]
    files.sort(key=lambda item: (item["size_bytes"] or 10**18, item["filename"]))
    return {
        "repo_id": repo,
        "hf_url": match.get("hf_url") or "",
        "files": files,
        "count": len(files),
        "budget": _public_budget(budget),
        "source_id": source["id"],
        "source_name": source["name"],
        "cached": False,
    }


async def resolve_custom_download_url(source_id: str, repo_id: str, filename: str) -> str:
    payload = await list_custom_files(source_id, repo_id)
    wanted = str(filename or "").strip()
    for item in payload.get("files") or []:
        if item.get("filename") == wanted or item.get("basename") == wanted:
            return validate_http_url(item.get("download_url") or "", what="Download URL")
    raise ValueError("That file is not listed in the selected catalog.")



def provider_timeout() -> float:
    try:
        value = float(os.environ.get("LLM_DASH_PROVIDER_TIMEOUT") or PROVIDER_TIMEOUT_DEFAULT)
    except (TypeError, ValueError):
        value = PROVIDER_TIMEOUT_DEFAULT
    return max(1.0, min(value, 30.0))


def _provider_warning(name: str, exc: BaseException) -> str:
    if isinstance(exc, asyncio.TimeoutError):
        return f"Could not reach {name} in time."
    return f"Could not reach {name}: {exc}"


async def _run_provider(coro: Any, *, timeout: float) -> list[dict[str, Any]] | Exception:
    try:
        result = await asyncio.wait_for(coro, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return exc
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        return list(result.get("models") or [])
    return []


async def _search_custom_source(item: dict[str, Any], query: str, category_key: str) -> list[dict[str, Any]]:
    from backend.marketplace.huggingface import _matches_category

    cards = await fetch_feed(item)
    matches: list[dict[str, Any]] = []
    for card in cards:
        if not _matches_query(card, query):
            continue
        if not _matches_category(card, category_key):
            continue
        matches.append(public_card(card))
    return matches


async def combined_search(
    q: str = "",
    sort: str = "downloads",
    limit: int = 24,
    offset: int = 0,
    category: str = "",
    source: str = "all",
    max_vram_gb: float | None = None,
    fit_hardware: bool = False,
    file_format: str = "gguf",
) -> dict[str, Any]:
    from backend.marketplace.huggingface import apply_vram_filter, _matches_category

    query = str(q or "").strip()
    sort_key = sort if sort in {"downloads", "likes", "lastModified"} else "downloads"
    try:
        cap = max(1, min(int(limit or 24), 200))
    except (TypeError, ValueError):
        cap = 24
    try:
        skip = max(0, int(offset or 0))
    except (TypeError, ValueError):
        skip = 0
    category_key = str(category or "all").strip().lower()
    source_key = str(source or "all").strip() or "all"
    fmt = normalize_format(file_format)
    budget = host_memory_budget()
    cap_gb = None
    if fit_hardware:
        cap_gb = hardware_budget_gb(budget)
    elif max_vram_gb is not None:
        try:
            value = float(max_vram_gb)
        except (TypeError, ValueError):
            value = 0
        if value > 0:
            cap_gb = value

    warnings: list[dict[str, str]] = []
    models: list[dict[str, Any]] = []
    include_hf = source_key in {"all", "huggingface", "hf"}
    include_ollama = source_key in {"all", "ollama"}
    include_modelscope = source_key in {"all", "modelscope"}
    include_custom = source_key == "all" or (source_key not in RESERVED_IDS and source_key != "")
    if fmt == "safetensors":
        # ModelScope, Ollama and custom JSON catalogs stay GGUF-only for this release.
        if source_key not in {"all", "huggingface", "hf", ""}:
            warnings.append(
                {
                    "source_id": source_key,
                    "source_name": source_key,
                    "message": "Image models (safetensors) are only listed from Hugging Face. ModelScope and Ollama stay GGUF-only.",
                }
            )
        include_hf = source_key in {"all", "huggingface", "hf", ""}
        include_ollama = False
        include_modelscope = False
        include_custom = False
    isolated = source_key == "all"
    timeout = provider_timeout()
    wide_limit = cap + skip
    if cap_gb is not None or category_key not in {"", "all"}:
        wide_limit = min(200, max((cap + skip) * 6, 48))

    custom_sources: list[dict[str, Any]] = []
    if include_custom:
        if source_key == "all":
            custom_sources = [item for item in list_custom_sources() if item["enabled"]]
        else:
            found = get_custom_source(source_key)
            if not found:
                raise ValueError("Source was not found.")
            if not found["enabled"]:
                raise ValueError("That source is disabled.")
            custom_sources = [found]

    jobs: list[tuple[str, str, Any]] = []
    if include_hf:
        jobs.append(("huggingface", "Hugging Face", search_models(q=query, sort=sort_key, limit=wide_limit, category=category_key, file_format=fmt)))
    if include_ollama:
        jobs.append(("ollama", "Ollama Library", search_ollama(q=query, sort=sort_key, limit=wide_limit, category=category_key)))
    if include_modelscope:
        jobs.append(("modelscope", "ModelScope", search_modelscope(q=query, sort=sort_key, limit=wide_limit, category=category_key)))
    for item in custom_sources:
        jobs.append((item["id"], item["name"], _search_custom_source(item, query, category_key)))

    if jobs:
        results = await asyncio.gather(
            *[_run_provider(coro, timeout=timeout) for _, _, coro in jobs],
            return_exceptions=False,
        )
        for (source_id, source_name, _), result in zip(jobs, results):
            if isinstance(result, Exception):
                if not isolated:
                    raise result
                warnings.append(
                    {
                        "source_id": source_id,
                        "source_name": source_name,
                        "message": _provider_warning(source_name, result),
                    }
                )
                continue
            models.extend(result)

    models = _sort_models(models, sort_key)
    filtered = apply_vram_filter(models, cap_gb, len(models) or cap)
    total = len(filtered)
    page = filtered[skip : skip + cap]
    return {
        "models": page,
        "count": len(page),
        "total": total,
        "has_more": skip + len(page) < total,
        "q": query,
        "sort": sort_key,
        "limit": cap,
        "offset": skip,
        "category": category_key or "all",
        "source": source_key,
        "format": fmt,
        "max_vram_gb": cap_gb,
        "budget": _public_budget(budget),
        "warnings": warnings,
        "cached": False,
    }
