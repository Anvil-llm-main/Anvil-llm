"""ModelScope marketplace provider (OpenAPI search + repo file listing)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from backend.marketplace.huggingface import (
    CACHE_TTL,
    USER_AGENT,
    enrich_size_fields,
    estimated_min_vram_gb,
    host_memory_budget,
    infer_quant,
    marketplace_capabilities,
    validate_repo_id,
    vram_fit_badge,
    _cache_get,
    _cache_set,
    _matches_category,
    _public_budget,
)
from backend.models.scanner import size_human

MODELSCOPE_SITE_DEFAULT = "https://modelscope.cn"
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,98}/[A-Za-z0-9][A-Za-z0-9._-]{0,198}$")
SORT_MAP = {"downloads": "downloads", "likes": "likes", "lastModified": "last_modified"}


class ModelScopeListError(RuntimeError):
    def __init__(self, message: str, page_url: str = ""):
        super().__init__(message)
        self.message = message
        self.page_url = page_url


def clean_modelscope_error(exc: BaseException, repo_id: str = "", *, rate_limited: bool = False) -> str:
    text = str(exc or "")
    if rate_limited or "10013201001" in text or "过于频繁" in text:
        return "ModelScope is temporarily rate-limiting file listing. Try again in a moment, or open the repo on ModelScope."
    if "404" in text or "record not found" in text.lower() or "resource not found" in text.lower():
        return "This repository is not available on the current ModelScope mirror, or its file list could not be found."
    if "403" in text:
        return "ModelScope refused the file listing request. Try again shortly, or open the repo on ModelScope."
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"request[_-]?id=\S+", "", text, flags=re.I)
    text = re.sub(r"unihub\S*", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" :-")
    if not text or len(text) > 220:
        return "Could not list GGUF files on ModelScope."
    return text


def modelscope_site() -> str:
    return (os.environ.get("LLM_DASH_MODELSCOPE_SITE") or MODELSCOPE_SITE_DEFAULT).rstrip("/")


def modelscope_sites() -> list[str]:
    extra = os.environ.get("LLM_DASH_MODELSCOPE_SITES")
    if extra:
        return [item.strip().rstrip("/") for item in extra.split(",") if item.strip()]
    primary = modelscope_site()
    if os.environ.get("LLM_DASH_MODELSCOPE_SITE"):
        return [primary]
    sites = [primary]
    for item in ("https://www.modelscope.ai", "https://modelscope.cn"):
        if item not in sites:
            sites.append(item)
    return sites


def validate_modelscope_repo(raw: str) -> str:
    repo = str(raw or "").strip().strip("/")
    if not repo or ".." in repo or "\x00" in repo or not REPO_RE.fullmatch(repo):
        # Reuse the same author/name shape Hugging Face uses.
        try:
            return validate_repo_id(repo)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("repo_id is not a valid ModelScope repository.") from exc
    return repo


def modelscope_page_url(repo_id: str) -> str:
    return f"{modelscope_site()}/models/{repo_id}"


def modelscope_resolve_url(repo_id: str, path: str, revision: str = "master", site: str | None = None) -> str:
    parts = "/".join(quote(part, safe="") for part in str(path).split("/") if part)
    owner, _, name = repo_id.partition("/")
    owner_q = quote(owner, safe="")
    name_q = quote(name, safe="")
    rev = quote(str(revision or "master"), safe="")
    base = (site or modelscope_site()).rstrip("/")
    return f"{base}/models/{owner_q}/{name_q}/resolve/{rev}/{parts}"


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _params_billions(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    if value >= 1000:
        value = value / 1_000_000_000
    return round(value, 4)


def _model_card(raw: dict[str, Any]) -> dict[str, Any] | None:
    repo_id = str(raw.get("id") or "").strip().strip("/")
    if not repo_id or not REPO_RE.fullmatch(repo_id):
        return None
    if raw.get("private"):
        return None
    author, _, name = repo_id.partition("/")
    tags = [str(item) for item in (raw.get("tags") or []) if item]
    tasks = [str(item) for item in (raw.get("tasks") or []) if item]
    pipeline = tasks[0] if tasks else ""
    page = modelscope_page_url(repo_id)
    card = {
        "repo_id": repo_id,
        "author": author,
        "name": raw.get("display_name") or name or repo_id,
        "downloads": _as_int(raw.get("downloads")),
        "likes": _as_int(raw.get("likes")),
        "last_modified": raw.get("last_modified") or raw.get("lastModified") or "",
        "tags": tags + [f"task:{item}" for item in tasks],
        "pipeline_tag": pipeline,
        "capabilities": marketplace_capabilities(repo_id, tags + tasks, pipeline),
        "hf_url": page,
        "page_url": page,
        "source_id": "modelscope",
        "source_name": "ModelScope",
        "description": raw.get("description") or "",
    }
    card = enrich_size_fields(card)
    billions = _params_billions(raw.get("params"))
    if billions and not card.get("param_billions"):
        card["param_billions"] = billions
        card["estimated_min_vram_gb"] = estimated_min_vram_gb(billions)
        card["size_unknown"] = False
    elif billions and billions < float(card.get("param_billions") or billions):
        # Prefer the API param count when the name overstates the size.
        card["param_billions"] = billions
        card["estimated_min_vram_gb"] = estimated_min_vram_gb(billions)
        card["size_unknown"] = False
    return card


def _is_rate_limited(exc: BaseException) -> bool:
    text = str(exc)
    return "403" in text or "10013201001" in text or "过于频繁" in text


async def _get_json(url: str, *, params: dict | None = None, timeout: float = 10.0) -> Any:
    headers = {
        "User-Agent": f"{USER_AGENT} (Anvil-LLM; +https://github.com/ggml-org/llama.cpp)",
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
    }
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers) as client:
        response = await client.get(url, params=params)
        if response.status_code >= 400:
            detail = ""
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    detail = str(payload.get("Message") or payload.get("message") or payload.get("detail") or "")
            except Exception:  # noqa: BLE001
                detail = (response.text or "")[:200]
            raise RuntimeError(f"ModelScope HTTP {response.status_code} for {url}: {detail}".strip())
        return response.json()


async def search_modelscope(
    q: str = "",
    sort: str = "downloads",
    limit: int = 12,
    category: str = "",
) -> dict[str, Any]:
    query = str(q or "").strip()
    try:
        cap = max(1, min(int(limit or 12), 100))
    except (TypeError, ValueError):
        cap = 12
    category_key = str(category or "all").strip().lower()
    sort_key = sort if sort in SORT_MAP else "downloads"
    cache_key = ("modelscope-search", query.lower(), cap, category_key, sort_key)
    cached = _cache_get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    page_size = cap
    if category_key not in {"", "all"}:
        page_size = min(50, max(cap * 3, 24))
    params: dict[str, Any] = {
        "filter.library": "gguf",
        "sort": SORT_MAP[sort_key],
        "page_size": page_size,
        "page_number": 1,
    }
    if query:
        params["search"] = query
    raw = None
    last_error: Exception | None = None
    for site in modelscope_sites():
        try:
            raw = await _get_json(f"{site}/openapi/v1/models", params=params)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue
    if raw is None:
        raise last_error or RuntimeError("Could not reach ModelScope.")
    rows: list[Any] = []
    if isinstance(raw, dict):
        data = raw.get("data") if isinstance(raw.get("data"), dict) else raw
        rows = data.get("models") or data.get("Models") or []
    cards = [card for item in rows if isinstance(item, dict) and (card := _model_card(item))]
    if category_key not in {"", "all"}:
        cards = [card for card in cards if _matches_category(card, category_key)]
    payload = {
        "models": cards[:cap],
        "count": len(cards[:cap]),
        "q": query,
        "sort": sort_key,
        "limit": cap,
        "category": category_key or "all",
        "source": "modelscope",
        "cached": False,
    }
    return _cache_set(cache_key, payload)


def _file_entries(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if not isinstance(raw, dict):
        return []
    data = raw.get("Data") if isinstance(raw.get("Data"), dict) else raw.get("data")
    if isinstance(data, dict):
        files = data.get("Files") or data.get("files") or []
        return [item for item in files if isinstance(item, dict)]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    files = raw.get("Files") or raw.get("files") or []
    return [item for item in files if isinstance(item, dict)] if isinstance(files, list) else []


def _collect_gguf(entries: list[dict[str, Any]], repo_id: str, revision: str, budget: dict[str, Any], site: str | None = None) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for entry in entries:
        path = entry.get("Path") or entry.get("path") or entry.get("Name") or entry.get("name") or ""
        kind = str(entry.get("Type") or entry.get("type") or "blob").lower()
        if kind not in {"file", "blob", ""} or not path or not str(path).lower().endswith(".gguf"):
            continue
        if Path(str(path)).name.startswith("."):
            continue
        size = _as_int(entry.get("Size") if entry.get("Size") is not None else entry.get("size"))
        fit = vram_fit_badge(size, budget)
        files.append(
            {
                "filename": path,
                "basename": Path(str(path)).name,
                "size_bytes": size,
                "size_human": size_human(size),
                "quant": infer_quant(path),
                "download_url": modelscope_resolve_url(repo_id, path, revision, site=site),
                "fit": fit["label"],
                "fit_kind": fit["kind"],
            }
        )
    from backend.models.shards import group_marketplace_files

    return group_marketplace_files(files, budget=budget, fit_fn=vram_fit_badge)


async def list_modelscope_files(repo_id: str) -> dict[str, Any]:
    repo = validate_modelscope_repo(repo_id)
    cache_key = ("modelscope-files", repo, "split")
    cached = _cache_get(cache_key)
    budget = host_memory_budget()
    if cached is not None:
        files = []
        for item in cached["files"]:
            fit = vram_fit_badge(item["size_bytes"], budget)
            files.append({**item, "fit": fit["label"], "fit_kind": fit["kind"]})
        return {**cached, "files": files, "cached": True, "budget": _public_budget(budget)}

    files: list[dict[str, Any]] = []
    revision = "master"
    used_site = modelscope_site()
    last_error: Exception | None = None
    rate_limited = False
    saw_not_found = False
    for site in modelscope_sites():
        site_failed = False
        for rev in ("master", "main", ""):
            url = f"{site}/api/v1/models/{repo}/repo/files"
            params: dict[str, str] = {"Recursive": "true"}
            if rev:
                params["Revision"] = rev
            try:
                raw = await _get_json(url, params=params)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if _is_rate_limited(exc):
                    rate_limited = True
                    site_failed = True
                    break
                if "404" in str(exc) or "not found" in str(exc).lower():
                    saw_not_found = True
                continue
            files = _collect_gguf(_file_entries(raw), repo, rev or "master", budget, site=site)
            if files:
                revision = rev or "master"
                used_site = site
                break
        if files:
            break
        if site_failed:
            continue
    if not files and last_error:
        message = clean_modelscope_error(last_error, repo, rate_limited=rate_limited)
        if rate_limited and saw_not_found:
            message = "ModelScope's primary file API is busy, and this repo is not on the international mirror. Open it on ModelScope to browse files."
        raise ModelScopeListError(message, modelscope_page_url(repo)) from last_error
    page = f"{used_site}/models/{repo}"
    payload = {
        "repo_id": repo,
        "hf_url": page,
        "page_url": page,
        "source_id": "modelscope",
        "files": files,
        "count": len(files),
        "budget": _public_budget(budget),
        "cached": False,
        "revision": revision,
    }
    return _cache_set(cache_key, payload, ttl=CACHE_TTL)


async def resolve_modelscope_download_url(repo_id: str, filename: str) -> str:
    wanted = str(filename or "").strip().lstrip("/")
    payload = await list_modelscope_files(repo_id)
    for item in payload.get("files") or []:
        if item.get("filename") == wanted or item.get("basename") == wanted:
            url = str(item.get("download_url") or "")
            if url.startswith("https://") or url.startswith("http://"):
                return url
        for part in item.get("parts") or []:
            if part.get("filename") == wanted or part.get("basename") == wanted:
                url = str(part.get("download_url") or "")
                if url.startswith("https://") or url.startswith("http://"):
                    return url
    raise ValueError("That GGUF file was not found in the ModelScope repository.")
