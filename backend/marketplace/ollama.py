"""Ollama Library marketplace provider (search HTML + OCI registry manifests)."""

from __future__ import annotations

import asyncio
import os
import re
from html import unescape
from pathlib import Path
from typing import Any

import httpx

from backend.marketplace.huggingface import (
    CACHE_TTL,
    USER_AGENT,
    enrich_size_fields,
    estimated_min_vram_gb,
    host_memory_budget,
    infer_quant,
    marketplace_capabilities,
    parse_param_billions,
    vram_fit_badge,
    _cache_get,
    _cache_set,
    _matches_category,
    _public_budget,
)
from backend.models.scanner import size_human

OLLAMA_WEB_DEFAULT = "https://ollama.com"
OLLAMA_REGISTRY_DEFAULT = "https://registry.ollama.ai"
MODEL_LAYER = "application/vnd.ollama.image.model"
MANIFEST_ACCEPT = "application/vnd.docker.distribution.manifest.v2+json"
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CARD_RE = re.compile(
    r'<a\s+href="/library/([^"#?\s]+)"[^>]*class="group grid[\s\S]*?</a>',
    re.I,
)
_DOWNLOADS_RE = re.compile(r'title="([\d,]+)\s+downloads"', re.I)
_UPDATED_RE = re.compile(r'title="Updated\s+([^"]+)"', re.I)
_P_RE = re.compile(r"<p\b[^>]*>([\s\S]*?)</p>", re.I)
_SIZE_PILL_RE = re.compile(
    r'<span[^>]*bg-\[#ddf4ff\][^>]*>\s*([^<]+?)\s*</span>',
    re.I,
)
_CAP_PILL_RE = re.compile(
    r'<span[^>]*text-indigo-600[^>]*>\s*([^<]+?)\s*</span>',
    re.I,
)
_TAG_COUNT_RE = re.compile(r">\s*([\d.,]+)\s+tags?\s*<", re.I)
_TAG_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def ollama_web_base() -> str:
    return (os.environ.get("LLM_DASH_OLLAMA_WEB") or OLLAMA_WEB_DEFAULT).rstrip("/")


def ollama_registry_base() -> str:
    return (os.environ.get("LLM_DASH_OLLAMA_REGISTRY") or OLLAMA_REGISTRY_DEFAULT).rstrip("/")


def validate_ollama_model(raw: str) -> str:
    name = str(raw or "").strip().strip("/")
    if not name or ".." in name or "/" in name or "\x00" in name or not MODEL_RE.fullmatch(name):
        raise ValueError("repo_id is not a valid Ollama library model.")
    return name


def ollama_blob_url(model: str, digest: str) -> str:
    digest = str(digest or "").strip()
    if not digest.startswith("sha256:") or len(digest) < 15:
        raise ValueError("Ollama blob digest is not valid.")
    return f"{ollama_registry_base()}/v2/library/{model}/blobs/{digest}"


def ollama_filename(model: str, tag: str) -> str:
    stem = _TAG_NAME_RE.sub("-", f"{model}-{tag}")
    stem = re.sub(r"-{2,}", "-", stem).strip("-._")
    if not stem:
        stem = "model"
    return f"{stem}.gguf"


def model_layer(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(manifest, dict):
        return None
    for layer in manifest.get("layers") or []:
        if not isinstance(layer, dict):
            continue
        if layer.get("mediaType") == MODEL_LAYER and str(layer.get("digest") or "").startswith("sha256:"):
            try:
                size = int(layer.get("size") or 0)
            except (TypeError, ValueError):
                size = 0
            return {"digest": str(layer["digest"]), "size": max(0, size)}
    return None


def _strip_tags(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", unescape(cleaned)).strip()


def _as_int(value: Any) -> int:
    try:
        return int(str(value).replace(",", "").strip() or 0)
    except (TypeError, ValueError):
        return 0


def parse_search_html(html: str) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    seen: set[str] = set()
    for match in _CARD_RE.finditer(html or ""):
        name = unescape(match.group(1) or "").strip().strip("/")
        if not name or name in seen or "/" in name or not MODEL_RE.fullmatch(name):
            continue
        seen.add(name)
        block = match.group(0)
        desc_match = _P_RE.search(block)
        description = _strip_tags(desc_match.group(1)) if desc_match else ""
        downloads_match = _DOWNLOADS_RE.search(block)
        updated_match = _UPDATED_RE.search(block)
        sizes = [item.strip() for item in _SIZE_PILL_RE.findall(block) if item.strip()]
        caps = [item.strip() for item in _CAP_PILL_RE.findall(block) if item.strip()]
        tag_count_match = _TAG_COUNT_RE.search(block)
        cards.append(
            {
                "repo_id": name,
                "name": name,
                "author": "library",
                "description": description,
                "downloads": _as_int(downloads_match.group(1) if downloads_match else 0),
                "likes": 0,
                "last_modified": unescape(updated_match.group(1)).strip() if updated_match else "",
                "tags": [*caps, *sizes],
                "size_tags": sizes,
                "capabilities_raw": caps,
                "tag_count": _as_int(tag_count_match.group(1) if tag_count_match else 0),
            }
        )
    return cards


def _ollama_card(raw: dict[str, Any]) -> dict[str, Any]:
    name = raw["repo_id"]
    tags = list(raw.get("tags") or [])
    page = f"{OLLAMA_WEB_DEFAULT}/library/{name}"
    if ollama_web_base() != OLLAMA_WEB_DEFAULT:
        page = f"{ollama_web_base()}/library/{name}"
    card = {
        "repo_id": name,
        "author": raw.get("author") or "library",
        "name": raw.get("name") or name,
        "downloads": int(raw.get("downloads") or 0),
        "likes": int(raw.get("likes") or 0),
        "last_modified": raw.get("last_modified") or "",
        "tags": tags,
        "pipeline_tag": "",
        "capabilities": marketplace_capabilities(name, tags, " ".join(raw.get("capabilities_raw") or [])),
        "hf_url": page,
        "page_url": page,
        "source_id": "ollama",
        "source_name": "Ollama Library",
        "description": raw.get("description") or "",
    }
    card = enrich_size_fields(card)
    params: list[float] = []
    for size_tag in raw.get("size_tags") or []:
        value = parse_param_billions(size_tag)
        if value:
            params.append(value)
    if params:
        smallest = min(params)
        card["param_billions"] = smallest
        card["estimated_min_vram_gb"] = estimated_min_vram_gb(smallest)
        card["size_unknown"] = False
    return card


async def _get_text(url: str, *, headers: dict[str, str] | None = None, timeout: float = 10.0) -> tuple[int, str]:
    merged = {"User-Agent": USER_AGENT, **(headers or {})}
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=merged) as client:
        response = await client.get(url)
        return response.status_code, response.text


async def _get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = 10.0) -> Any:
    merged = {"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})}
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=merged) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.json()


async def search_ollama(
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
    cache_key = ("ollama-search", query.lower(), cap, category_key)
    cached = _cache_get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    url = f"{ollama_web_base()}/search"
    if query:
        url = f"{url}?q={httpx.QueryParams({'q': query})['q']}"
    status, html = await _get_text(url)
    if status >= 400 or not html:
        raise RuntimeError(f"Ollama Library search returned HTTP {status}.")
    cards = [_ollama_card(raw) for raw in parse_search_html(html)]
    if category_key not in {"", "all"}:
        cards = [card for card in cards if _matches_category(card, category_key)]
    sort_key = sort if sort in {"downloads", "likes", "lastModified"} else "downloads"
    if sort_key == "likes":
        cards.sort(key=lambda item: (-int(item.get("likes") or 0), -int(item.get("downloads") or 0)))
    elif sort_key == "lastModified":
        cards.sort(key=lambda item: str(item.get("last_modified") or ""), reverse=True)
    else:
        cards.sort(key=lambda item: -int(item.get("downloads") or 0))
    payload = {
        "models": cards[:cap],
        "count": len(cards[:cap]),
        "q": query,
        "sort": sort_key,
        "limit": cap,
        "category": category_key or "all",
        "source": "ollama",
        "cached": False,
    }
    return _cache_set(cache_key, payload)


async def list_ollama_tags(model: str) -> list[str]:
    name = validate_ollama_model(model)
    cache_key = ("ollama-tags", name)
    cached = _cache_get(cache_key)
    if cached is not None:
        return list(cached)
    url = f"{ollama_web_base()}/library/{name}/tags"
    raw = await _get_json(url, headers={"Accept": "application/json"})
    tags: list[str] = []
    seen: set[str] = set()
    items = raw.get("tags") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        items = []
    for item in items:
        tag = str(item or "").strip()
        if not tag or tag in seen or not TAG_RE.fullmatch(tag):
            continue
        seen.add(tag)
        tags.append(tag)
    if not tags:
        tags = ["latest"]
    return _cache_set(cache_key, tags)


async def fetch_manifest(model: str, tag: str) -> dict[str, Any]:
    name = validate_ollama_model(model)
    label = str(tag or "").strip()
    if not TAG_RE.fullmatch(label):
        raise ValueError("Ollama tag is not valid.")
    cache_key = ("ollama-manifest", name, label)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    url = f"{ollama_registry_base()}/v2/library/{name}/manifests/{label}"
    raw = await _get_json(url, headers={"Accept": MANIFEST_ACCEPT})
    if not isinstance(raw, dict):
        raise RuntimeError("Ollama registry returned an invalid manifest.")
    return _cache_set(cache_key, raw, ttl=CACHE_TTL)


async def list_ollama_files(repo_id: str) -> dict[str, Any]:
    name = validate_ollama_model(repo_id)
    cache_key = ("ollama-files", name)
    cached = _cache_get(cache_key)
    budget = host_memory_budget()
    if cached is not None:
        files = []
        for item in cached["files"]:
            fit = vram_fit_badge(item["size_bytes"], budget)
            files.append({**item, "fit": fit["label"], "fit_kind": fit["kind"]})
        return {**cached, "files": files, "cached": True, "budget": _public_budget(budget)}

    tags = await list_ollama_tags(name)
    semaphore = asyncio.Semaphore(8)

    async def _one(tag: str) -> dict[str, Any] | None:
        async with semaphore:
            try:
                manifest = await fetch_manifest(name, tag)
            except Exception:  # noqa: BLE001
                return None
            layer = model_layer(manifest)
            if not layer:
                return None
            filename = ollama_filename(name, tag)
            size = int(layer["size"] or 0)
            fit = vram_fit_badge(size, budget)
            return {
                "filename": filename,
                "basename": filename,
                "tag": tag,
                "digest": layer["digest"],
                "size_bytes": size,
                "size_human": size_human(size),
                "quant": infer_quant(f"{tag}.gguf") or infer_quant(filename),
                "download_url": ollama_blob_url(name, layer["digest"]),
                "fit": fit["label"],
                "fit_kind": fit["kind"],
            }

    results = await asyncio.gather(*[_one(tag) for tag in tags])
    files = [item for item in results if item]
    files.sort(key=lambda item: (item["size_bytes"] or 10**18, item["filename"]))
    page = f"{ollama_web_base()}/library/{name}"
    payload = {
        "repo_id": name,
        "hf_url": page,
        "page_url": page,
        "source_id": "ollama",
        "files": files,
        "count": len(files),
        "budget": _public_budget(budget),
        "cached": False,
    }
    return _cache_set(cache_key, payload)


async def resolve_ollama_download_url(repo_id: str, filename: str) -> str:
    wanted = Path(str(filename or "")).name
    payload = await list_ollama_files(repo_id)
    for item in payload.get("files") or []:
        if item.get("filename") == wanted or item.get("basename") == wanted:
            url = str(item.get("download_url") or "")
            if url.startswith("https://") or url.startswith("http://"):
                return url
    raise ValueError("That Ollama tag was not found in the library.")
