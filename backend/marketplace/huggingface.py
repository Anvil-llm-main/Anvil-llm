"""Public Hugging Face Hub client, GGUF/safetensors file listing, and VRAM fit badges."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import quote

import httpx
import psutil

from backend import __version__
from backend.models.gguf_info import detect_capabilities
from backend.models.scanner import size_human
from backend.system import list_gpus

HF_API_DEFAULT = "https://huggingface.co/api"
HF_SITE = "https://huggingface.co"
log = logging.getLogger("anvil.marketplace")


def hf_api_base() -> str:
    import os

    return os.environ.get("LLM_DASH_HF_BASE") or HF_API_DEFAULT
CACHE_TTL = 60.0
USER_AGENT = f"llm-dash/{__version__}"
VALID_SORTS = {"downloads", "likes", "lastModified"}
IMAGE_PIPELINES = {
    "text-to-image",
    "image-to-image",
    "image-to-video",
    "text-to-video",
    "unconditional-image-generation",
    "inpainting",
}
IMAGE_LIBRARIES = {"diffusers", "diffusion-single-file", "stable-diffusion", "comfy", "comfyui"}
IMAGE_TAGS = {
    "text-to-image",
    "image-to-image",
    "image-to-video",
    "text-to-video",
    "diffusers",
    "stable-diffusion",
    "stable-diffusion-xl",
    "stable-diffusion-diffusers",
    "flux",
    "comfyui",
    "diffusion-single-file",
    "image-generation",
    "image-editing",
    "inpainting",
}
SAFETENSORS_SUFFIXES = (".safetensors", ".sft")
# Hugging Face / transformers shard names, e.g. model-00001-of-00005.safetensors
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.", re.I)
# Diffusers component folders that are not usable as a single sd.cpp / Comfy checkpoint.
_SKIP_DIRS = {
    "unet",
    "transformer",
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "tokenizer",
    "tokenizer_2",
    "tokenizer_3",
    "scheduler",
    "feature_extractor",
    "safety_checker",
    "image_encoder",
}
# v1.6.1 (LDP-107): LoRA files are listed (role "lora") and go to the LoRA folder, not the models folder.
_LORA_DIRS = {"lora", "loras"}
_LORA_NAME_RE = re.compile(r"(?:^|[^a-z])lora(?:[^a-z]|$)|pytorch_lora_weights", re.I)


def is_lora_file(path: str) -> bool:
    text = str(path or "").replace("\\", "/")
    parts = [part.lower() for part in Path(text).parts[:-1]]
    return any(part in _LORA_DIRS for part in parts) or bool(_LORA_NAME_RE.search(Path(text).name))
_COMPANION_DIRS = {"vae", "vaes", "text_encoders", "clip"}
_DIFFUSERS_WEIGHT_NAMES = {
    "model.safetensors",
    "model.fp16.safetensors",
    "model.bf16.safetensors",
    "model.sft",
    "diffusion_pytorch_model.safetensors",
    "diffusion_pytorch_model.fp16.safetensors",
    "diffusion_pytorch_model.bf16.safetensors",
    "diffusion_pytorch_model.sft",
}
REPO_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?/[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$"
)
QUANT_RE = re.compile(
    r"(?i)(?<![\w])("
    r"IQ[1-8](?:_[A-Z]{1,3})?"
    r"|Q[2-8](?:_[KSM](?:_[KSMXL]+)?)?"
    r"|[QF][248](?:_0)?"
    r"|F16|F32|BF16|FP16|FP32"
    r")(?![\w])"
)
SMALL_RE = re.compile(
    r"(?i)(?:^|[-_\s.])(?:0\.5|0\.6|1(?:\.5)?|2|3|4|7|8)[bB](?:$|[-_\s.])|tiny|mini|small|phi-?3|gemma-?2-?2b"
)
LARGE_RE = re.compile(r"(?i)(?:^|[-_\s.])(?:13|14|22|27|32|34|70|72|405)[bB](?:$|[-_\s.])")
MOE_PARAM_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*[bB](?:$|[^A-Za-z0-9])"
)
PARAM_BILLION_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])(\d+(?:\.\d+)?)\s*[bB](?:$|[^A-Za-z0-9])"
)
VRAM_GB_PER_BILLION = 0.65

_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_CACHE_LOCK = Lock()

# Tests may replace this.
hf_get = None


def validate_repo_id(raw: str) -> str:
    repo_id = str(raw or "").strip().strip("/")
    if not repo_id or not REPO_RE.fullmatch(repo_id):
        raise ValueError("repo_id must look like 'author/model'.")
    return repo_id


def normalize_format(raw: str) -> str:
    """'gguf' (default) or 'safetensors' (image-model marketplace mode)."""
    text = str(raw or "gguf").strip().lower().replace("_", "-")
    if text in {"safetensors", "sft", "image", "image-models", "image-model", "diffusion"}:
        return "safetensors"
    return "gguf"


def infer_quant(filename: str) -> str:
    name = Path(filename).name
    match = QUANT_RE.search(name.replace("-", "_"))
    if not match:
        match = QUANT_RE.search(name)
    if not match:
        return ""
    token = match.group(1).upper().replace("FP16", "F16").replace("FP32", "F32")
    return token


def parse_param_billions(*parts: str) -> float | None:
    hay = " ".join(str(part) for part in parts if part)
    if not hay:
        return None
    best: float | None = None
    for match in MOE_PARAM_RE.finditer(hay):
        value = float(match.group(1)) * float(match.group(2))
        if value > 0:
            best = value if best is None else max(best, value)
    for match in PARAM_BILLION_RE.finditer(hay):
        value = float(match.group(1))
        if 0 < value <= 10000:
            best = value if best is None else max(best, value)
    return best


def estimated_min_vram_gb(params: float | None) -> float | None:
    if params is None or params <= 0:
        return None
    return round(params * VRAM_GB_PER_BILLION, 1)


def enrich_size_fields(card: dict[str, Any]) -> dict[str, Any]:
    tags = card.get("tags") or []
    tag_text = " ".join(str(item) for item in tags) if isinstance(tags, list) else str(tags)
    params = parse_param_billions(
        card.get("repo_id") or "",
        card.get("name") or "",
        card.get("description") or "",
        tag_text,
    )
    estimate = estimated_min_vram_gb(params)
    card["param_billions"] = params
    card["estimated_min_vram_gb"] = estimate
    card["size_unknown"] = estimate is None
    return card


def apply_vram_filter(models: list[dict[str, Any]], max_vram_gb: float | None, limit: int) -> list[dict[str, Any]]:
    if max_vram_gb is None or max_vram_gb <= 0:
        return models[:limit]
    cap = float(max_vram_gb)
    fitting: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    for item in models:
        estimate = item.get("estimated_min_vram_gb")
        if estimate is None:
            unknown.append(item)
        elif float(estimate) <= cap + 1e-9:
            fitting.append(item)
    selected = fitting[:limit]
    remain = limit - len(selected)
    if remain > 0:
        selected.extend(unknown[:remain])
    return selected


def marketplace_capabilities(repo_id: str, tags: list[str] | None = None, pipeline_tag: str = "") -> list[str]:
    hay = " ".join([repo_id, pipeline_tag or "", *(tags or [])])
    return detect_capabilities(
        Path(repo_id),
        {
            "general.name": repo_id,
            "general.tags": hay,
            "general.architecture": pipeline_tag or "",
        },
        filename=repo_id,
    )


def host_memory_budget() -> dict[str, Any]:
    import os

    if os.environ.get("LLM_DASH_TEST_VRAM_BYTES") is not None or os.environ.get("LLM_DASH_TEST_RAM_BYTES") is not None:
        vram = int(os.environ.get("LLM_DASH_TEST_VRAM_BYTES") or 0)
        ram = int(os.environ.get("LLM_DASH_TEST_RAM_BYTES") or psutil.virtual_memory().total)
        return {
            "has_gpu": vram > 0,
            "vram_bytes": vram,
            "ram_bytes": ram,
            "source": "test",
        }
    info = list_gpus()
    vram_bytes = 0
    source = info.get("source") or ""
    backend = str(info.get("detected_backend") or "")
    for gpu in info.get("gpus") or []:
        mb = int(gpu.get("memory_mb") or 0)
        if mb > 0:
            vram_bytes += mb * 1024 * 1024
    # CPU-backend hosts (including a small integrated GPU) stay on the RAM budget.
    if vram_bytes <= 0 and backend != "cpu":
        try:
            from backend.telemetry.gpu import read_gpus

            fallback = read_gpus() or {}
            for gpu in fallback.get("gpus") or []:
                mb = int((gpu.get("memory") or {}).get("total_mb") or gpu.get("memory_mb") or 0)
                if mb > 0:
                    vram_bytes += mb * 1024 * 1024
            if vram_bytes > 0:
                source = fallback.get("source") or source or "telemetry"
        except Exception as exc:  # noqa: BLE001
            log.warning("GPU memory fallback failed: %s", exc)
    ram_bytes = int(psutil.virtual_memory().total)
    has_gpu = vram_bytes > 0
    return {
        "has_gpu": has_gpu,
        "vram_bytes": vram_bytes,
        "ram_bytes": ram_bytes,
        "source": source,
    }


def vram_fit_badge(size_bytes: int, budget: dict[str, Any] | None = None) -> dict[str, Any]:
    info = budget or host_memory_budget()
    size = max(0, int(size_bytes or 0))
    if not info.get("has_gpu") or int(info.get("vram_bytes") or 0) <= 0:
        ram = int(info.get("ram_bytes") or 0)
        fits = bool(ram and size * 1.15 <= ram)
        label = "CPU/RAM fit" if fits else "Too Large for RAM"
        kind = "ram" if fits else "large"
        return {"label": label, "kind": kind, "budget": "ram"}
    vram = int(info["vram_bytes"])
    if size * 1.15 <= vram:
        return {"label": "Fits in VRAM", "kind": "fit", "budget": "vram"}
    if size <= vram * 1.85:
        return {"label": "Partial Offload", "kind": "offload", "budget": "vram"}
    return {"label": "Too Large for VRAM", "kind": "large", "budget": "vram"}


def hf_resolve_url(repo_id: str, filename: str, revision: str = "main") -> str:
    parts = "/".join(quote(part, safe="") for part in filename.split("/"))
    return f"{HF_SITE}/{repo_id}/resolve/{revision}/{parts}"


async def request_hf(url: str, *, params: dict | None = None, timeout: float = 20.0) -> Any:
    if hf_get is not None:
        return await hf_get(url, params=params)
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers) as client:
        response = await client.get(url, params=params)
        response.raise_for_status()
        return response.json()


def _cache_get(key: tuple[Any, ...]):
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if not hit:
            return None
        expires, value = hit
        if expires < time.time():
            _CACHE.pop(key, None)
            return None
        return value


def _cache_set(key: tuple[Any, ...], value: Any, ttl: float = CACHE_TTL) -> Any:
    with _CACHE_LOCK:
        _CACHE[key] = (time.time() + ttl, value)
    return value


def clear_hf_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def _model_card(raw: dict[str, Any]) -> dict[str, Any]:
    repo_id = raw.get("id") or raw.get("modelId") or ""
    author, _, name = repo_id.partition("/")
    tags = list(raw.get("tags") or [])
    pipeline = raw.get("pipeline_tag") or ""
    card = {
        "repo_id": repo_id,
        "author": author or (raw.get("author") or ""),
        "name": name or repo_id,
        "downloads": int(raw.get("downloads") or 0),
        "likes": int(raw.get("likes") or 0),
        "last_modified": raw.get("lastModified") or raw.get("last_modified") or "",
        "tags": tags,
        "pipeline_tag": pipeline,
        "capabilities": marketplace_capabilities(repo_id, tags, pipeline),
        "hf_url": f"{HF_SITE}/{repo_id}",
        "source_id": "huggingface",
        "source_name": "Hugging Face",
    }
    return enrich_size_fields(card)


def _matches_category(card: dict[str, Any], category: str) -> bool:
    if not category or category in {"all", ""}:
        return True
    caps = {item.lower() for item in card.get("capabilities") or []}
    hay = f"{card.get('repo_id') or ''} {' '.join(card.get('tags') or [])}".lower()
    if category in {"coding", "code"}:
        return bool(caps & {"code", "coding"})
    if category == "vision":
        return "vision" in caps
    if category in {"reasoning", "thinking"}:
        return bool(caps & {"thinking", "reasoning"})
    if category in {"small", "small / fast", "small-fast"}:
        return bool(SMALL_RE.search(hay)) and not LARGE_RE.search(hay)
    return True


def _looks_like_image_repo(raw: dict[str, Any]) -> bool:
    """Whether a Hub model card is an image-generation repo, including untagged Comfy checkpoints."""
    pipeline = str(raw.get("pipeline_tag") or "").strip().lower()
    if pipeline in IMAGE_PIPELINES:
        return True
    library = str(raw.get("library_name") or "").strip().lower()
    if library in IMAGE_LIBRARIES:
        return True
    tags = [str(tag).strip().lower() for tag in (raw.get("tags") or [])]
    if any(tag in IMAGE_TAGS or tag.startswith("diffusers:") for tag in tags):
        return True
    from backend.models.diffusion import _MODEL_NAME_RE

    hay = " ".join(str(raw.get(key) or "") for key in ("id", "modelId", "name"))
    return bool(_MODEL_NAME_RE.search(hay))


def _is_gguf_only_repo(raw: dict[str, Any]) -> bool:
    tags = {str(tag).strip().lower() for tag in (raw.get("tags") or [])}
    library = str(raw.get("library_name") or "").strip().lower()
    if "safetensors" in tags:
        return False
    # Keep Comfy single-file packs that are not tagged safetensors (e.g. Comfy-Org/Z-Image-Turbo).
    if library == "diffusion-single-file" or "diffusion-single-file" in tags:
        return False
    return "gguf" in tags or library in {"ggml", "gguf"}


def is_listable_safetensors(path: str) -> bool:
    """Single-file image weights or known companions; not sharded LLM / diffusers parts."""
    text = str(path or "").replace("\\", "/").strip().lstrip("/")
    lower = text.lower()
    if not lower.endswith(SAFETENSORS_SUFFIXES):
        return False
    name = Path(text).name
    if not name or name.startswith("."):
        return False
    if _SHARD_RE.search(name) or name.lower().startswith(("adapter_model", "consolidated")):
        return False
    parts = [part.lower() for part in Path(text).parts[:-1]]
    if any(part in _SKIP_DIRS for part in parts):
        return False
    basename = name.lower()
    if basename in _DIFFUSERS_WEIGHT_NAMES or basename.startswith("diffusion_pytorch_model"):
        # A root-level model.safetensors can still be a single checkpoint; skip only in
        # component folders (vae/, text_encoders/, …).
        if parts:
            return False
    if any(part in _COMPANION_DIRS for part in parts):
        from backend.models.diffusion import component_for_file

        return bool(component_for_file(name))
    return True


async def search_models(
    q: str = "",
    sort: str = "downloads",
    limit: int = 12,
    category: str = "",
    file_format: str = "gguf",
) -> dict[str, Any]:
    query = str(q or "").strip()
    sort_key = sort if sort in VALID_SORTS else "downloads"
    fmt = normalize_format(file_format)
    try:
        cap = max(1, min(int(limit or 12), 100))
    except (TypeError, ValueError):
        cap = 12
    category_key = str(category or "all").strip().lower()
    cache_key = ("search", query, sort_key, cap, category_key, fmt)
    cached = _cache_get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    fetch_limit = cap
    if category_key not in {"", "all"} or fmt == "safetensors":
        fetch_limit = min(48, max(cap * 3, 24))
    params = {
        "sort": sort_key,
        "direction": "-1",
        "limit": str(fetch_limit),
    }
    if query:
        params["search"] = query
    if fmt == "gguf":
        params["filter"] = "gguf"
    elif not query:
        # Browse: text-to-image only, so a blank search does not list LLM weights.
        params["pipeline_tag"] = "text-to-image"
    raw = await request_hf(f"{hf_api_base()}/models", params=params)
    rows = raw if isinstance(raw, list) else []
    models: list[dict[str, Any]] = []
    for item in rows:
        if not (item.get("id") or item.get("modelId")):
            continue
        if fmt == "safetensors":
            if _is_gguf_only_repo(item) or not _looks_like_image_repo(item):
                continue
        models.append(_model_card(item))
    models = [item for item in models if _matches_category(item, category_key)][:cap]
    payload = {
        "models": models,
        "count": len(models),
        "q": query,
        "sort": sort_key,
        "limit": cap,
        "category": category_key or "all",
        "format": fmt,
        "cached": False,
    }
    return _cache_set(cache_key, payload)


def _file_size(entry: dict[str, Any]) -> int:
    lfs = entry.get("lfs") or {}
    for key in ("size", "size_bytes"):
        if entry.get(key):
            try:
                return int(entry[key])
            except (TypeError, ValueError):
                pass
        if lfs.get(key):
            try:
                return int(lfs[key])
            except (TypeError, ValueError):
                pass
    return 0


def _collect_gguf(entries: list[dict[str, Any]], repo_id: str, budget: dict[str, Any]) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for entry in entries:
        path = entry.get("path") or entry.get("rfilename") or entry.get("filename") or ""
        kind = entry.get("type") or "file"
        if kind not in {"file", "blob", ""} or not path or not str(path).lower().endswith(".gguf"):
            continue
        if Path(str(path)).name.startswith("."):
            continue
        size = _file_size(entry)
        fit = vram_fit_badge(size, budget)
        files.append(
            {
                "filename": path,
                "basename": Path(path).name,
                "size_bytes": size,
                "size_human": size_human(size),
                "quant": infer_quant(path),
                "download_url": hf_resolve_url(repo_id, path),
                "fit": fit["label"],
                "fit_kind": fit["kind"],
            }
        )
    from backend.models.shards import group_marketplace_files

    return group_marketplace_files(files, budget=budget, fit_fn=vram_fit_badge)


def _collect_safetensors(entries: list[dict[str, Any]], repo_id: str, budget: dict[str, Any]) -> list[dict[str, Any]]:
    from backend.models.diffusion import classify

    files: list[dict[str, Any]] = []
    for entry in entries:
        path = entry.get("path") or entry.get("rfilename") or entry.get("filename") or ""
        kind = entry.get("type") or "file"
        if kind not in {"file", "blob", ""} or not path or not is_listable_safetensors(str(path)):
            continue
        size = _file_size(entry)
        fit = vram_fit_badge(size, budget)
        role = "lora" if is_lora_file(str(path)) else classify(Path(str(path)))
        files.append(
            {
                "filename": path,
                "basename": Path(path).name,
                "size_bytes": size,
                "size_human": size_human(size),
                "quant": infer_quant(path),
                "download_url": hf_resolve_url(repo_id, path),
                "fit": fit["label"],
                "fit_kind": fit["kind"],
                "format": "safetensors",
                "diffusion_role": role,
            }
        )
    files.sort(key=lambda item: (item["size_bytes"] or 10**18, item["filename"]))
    return files


async def list_repo_files(repo_id: str, file_format: str = "gguf") -> dict[str, Any]:
    repo = validate_repo_id(repo_id)
    fmt = normalize_format(file_format)
    cache_key = ("files", repo, fmt, "split")
    cached = _cache_get(cache_key)
    if cached is not None:
        # Recompute fit against current budget, but reuse file list.
        budget = host_memory_budget()
        files = []
        for item in cached["files"]:
            fit = vram_fit_badge(item["size_bytes"], budget)
            files.append({**item, "fit": fit["label"], "fit_kind": fit["kind"]})
        return {**cached, "files": files, "cached": True, "budget": _public_budget(budget)}

    budget = host_memory_budget()
    entries: list[dict[str, Any]] = []
    try:
        raw = await request_hf(f"{hf_api_base()}/models/{repo}/tree/main", params={"recursive": "1"})
        if isinstance(raw, list):
            entries = raw
    except Exception:
        entries = []
    if not entries:
        try:
            info = await request_hf(f"{hf_api_base()}/models/{repo}")
            if isinstance(info, dict) and info.get("siblings"):
                entries = list(info["siblings"])
        except Exception:
            entries = []
    files = _collect_safetensors(entries, repo, budget) if fmt == "safetensors" else _collect_gguf(entries, repo, budget)
    payload = {
        "repo_id": repo,
        "hf_url": f"{HF_SITE}/{repo}",
        "files": files,
        "count": len(files),
        "format": fmt,
        "budget": _public_budget(budget),
        "cached": False,
    }
    return _cache_set(cache_key, payload)


def _public_budget(budget: dict[str, Any]) -> dict[str, Any]:
    return {
        "has_gpu": bool(budget.get("has_gpu")),
        "vram_bytes": int(budget.get("vram_bytes") or 0),
        "ram_bytes": int(budget.get("ram_bytes") or 0),
        "vram_human": size_human(int(budget.get("vram_bytes") or 0)),
        "ram_human": size_human(int(budget.get("ram_bytes") or 0)),
    }
