"""LoRA support for Image Generation (v1.6.1, LDP-107).

* Each diffusion server can have a LoRA folder (``sd_lora_dir``); stable-diffusion.cpp gets
  ``--lora-model-dir`` and applies ``<lora:name:weight>`` tags in the prompt. Without a folder
  setting, ``<models folder>/loras`` is used.
* Upload: chunked (32 MB pieces, so the usual nginx body limit is fine), streamed to a hidden
  part file, the safetensors header is checked, names are sanitised (no paths) and de-duplicated.
* Info card per LoRA: base model, trigger words, recommended strength, from the safetensors
  metadata (``ss_base_model_version``, ``modelspec.architecture``, top ``ss_tag_frequency`` tags)
  or the Civitai model card; editable, stored next to the file as ``<name>.anvil.json``.
* Download by link: Hugging Face file links and Civitai model / version links. Civitai uses the
  user's own API key, stored server-side and never returned to the browser. Both use the optional
  download proxy (backend.net_proxy).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/loras", tags=["loras"])

SUFFIX = ".safetensors"
MAX_ACTIVE = 6
STRENGTH_HINT = 2.0
CHUNK_SIZE = 32 * 1024 * 1024
MAX_LORA_BYTES = 8 * 1024 ** 3
PART_DIR = ".anvil-lora-uploads"
SIDE_SUFFIX = ".anvil.json"
CIVITAI_SETTING = "civitai_api_key"
SAFE_RE = re.compile(r"[^A-Za-z0-9._+-]+")
USER_AGENT = "Anvil-LLM LoRA downloader"

FAMILIES = {
    "sd15": "SD 1.5", "sd2": "SD 2.x", "sdxl": "SDXL", "pony": "Pony (SDXL)", "illustrious": "Illustrious (SDXL)",
    "flux": "FLUX", "sd3": "SD3", "qwen": "Qwen-Image", "zimage": "Z-Image", "unknown": "Unknown",
}
# Families whose LoRAs share weights layout (Pony / Illustrious are SDXL fine-tunes).
COMPATIBLE = {"sdxl": "sdxl", "pony": "sdxl", "illustrious": "sdxl", "sd15": "sd15", "sd2": "sd2", "flux": "flux",
              "sd3": "sd3", "qwen": "qwen", "zimage": "zimage"}


# ------------------------------------------------------------------ folders
def default_lora_dir() -> Path:
    from backend.config import default_models_dir

    return Path(default_models_dir()) / "loras"


def _server(server_id: str | None):
    from backend.runner.manager import diffusion_servers

    servers = diffusion_servers(running_only=False)
    if server_id:
        for item in servers:
            if item.id == server_id:
                return item
        raise HTTPException(status_code=404, detail="Image server not found.")
    running = [s for s in servers if s.status == "running"]
    return (running or servers or [None])[0]


def lora_dir_for(server: Any = None) -> Path:
    cfg = getattr(server, "config", None) or {}
    raw = str(cfg.get("sd_lora_dir") or "").strip()
    if not raw:
        try:
            from backend.engines import registry

            raw = str(registry.get_config("image").get("lora_dir") or "").strip()
        except Exception:  # noqa: BLE001
            raw = ""
    path = Path(raw).expanduser() if raw else default_lora_dir()
    return path if path.is_absolute() else default_lora_dir()


def lora_args(server: Any = None, prompt: str = "") -> list[str]:
    """``--lora-model-dir`` for sd.cpp when the folder exists (always safe to pass)."""
    folder = lora_dir_for(server)
    if folder.is_dir() or "<lora:" in str(prompt or ""):
        return ["--lora-model-dir", str(folder)]
    return []


def model_family(name: str, architecture: str = "") -> str:
    lower = Path(str(name or "")).name.lower()
    if "pony" in lower:
        return "pony"
    if "illustrious" in lower or re.search(r"(?:^|[^a-z])noob", lower):
        return "illustrious"
    try:
        from backend.models.diffusion import architecture_for

        arch = architecture_for(name, architecture)
    except Exception:  # noqa: BLE001
        arch = "Unknown"
    return {"SDXL": "sdxl", "SD1.5": "sd15", "SD2": "sd2", "Flux": "flux", "SD3": "sd3", "Qwen-Image": "qwen",
            "Z-Image": "zimage", "Chroma": "flux"}.get(arch, "unknown")


# ------------------------------------------------------------------ safetensors metadata
def read_header(path: Path) -> dict:
    with open(path, "rb") as fh:
        head = fh.read(8)
        if len(head) < 8:
            raise ValueError("file too short")
        length = int.from_bytes(head, "little")
        if not (2 <= length <= 100 * 1024 * 1024):
            raise ValueError("bad header length")
        raw = fh.read(length)
    if not raw.startswith(b"{"):
        raise ValueError("header is not JSON")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("header is not a JSON object")
    return data


def _family_from_text(text: str) -> str:
    t = str(text or "").lower()
    if not t:
        return "unknown"
    if "pony" in t:
        return "pony"
    if "illustrious" in t or "noob" in t:
        return "illustrious"
    if "flux" in t:
        return "flux"
    if "xl" in t:
        return "sdxl"
    if re.search(r"sd[-_ ]?3|stable-diffusion-3", t):
        return "sd3"
    if re.search(r"sd[-_ ]?v?2|stable-diffusion-v2|2\.[01]", t):
        return "sd2"
    if re.search(r"sd[-_ ]?v?1|1\.5|stable-diffusion-v1", t):
        return "sd15"
    if "qwen" in t:
        return "qwen"
    return "unknown"


def metadata_info(path: Path) -> dict:
    """Base model / trigger words guessed from the file's own metadata (kohya / modelspec)."""
    try:
        header = read_header(path)
    except (OSError, ValueError):
        return {}
    meta = header.get("__metadata__") or {}
    meta = meta if isinstance(meta, dict) else {}
    base_text = " ".join(str(meta.get(k) or "") for k in ("modelspec.architecture", "ss_base_model_version", "ss_sd_model_name"))
    family = _family_from_text(base_text)
    if family == "unknown":
        keys = [k for k in header if k != "__metadata__"][:4000]
        joined = " ".join(keys)
        if "double_blocks" in joined or "single_transformer_blocks" in joined or "transformer_blocks" in joined and "lora_unet" not in joined:
            family = "flux"
        elif "lora_te2_" in joined or "te2." in joined:
            family = "sdxl"
        elif "lora_te_" in joined or "lora_unet_" in joined:
            family = "sd15"
    triggers: list[str] = []
    freq_raw = meta.get("ss_tag_frequency")
    if freq_raw:
        try:
            freq = json.loads(freq_raw) if isinstance(freq_raw, str) else freq_raw
            counts: Counter = Counter()
            for tags in (freq or {}).values():
                if isinstance(tags, dict):
                    for tag, n in tags.items():
                        with contextlib.suppress(TypeError, ValueError):
                            counts[str(tag).strip()] += int(n)
            triggers = [t for t, _ in counts.most_common(8) if t][:8]
        except (ValueError, TypeError):
            triggers = []
    if meta.get("modelspec.trigger_phrase"):
        triggers = [str(meta["modelspec.trigger_phrase"])[:200]] + triggers
    if "score_9" in triggers and family in {"sdxl", "unknown"}:
        family = "pony"
    out: dict[str, Any] = {"base_model": family, "trigger_words": triggers[:8], "from": "metadata"}
    if meta.get("ss_output_name"):
        out["title"] = str(meta["ss_output_name"])[:120]
    return out


# ------------------------------------------------------------------ files and info cards
def _side(folder: Path, name: str) -> Path:
    return folder / f"{name}{SIDE_SUFFIX}"


def _safe_name(raw: str) -> str:
    name = Path(str(raw or "").replace("\\", "/")).name.strip()
    if not name.lower().endswith(SUFFIX):
        raise HTTPException(status_code=400, detail="Only .safetensors LoRA files are accepted.")
    stem = SAFE_RE.sub("_", name[: -len(SUFFIX)]).strip("._")[:160]
    if not stem:
        raise HTTPException(status_code=400, detail="That file name isn't allowed.")
    return stem


def _unique(folder: Path, stem: str) -> str:
    if not (folder / f"{stem}{SUFFIX}").exists():
        return stem
    for i in range(2, 1000):
        cand = f"{stem}-{i}"
        if not (folder / f"{cand}{SUFFIX}").exists():
            return cand
    return f"{stem}-{uuid.uuid4().hex[:6]}"


def _lora_path(folder: Path, name: str) -> Path:
    stem = _safe_name(f"{name}{SUFFIX}" if not str(name).endswith(SUFFIX) else name)
    path = (folder / f"{stem}{SUFFIX}").resolve()
    if path.parent != folder.resolve():
        raise HTTPException(status_code=400, detail="Bad LoRA name.")
    return path


def read_info(folder: Path, name: str) -> dict:
    path = folder / f"{name}{SUFFIX}"
    side = _side(folder, name)
    saved: dict = {}
    if side.is_file():
        with contextlib.suppress(OSError, ValueError):
            saved = json.loads(side.read_text(encoding="utf-8"))
    info = {"base_model": "unknown", "trigger_words": [], "recommended_strength": 1.0, "notes": "", "source_url": ""}
    if not saved.get("edited"):
        info.update({k: v for k, v in metadata_info(path).items() if v})
    info.update({k: v for k, v in saved.items() if v not in (None, "")})
    info.pop("edited", None)
    info["base_model_label"] = FAMILIES.get(str(info.get("base_model")), str(info.get("base_model")))
    try:
        info["recommended_strength"] = max(-2.0, min(3.0, float(info.get("recommended_strength") or 1.0)))
    except (TypeError, ValueError):
        info["recommended_strength"] = 1.0
    info["trigger_words"] = [str(t)[:120] for t in (info.get("trigger_words") or []) if str(t).strip()][:12]
    return info


def write_info(folder: Path, name: str, patch: dict) -> dict:
    side = _side(folder, name)
    current: dict = {}
    if side.is_file():
        with contextlib.suppress(OSError, ValueError):
            current = json.loads(side.read_text(encoding="utf-8"))
    current.update({k: v for k, v in patch.items() if v is not None})
    tmp = side.with_suffix(".tmp")
    tmp.write_text(json.dumps(current, indent=2), encoding="utf-8")
    os.replace(tmp, side)
    return read_info(folder, name)


def list_loras(folder: Path) -> list[dict]:
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.glob(f"*{SUFFIX}"), key=lambda p: p.name.lower()):
        if not path.is_file() or path.name.startswith("."):
            continue
        name = path.name[: -len(SUFFIX)]
        try:
            size = path.stat().st_size
        except OSError:
            continue
        out.append({"name": name, "file": path.name, "size_bytes": size, "info": read_info(folder, name)})
    return out


def mismatch(lora_family: str, model_fam: str) -> str:
    a, b = COMPATIBLE.get(lora_family), COMPATIBLE.get(model_fam)
    if not a or not b or a == b:
        return ""
    return f"This LoRA is for {FAMILIES.get(lora_family, lora_family)}, but the image model is {FAMILIES.get(model_fam, model_fam)}. It will probably do nothing or spoil the picture."


# ------------------------------------------------------------------ secrets
def civitai_key() -> str:
    from backend.config import get_setting

    return str(get_setting(CIVITAI_SETTING, "") or "").strip()


def _settings_state() -> dict:
    from backend.net_proxy import public_state

    return {"civitai_key_set": bool(civitai_key()), "proxy": public_state()}


# ------------------------------------------------------------------ API: list / info / delete
@router.get("")
def api_list(server: str | None = Query(default=None, max_length=120)) -> dict:
    srv = _server(server)
    folder = lora_dir_for(srv)
    fam = model_family(str(getattr(srv, "model", "") or ""), "") if srv is not None else "unknown"
    items = list_loras(folder)
    for item in items:
        item["mismatch"] = mismatch(str(item["info"].get("base_model")), fam)
    return {
        "dir": str(folder), "dir_exists": folder.is_dir(), "server": getattr(srv, "id", None),
        "server_name": getattr(srv, "name", None), "model_family": fam, "model_family_label": FAMILIES.get(fam, fam),
        "max_active": MAX_ACTIVE, "strength_hint": STRENGTH_HINT, "loras": items,
        "pony_hint": fam == "pony", **_settings_state(),
    }


class InfoBody(BaseModel):
    base_model: str | None = Field(default=None, max_length=40)
    trigger_words: list[str] | None = Field(default=None, max_length=24)
    recommended_strength: float | None = Field(default=None, ge=-2.0, le=3.0)
    notes: str | None = Field(default=None, max_length=1000)


@router.put("/{name}/info")
def api_write_info(name: str, body: InfoBody, server: str | None = Query(default=None, max_length=120)) -> dict:
    folder = lora_dir_for(_server(server))
    path = _lora_path(folder, name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="LoRA not found.")
    patch = body.model_dump(exclude_none=True)
    if "base_model" in patch and patch["base_model"] not in FAMILIES:
        raise HTTPException(status_code=400, detail="Unknown base model.")
    if "trigger_words" in patch:
        patch["trigger_words"] = [str(t).strip()[:120] for t in patch["trigger_words"] if str(t).strip()]
    patch["edited"] = True
    return {"name": path.stem, "info": write_info(folder, path.stem, patch)}


@router.delete("/{name}")
def api_delete(name: str, server: str | None = Query(default=None, max_length=120)) -> dict:
    folder = lora_dir_for(_server(server))
    path = _lora_path(folder, name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="LoRA not found.")
    path.unlink()
    _side(folder, path.stem).unlink(missing_ok=True)
    return {"ok": True}


# ------------------------------------------------------------------ API: settings (secrets)
class SettingsBody(BaseModel):
    civitai_api_key: str | None = Field(default=None, max_length=200)  # "" clears
    proxy_url: str | None = Field(default=None, max_length=500)  # "" clears


@router.get("/settings")
def api_settings() -> dict:
    return _settings_state()


@router.put("/settings")
def api_write_settings(body: SettingsBody) -> dict:
    from backend.config import set_setting
    from backend.net_proxy import set_proxy

    if body.civitai_api_key is not None:
        key = body.civitai_api_key.strip()
        if key and not re.fullmatch(r"[A-Za-z0-9_\-]{8,200}", key):
            raise HTTPException(status_code=400, detail="That doesn't look like a Civitai API key.")
        set_setting(CIVITAI_SETTING, key)
    if body.proxy_url is not None:
        try:
            set_proxy(body.proxy_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
    return _settings_state()


# ------------------------------------------------------------------ v1.6.2: proxy finder + LoRA search
NSFW_TAG = "not-for-all-audiences"


class ProxyFindBody(BaseModel):
    country: str = Field(default="US", max_length=2)


@router.get("/proxies")
def api_proxies() -> dict:
    from backend.net_proxy import public_state

    return public_state()


@router.post("/proxies/find")
async def api_find_proxies(body: ProxyFindBody) -> dict:
    from backend.net_proxy import find_working, public_state

    try:
        result = await find_working(body.country or "US")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not fetch the free proxy list: {exc.__class__.__name__}") from None
    return {**result, "state": public_state()}


def _hf_base_model(tags: list[str]) -> str:
    for prefix in ("base_model:adapter:", "base_model:"):
        for tag in tags:
            if tag.startswith(prefix) and ":" not in tag[len(prefix):].split("/", 1)[0]:
                return tag[len(prefix):]
    return ""


def _hf_pick_file(siblings: list) -> str:
    names = [str(s.get("rfilename") or "") for s in siblings if isinstance(s, dict)]
    names = [n for n in names if n.lower().endswith(SUFFIX)]
    if not names:
        return ""
    names.sort(key=lambda n: ("/" in n, "lora" not in n.lower(), len(n)))
    return names[0]


async def _search_hf(q: str, nsfw: bool, limit: int) -> list[dict]:
    from urllib.parse import quote

    params = {"filter": "lora", "limit": str(limit * 2), "full": "true", "sort": "downloads", "direction": "-1"}
    if q:
        params["search"] = q
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        resp = await client.get("https://huggingface.co/api/models", params=params)
        resp.raise_for_status()
        data = resp.json()
        rows = data if isinstance(data, list) else []
    out = []
    for row in rows:
        tags = [str(t) for t in (row.get("tags") or [])]
        repo = str(row.get("id") or row.get("modelId") or "")
        is_nsfw = NSFW_TAG in tags
        if not repo or (is_nsfw and not nsfw):
            continue
        if "lora" not in tags and not any(t.startswith("base_model:adapter:") for t in tags):
            continue
        file = _hf_pick_file(row.get("siblings") or [])
        if not file:
            continue
        out.append({
            "id": f"hf:{repo}", "source": "huggingface", "title": repo, "nsfw": is_nsfw,
            "base_model": _hf_base_model(tags), "downloads": int(row.get("downloads") or 0),
            "likes": int(row.get("likes") or 0), "file": file, "page_url": f"https://huggingface.co/{repo}",
            "download_url": f"https://huggingface.co/{repo}/resolve/main/{quote(file)}", "preview": "",
        })
        if len(out) >= limit:
            break
    return out


async def _search_civitai(q: str, nsfw: bool, limit: int) -> list[dict]:
    from backend.net_proxy import client_kwargs, redact

    params = {"types": "LORA", "limit": str(limit), "nsfw": "true" if nsfw else "false", "sort": "Most Downloaded"}
    if q:
        params["query"] = q
    headers = {"User-Agent": USER_AGENT}
    key = civitai_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        async with httpx.AsyncClient(timeout=25.0, follow_redirects=True, headers=headers, **client_kwargs()) as client:
            resp = await client.get("https://civitai.com/api/v1/models", params=params)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=redact(
            f"Could not reach Civitai ({exc.__class__.__name__}). Civitai is blocked in the UK: pick a download proxy in "
            "Image Generation → LoRAs → Civitai key and download proxy.")) from None
    if resp.status_code == 451 or resp.status_code == 403:
        raise HTTPException(status_code=502, detail="Civitai refused the request from this network (UK block?). Pick a download proxy.")
    if resp.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Civitai search returned HTTP {resp.status_code}.")
    try:
        items = (resp.json() or {}).get("items") or []
    except ValueError:
        raise HTTPException(status_code=502, detail="Civitai returned a page that is not JSON (a proxy or block page?).") from None
    out = []
    for item in items:
        is_nsfw = bool(item.get("nsfw")) or int(item.get("nsfwLevel") or 0) > 1
        if is_nsfw and not nsfw:
            continue
        versions = item.get("modelVersions") or []
        version = versions[0] if versions else {}
        if not item.get("id") or not version.get("id"):
            continue
        preview = ""
        for image in version.get("images") or []:
            if image.get("type", "image") == "image" and (nsfw or int(image.get("nsfwLevel") or 1) <= 1):
                preview = str(image.get("url") or "")
                break
        out.append({
            "id": f"civitai:{item['id']}", "source": "civitai", "title": str(item.get("name") or "")[:160], "nsfw": is_nsfw,
            "base_model": str(version.get("baseModel") or ""), "downloads": int((item.get("stats") or {}).get("downloadCount") or 0),
            "likes": int((item.get("stats") or {}).get("thumbsUpCount") or 0), "file": str(version.get("name") or ""),
            "trained_words": [str(w) for w in (version.get("trainedWords") or [])][:8],
            "page_url": f"https://civitai.com/models/{item['id']}?modelVersionId={version['id']}",
            "download_url": f"https://civitai.com/models/{item['id']}?modelVersionId={version['id']}", "preview": preview,
        })
    return out


@router.get("/search")
async def api_search(q: str = Query(default="", max_length=200), source: str = Query(default="huggingface", max_length=20),
                     nsfw: bool = False, limit: int = Query(default=24, ge=1, le=50)) -> dict:
    """v1.6.2: LoRA search for the Marketplace. Results download with POST /api/loras/download."""
    src = source.lower().strip()
    if src in {"hf", "huggingface"}:
        try:
            results = await _search_hf(q.strip(), nsfw, limit)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach Hugging Face ({exc.__class__.__name__}).") from None
        src = "huggingface"
    elif src == "civitai":
        results = await _search_civitai(q.strip(), nsfw, limit)
    else:
        raise HTTPException(status_code=400, detail="source must be huggingface or civitai.")
    return {"source": src, "q": q, "nsfw": nsfw, "results": results, "count": len(results)}


# ------------------------------------------------------------------ API: chunked upload
_UPLOADS: dict[str, dict] = {}


class UploadInit(BaseModel):
    filename: str = Field(max_length=255)
    size_bytes: int = Field(ge=16, le=MAX_LORA_BYTES)
    server: str | None = Field(default=None, max_length=120)


@router.post("/uploads/init")
def upload_init(body: UploadInit) -> dict:
    folder = lora_dir_for(_server(body.server))
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Can't create the LoRA folder {folder}: {exc}") from None
    stem = _unique(folder, _safe_name(body.filename))
    import shutil

    if shutil.disk_usage(folder).free < body.size_bytes + 64 * 1024 * 1024:
        raise HTTPException(status_code=507, detail="Not enough free disk space in the LoRA folder.")
    part_dir = folder / PART_DIR
    part_dir.mkdir(mode=0o700, exist_ok=True)
    upload_id = uuid.uuid4().hex
    part = part_dir / f"{upload_id}.part"
    part.touch()
    _UPLOADS[upload_id] = {"folder": str(folder), "stem": stem, "size": body.size_bytes, "received": 0,
                           "part": str(part), "at": time.time()}
    return {"upload_id": upload_id, "name": stem, "chunk_size": CHUNK_SIZE}


def _upload(upload_id: str) -> dict:
    up = _UPLOADS.get(upload_id)
    if up is None:
        raise HTTPException(status_code=404, detail="Upload not found (it may have expired).")
    return up


@router.put("/uploads/{upload_id}")
async def upload_chunk(upload_id: str, request: Request, offset: int = Query(..., ge=0)) -> dict:
    up = _upload(upload_id)
    if offset != up["received"]:
        raise HTTPException(status_code=409, detail={"message": "Chunk out of order.", "expected": up["received"]})
    written = 0
    with open(up["part"], "r+b") as fh:
        fh.seek(offset)
        async for chunk in request.stream():
            written += len(chunk)
            if written > CHUNK_SIZE + 1024 or offset + written > up["size"]:
                raise HTTPException(status_code=413, detail="Chunk too large.")
            if offset == 0 and fh.tell() == 0 and len(chunk) >= 9:
                length = int.from_bytes(chunk[:8], "little")
                if not (2 <= length <= 100 * 1024 * 1024) or chunk[8:9] != b"{":
                    _abort(upload_id)
                    raise HTTPException(status_code=400, detail="That isn't a valid .safetensors file.")
            fh.write(chunk)
    up["received"] += written
    up["at"] = time.time()
    return {"received": up["received"], "size": up["size"]}


def _abort(upload_id: str) -> None:
    up = _UPLOADS.pop(upload_id, None)
    if up:
        Path(up["part"]).unlink(missing_ok=True)


@router.post("/uploads/{upload_id}/complete")
def upload_complete(upload_id: str) -> dict:
    up = _upload(upload_id)
    if up["received"] != up["size"]:
        raise HTTPException(status_code=400, detail=f"Upload incomplete: {up['received']} of {up['size']} bytes.")
    part = Path(up["part"])
    try:
        read_header(part)
    except (OSError, ValueError):
        _abort(upload_id)
        raise HTTPException(status_code=400, detail="That isn't a valid .safetensors file (the header could not be read).") from None
    folder = Path(up["folder"])
    stem = _unique(folder, up["stem"])
    final = folder / f"{stem}{SUFFIX}"
    os.replace(part, final)
    _UPLOADS.pop(upload_id, None)
    with contextlib.suppress(OSError):
        part.parent.rmdir()
    return {"ok": True, "name": stem, "info": read_info(folder, stem)}


@router.delete("/uploads/{upload_id}")
def upload_cancel(upload_id: str) -> dict:
    _abort(upload_id)
    return {"ok": True}


# ------------------------------------------------------------------ API: download by link
_JOBS: dict[str, dict] = {}
_CIVITAI_RE = re.compile(r"^(?:www\.)?civitai\.(?:com|green)$", re.I)
_HF_HOSTS = {"huggingface.co", "hf.co"}


def _public_job(job: dict) -> dict:
    return {k: v for k, v in job.items() if not k.startswith("_")}


async def _civitai_resolve(client: httpx.AsyncClient, url: str) -> dict:
    """Civitai model/version link -> download URL + info card from the model card API."""
    parts = urlsplit(url)
    qs = parse_qs(parts.query)
    version = None
    m = re.search(r"/api/download/models/(\d+)", parts.path)
    if m:
        version = m.group(1)
    elif qs.get("modelVersionId"):
        version = qs["modelVersionId"][0]
    headers = {"User-Agent": USER_AGENT}
    key = civitai_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if version is None:
        m = re.search(r"/models/(\d+)", parts.path)
        if not m:
            raise ValueError("That Civitai link doesn't name a model. Paste the model page link.")
        resp = await client.get(f"https://civitai.com/api/v1/models/{m.group(1)}", headers=headers)
        if resp.status_code >= 400:
            raise ValueError(f"Civitai returned {resp.status_code} for that model.")
        versions = resp.json().get("modelVersions") or []
        if not versions:
            raise ValueError("That Civitai model has no versions.")
        card = versions[0]
        card.setdefault("model", resp.json())
    else:
        resp = await client.get(f"https://civitai.com/api/v1/model-versions/{version}", headers=headers)
        if resp.status_code >= 400:
            raise ValueError(f"Civitai returned {resp.status_code} for that version.")
        card = resp.json()
    files = [f for f in card.get("files") or [] if str(f.get("name") or "").lower().endswith(SUFFIX)]
    if not files:
        raise ValueError("That Civitai version has no .safetensors file.")
    file = next((f for f in files if f.get("primary")), files[0])
    model = card.get("model") or {}
    if str(model.get("type") or "").lower() not in {"", "lora", "locon", "dora", "lycoris"}:
        raise ValueError(f"That Civitai model is a {model.get('type')}, not a LoRA.")
    dl = str(file.get("downloadUrl") or f"https://civitai.com/api/download/models/{card.get('id')}")
    info = {
        "base_model": _family_from_text(str(card.get("baseModel") or "")),
        "trigger_words": [str(t)[:120] for t in card.get("trainedWords") or []][:12],
        "source_url": url, "title": str(model.get("name") or card.get("name") or "")[:120], "from": "civitai",
    }
    return {"url": dl, "filename": str(file.get("name")), "size": int(float(file.get("sizeKB") or 0) * 1024),
            "headers": headers, "info": info}


def _hf_resolve(url: str) -> dict:
    parts = urlsplit(url)
    path = parts.path.replace("/blob/", "/resolve/", 1)
    if "/resolve/" not in path or not path.lower().endswith(SUFFIX):
        raise ValueError("Paste a Hugging Face link to a .safetensors file (…/resolve/main/name.safetensors or …/blob/main/…).")
    headers = {"User-Agent": USER_AGENT}
    repo = "/".join(path.strip("/").split("/")[:2])
    return {"url": f"https://huggingface.co{path}", "filename": unquote(path.rsplit("/", 1)[-1]), "size": 0, "headers": headers,
            "info": {"source_url": url, "from": "huggingface", "title": repo}}


async def _run_download(job: dict, folder: Path) -> None:
    from backend.net_proxy import client_kwargs, redact

    part = None
    try:
        timeout = httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=None)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, **client_kwargs()) as client:
            host = (urlsplit(job["url"]).hostname or "").lower()
            if _CIVITAI_RE.match(host):
                plan = await _civitai_resolve(client, job["url"])
            elif host in _HF_HOSTS:
                plan = _hf_resolve(job["url"])
            else:
                raise ValueError("Only Hugging Face and Civitai links are supported.")
            stem = _unique(folder, _safe_name(plan["filename"]))
            job.update(name=stem, total=plan["size"] or 0, status="downloading")
            folder.mkdir(parents=True, exist_ok=True)
            (folder / PART_DIR).mkdir(mode=0o700, exist_ok=True)
            part = folder / PART_DIR / f"{job['id']}.part"
            async with client.stream("GET", plan["url"], headers=plan["headers"]) as resp:
                if resp.status_code in (401, 403) and _CIVITAI_RE.match(host):
                    raise ValueError("Civitai refused the download. Add your Civitai API key (it may need a login for this model).")
                if resp.status_code >= 400:
                    raise ValueError(f"The download returned HTTP {resp.status_code}.")
                total = int(resp.headers.get("content-length") or 0) or job["total"]
                if total > MAX_LORA_BYTES:
                    raise ValueError("That file is too large for a LoRA (over 8 GB).")
                job["total"] = total
                first = True
                with open(part, "wb") as out:
                    async for chunk in resp.aiter_bytes(1024 * 1024):
                        if job["_cancel"].is_set():
                            raise asyncio.CancelledError
                        if first and len(chunk) >= 9:
                            length = int.from_bytes(chunk[:8], "little")
                            if not (2 <= length <= 100 * 1024 * 1024) or chunk[8:9] != b"{":
                                raise ValueError("The download is not a .safetensors file (maybe a login page).")
                            first = False
                        out.write(chunk)
                        job["received"] += len(chunk)
                        if job["received"] > MAX_LORA_BYTES:
                            raise ValueError("That file is too large for a LoRA (over 8 GB).")
            read_header(part)
            final = folder / f"{_unique(folder, stem)}{SUFFIX}"
            os.replace(part, final)
            part = None
            info = {k: v for k, v in plan["info"].items() if v}
            if info.get("base_model") in (None, "unknown"):
                info.pop("base_model", None)
            write_info(folder, final.stem, info)
            job.update(status="done", name=final.stem)
            from backend.net_proxy import clear_failed

            clear_failed()
    except asyncio.CancelledError:
        job.update(status="cancelled")
    except Exception as exc:  # noqa: BLE001
        from backend.net_proxy import looks_like_proxy_failure, mark_failed

        message = redact(str(exc) or exc.__class__.__name__)[:300]
        if looks_like_proxy_failure(exc):
            mark_failed(f"{exc.__class__.__name__}: {exc}")
            message = f"The download proxy failed ({message}). Pick another proxy or turn it off."[:300]
            job["proxy_failed"] = True
        job.update(status="error", error=message)
    finally:
        if part is not None:
            with contextlib.suppress(OSError):
                Path(part).unlink()
        job["finished_at"] = time.time()


class DownloadBody(BaseModel):
    url: str = Field(max_length=2000)
    server: str | None = Field(default=None, max_length=120)


@router.post("/download")
async def api_download(body: DownloadBody) -> dict:
    url = body.url.strip()
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise HTTPException(status_code=400, detail="Paste an https:// link from Hugging Face or Civitai.")
    host = parts.hostname.lower()
    if not (_CIVITAI_RE.match(host) or host in _HF_HOSTS):
        raise HTTPException(status_code=400, detail="Only Hugging Face and Civitai links are supported.")
    folder = lora_dir_for(_server(body.server))
    job = {"id": uuid.uuid4().hex[:12], "url": url, "status": "starting", "received": 0, "total": 0, "name": "",
           "error": "", "started_at": time.time(), "_cancel": asyncio.Event()}
    _JOBS[job["id"]] = job
    for old in [k for k, v in _JOBS.items() if v.get("finished_at") and time.time() - v["finished_at"] > 3600]:
        _JOBS.pop(old, None)
    job["_task"] = asyncio.get_running_loop().create_task(_run_download(job, folder))
    return _public_job(job)


@router.get("/downloads")
def api_downloads() -> dict:
    return {"jobs": [_public_job(j) for j in _JOBS.values()]}


@router.delete("/downloads/{job_id}")
def api_cancel_download(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Download not found.")
    job["_cancel"].set()
    return _public_job(job)
