"""Fast GGUF metadata peek, Hugging Face info URL, and capability tags."""

from __future__ import annotations

import re
import struct
import urllib.parse
from pathlib import Path
from threading import Lock
from typing import Any

GGUF_MAGIC = b"GGUF"
GGUF_MIN_HEADER = 24
MAX_HEADER_BYTES = 512 * 1024
MAX_STRING = 8 * 1024
MAX_KV = 512

TYPE_UINT8, TYPE_INT8 = 0, 1
TYPE_UINT16, TYPE_INT16 = 2, 3
TYPE_UINT32, TYPE_INT32 = 4, 5
TYPE_FLOAT32, TYPE_BOOL = 6, 7
TYPE_STRING, TYPE_ARRAY = 8, 9
TYPE_UINT64, TYPE_INT64 = 10, 11
TYPE_FLOAT64 = 12

_TYPE_SIZE = {
    TYPE_UINT8: 1,
    TYPE_INT8: 1,
    TYPE_UINT16: 2,
    TYPE_INT16: 2,
    TYPE_UINT32: 4,
    TYPE_INT32: 4,
    TYPE_FLOAT32: 4,
    TYPE_BOOL: 1,
    TYPE_UINT64: 8,
    TYPE_INT64: 8,
    TYPE_FLOAT64: 8,
}

URL_KEYS = (
    "general.repo_url",
    "general.source.url",
    "general.url",
    "general.huggingface.url",
    "general.huggingface_repo",
)

# Known Hugging Face creator folders used to infer org/repo from the path.
KNOWN_HF_ORGS = {
    "bartowski",
    "lmstudio-community",
    "davidau",
    "hauhauCS",
    "hauhauCs",
    "qwen",
    "igorls",
    "ornith-ai",
    "ifm",
    "0bserverx",
    "mlabonne",
    "thebloke",
    "the-bloke",
    "huggingfaceh4",
    "unsloth",
    "cognitivecomputations",
    "nousresearch",
    "meta-llama",
    "mistralai",
    "google",
    "microsoft",
}

GENERIC_PATH_PARTS = {
    "mnt",
    "opt",
    "models",
    "llm",
    "llm-dash",
    "comfyui",
    "diffusion_models",
    "checkpoints",
    "loras",
    "vae",
    "home",
    "data",
    "usr",
    "var",
}

_CACHE: dict[tuple[str, float, int], dict[str, Any]] = {}
_CACHE_LOCK = Lock()
_CACHE_LIMIT = 4096

_CAP_ORDER = ("Chat", "Coding", "Vision", "Reasoning", "Embedding", "Tools")


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def remaining(self) -> int:
        return len(self.data) - self.offset

    def take(self, n: int) -> bytes | None:
        if n < 0 or self.offset + n > len(self.data):
            return None
        chunk = self.data[self.offset : self.offset + n]
        self.offset += n
        return chunk

    def u32(self) -> int | None:
        raw = self.take(4)
        return struct.unpack("<I", raw)[0] if raw else None

    def u64(self) -> int | None:
        raw = self.take(8)
        return struct.unpack("<Q", raw)[0] if raw else None

    def string(self) -> str | None:
        length = self.u64()
        if length is None or length > MAX_STRING:
            return None
        raw = self.take(int(length))
        if raw is None:
            return None
        return raw.decode("utf-8", errors="replace")


def _skip_value(reader: _Reader, typ: int, depth: int = 0) -> bool:
    if depth > 3:
        return False
    size = _TYPE_SIZE.get(typ)
    if size is not None:
        return reader.take(size) is not None
    if typ == TYPE_STRING:
        return reader.string() is not None
    if typ == TYPE_ARRAY:
        item_type = reader.u32()
        count = reader.u64()
        if item_type is None or count is None or count > 100_000:
            return False
        item_size = _TYPE_SIZE.get(item_type)
        if item_size is not None:
            return reader.take(int(count) * item_size) is not None
        for _ in range(int(count)):
            if not _skip_value(reader, item_type, depth + 1):
                return False
        return True
    return False


def _read_value(reader: _Reader, typ: int) -> Any:
    if typ == TYPE_STRING:
        return reader.string()
    if typ == TYPE_BOOL:
        raw = reader.take(1)
        return bool(raw[0]) if raw else None
    size = _TYPE_SIZE.get(typ)
    if size is not None:
        raw = reader.take(size)
        if raw is None:
            return None
        fmt = {1: "<B", 2: "<H", 4: "<I", 8: "<Q"}[size] if typ in (TYPE_UINT8, TYPE_UINT16, TYPE_UINT32, TYPE_UINT64) else None
        # We only need strings for URL/arch; skip unpacking numbers except to consume.
        return raw
    if typ == TYPE_ARRAY:
        _skip_value(reader, typ)
        return None
    return None


def read_gguf_metadata(path: Path, *, max_bytes: int = MAX_HEADER_BYTES) -> dict[str, str]:
    """Read string metadata keys from a GGUF header without loading the whole file."""
    meta: dict[str, str] = {}
    try:
        with open(path, "rb") as handle:
            data = handle.read(max_bytes)
    except OSError:
        return meta
    if len(data) < GGUF_MIN_HEADER or data[:4] != GGUF_MAGIC:
        return meta
    reader = _Reader(data)
    reader.take(4)
    version = reader.u32()
    if version not in (1, 2, 3):
        return meta
    if version == 1:
        # v1: tensor_count u32, then kv
        if reader.take(4) is None:
            return meta
    else:
        if reader.u64() is None:  # tensor_count
            return meta
    kv_count = reader.u32() if version == 1 else reader.u64()
    if kv_count is None or kv_count > MAX_KV:
        return meta
    for _ in range(int(kv_count)):
        key = reader.string()
        typ = reader.u32()
        if key is None or typ is None:
            break
        if typ == TYPE_STRING:
            value = reader.string()
            if value is not None:
                meta[key] = value
        else:
            if not _skip_value(reader, typ):
                break
    return meta


def _safe_http_url(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip()
    if not text or len(text) > 500:
        return None
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    if parsed.scheme == "http" and "huggingface.co" in parsed.netloc:
        text = "https://" + text[len("http://") :]
    return text


def _clean_search_name(name: str) -> str:
    text = name
    if text.lower().endswith(".gguf"):
        text = text[:-5]
    text = re.sub(r"^mmproj[-_]", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"[-_.](?:IQ|Q)\d[_A-Z0-9]*|[-_.](?:BF16|F16|F32|FP16|FP32|QAT)$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"[-_]+$", "", text)
    return text.strip() or name


def infer_hf_repo_url(path: Path, metadata: dict[str, str] | None = None) -> str:
    meta = metadata or {}
    for key in URL_KEYS:
        url = _safe_http_url(meta.get(key))
        if url:
            return url
    repo = (meta.get("general.huggingface_repo") or meta.get("general.repo") or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        return f"https://huggingface.co/{repo}"

    parts = [part for part in path.resolve().parts if part not in ("/", "")]
    lowered = [part.lower() for part in parts]
    for index, part in enumerate(lowered[:-1]):
        if part in {name.lower() for name in KNOWN_HF_ORGS} or part in KNOWN_HF_ORGS:
            org = parts[index]
            repo_name = parts[index + 1]
            if repo_name.lower() in GENERIC_PATH_PARTS:
                continue
            if repo_name.lower().endswith(".gguf"):
                continue
            return f"https://huggingface.co/{org}/{repo_name}"
        # Conservative: org-like parent of a *-GGUF folder.
        if index + 1 < len(parts) and re.search(r"-GGUF$", parts[index + 1], re.IGNORECASE):
            org = parts[index]
            if org.lower() in GENERIC_PATH_PARTS:
                continue
            if re.fullmatch(r"[A-Za-z0-9_.-]+", org):
                return f"https://huggingface.co/{org}/{parts[index + 1]}"

    query = _clean_search_name(path.name)
    return "https://huggingface.co/models?search=" + urllib.parse.quote(query)


def detect_capabilities(
    path: Path,
    metadata: dict[str, str] | None = None,
    *,
    filename: str | None = None,
) -> list[str]:
    meta = metadata or {}
    name = (filename or path.name).lower()
    haystack = " ".join(
        [
            name,
            str(path).lower(),
            meta.get("general.architecture", "").lower(),
            meta.get("general.name", "").lower(),
            meta.get("general.basename", "").lower(),
            meta.get("general.tags", "").lower(),
        ]
    )
    tags: list[str] = []

    def has(*needles: str) -> bool:
        return any(needle in haystack for needle in needles)

    vision = has("mmproj", "llava", "vision", "clip", "-vl-", "_vl_", " vl", "gemma-3", "gemma3")
    # gemma-3 / gemma3 are multimodal; keep obvious projector names too.
    if re.search(r"gemma-?3", haystack):
        vision = True
    coding = has(
        "coder",
        "codellama",
        "starcoder",
        "deepseek-coder",
        "qwen2.5-coder",
        "qwen2-coder",
        "code-",
        "-code",
        "coding",
    )
    # Avoid tagging every "code" in "unencoded" etc. — already using coder/code- tokens.
    reasoning = bool(re.search(r"(?:^|[-_\s])(r1|qwq|thinking|reason)(?:[-_\s]|$)", haystack)) or has(
        "deepseek-r1", "openai-r1", "reasoner"
    )
    embedding = has("embed", "nomic-embed", "bge-", "-bge", " e5", "e5-", "minilm")
    tools = has("tool-use", "tooluse", "function-call", "functionary", "tools")

    is_projector = "mmproj" in name or "mm-proj" in name or "projector" in haystack
    is_diffusion = has("diffusion", "i2v", "t2v", "wan2", "stable-diffusion", "flux")
    is_instruct = has("instruct", "-it-", "_it_", "chat", "hermes", "assistant")

    if vision:
        tags.append("Vision")
    if coding:
        tags.append("Coding")
    if reasoning:
        tags.append("Reasoning")
    if embedding:
        tags.append("Embedding")
    if tools:
        tags.append("Tools")
    if not embedding and not is_projector and not is_diffusion:
        if is_instruct or not tags or coding or reasoning or tools:
            tags.append("Chat")
        elif vision and not is_projector:
            tags.append("Chat")

    ordered = [tag for tag in _CAP_ORDER if tag in tags]
    return ordered or (["Chat"] if not (is_projector or embedding or is_diffusion) else tags)


def describe_info(path: Path, *, size: int | None = None, mtime: float | None = None) -> dict[str, Any]:
    resolved = path
    try:
        resolved = path.resolve()
        stat = resolved.stat()
        size = stat.st_size if size is None else size
        mtime = stat.st_mtime if mtime is None else mtime
    except OSError:
        size = size or 0
        mtime = mtime or 0
    key = (str(resolved), float(mtime or 0), int(size or 0))
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return dict(cached)
    metadata = read_gguf_metadata(resolved)
    payload = {
        "info_url": infer_hf_repo_url(resolved, metadata),
        "capabilities": detect_capabilities(resolved, metadata),
        "architecture": metadata.get("general.architecture") or "",
    }
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        _CACHE[key] = payload
    return dict(payload)
