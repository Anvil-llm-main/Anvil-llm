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

# v1.5.1: canonical capability badges (order = display order).
_CAP_ORDER = ("Chat", "Vision", "Tools", "Thinking", "Code", "Embedding", "MoE", "Uncensored", "Projector")
# Older builds used these names; accept them anywhere a capability name is read.
LEGACY_CAPABILITY_ALIASES = {"Coding": "Code", "Reasoning": "Thinking"}

CAPS_MAX_HEADER = int(__import__("os").environ.get("LLM_DASH_CAPS_MAX_HEADER", str(48 * 1024 * 1024)))
CAPS_MAX_STRING = 512 * 1024
CACHE_FILE_NAME = "gguf_info_cache.json"
CACHE_FORMAT = 2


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



def canonical_capability(name: str) -> str:
    text = str(name or "").strip()
    return LEGACY_CAPABILITY_ALIASES.get(text, text)


# --- v1.5.1: capability-aware metadata reader --------------------------------------------------
_SCALAR_FMT = {
    TYPE_UINT8: "<B", TYPE_INT8: "<b", TYPE_UINT16: "<H", TYPE_INT16: "<h",
    TYPE_UINT32: "<I", TYPE_INT32: "<i", TYPE_FLOAT32: "<f", TYPE_BOOL: "<?",
    TYPE_UINT64: "<Q", TYPE_INT64: "<q", TYPE_FLOAT64: "<d",
}


class _StreamReader:
    """Sequential reader over a file handle with a hard byte budget."""

    def __init__(self, handle, budget: int):
        self.handle = handle
        self.budget = budget

    def take(self, n: int) -> bytes:
        if n < 0 or self.handle.tell() + n > self.budget:
            raise EOFError
        raw = self.handle.read(n)
        if len(raw) != n:
            raise EOFError
        return raw

    def skip(self, n: int) -> None:
        if n < 0 or self.handle.tell() + n > self.budget:
            raise EOFError
        self.handle.seek(n, 1)

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]


def read_gguf_kv(path: Path, *, budget: int | None = None) -> dict[str, Any]:
    """Read GGUF metadata keys (strings, numbers, bools) without loading tensors.

    Arrays are skipped (tokenizer vocab etc.), which keeps the cost to the header bytes.
    Long strings such as ``tokenizer.chat_template`` are kept up to 512 KB.
    """
    meta: dict[str, Any] = {}
    limit = int(budget or CAPS_MAX_HEADER)
    try:
        handle = open(path, "rb", buffering=1024 * 1024)  # noqa: SIM115
    except OSError:
        return meta
    with handle:
        reader = _StreamReader(handle, limit)
        try:
            if reader.take(4) != GGUF_MAGIC:
                return meta
            version = reader.u32()
            if version not in (1, 2, 3):
                return meta
            str_len = reader.u32 if version == 1 else reader.u64
            if version == 1:
                reader.u32()
                kv_count = reader.u32()
            else:
                reader.u64()
                kv_count = reader.u64()
            if kv_count > 100_000:
                return meta

            def read_str(keep: bool) -> str | None:
                length = str_len()
                if length > limit:
                    raise EOFError
                if keep and length <= CAPS_MAX_STRING:
                    return reader.take(int(length)).decode("utf-8", errors="replace")
                reader.skip(int(length))
                return None

            def skip_value(typ: int, depth: int = 0) -> None:
                if typ in _SCALAR_FMT:
                    reader.skip(struct.calcsize(_SCALAR_FMT[typ]))
                elif typ == TYPE_STRING:
                    read_str(False)
                elif typ == TYPE_ARRAY:
                    if depth > 2:
                        raise EOFError
                    item_type = reader.u32()
                    count = str_len()
                    if item_type in _SCALAR_FMT:
                        reader.skip(int(count) * struct.calcsize(_SCALAR_FMT[item_type]))
                    else:
                        for _ in range(int(count)):
                            skip_value(item_type, depth + 1)
                else:
                    raise EOFError

            for _ in range(int(kv_count)):
                key = read_str(True)
                typ = reader.u32()
                if key is None:
                    break
                if typ == TYPE_STRING:
                    value = read_str(True)
                    if value is not None:
                        meta[key] = value
                elif typ in _SCALAR_FMT:
                    raw = reader.take(struct.calcsize(_SCALAR_FMT[typ]))
                    meta[key] = struct.unpack(_SCALAR_FMT[typ], raw)[0]
                else:
                    skip_value(typ)
        except (EOFError, OSError, struct.error):
            return meta
    return meta


def _int_value(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return 0


def _arch_value(meta: dict[str, Any], suffix: str) -> Any:
    arch = str(meta.get("general.architecture") or "")
    if arch and f"{arch}.{suffix}" in meta:
        return meta[f"{arch}.{suffix}"]
    for key, value in meta.items():
        if key.endswith("." + suffix) and not key.startswith(("clip.", "general.", "tokenizer.")):
            return value
    return None


_TOOL_TEMPLATE_RE = re.compile(r"<tools>|tool_call|tool_calls|\[TOOL_CALLS\]|\[AVAILABLE_TOOLS\]|<\|python_tag\|>|<function_calls>|<start_function_call>")
_THINK_TEMPLATE_RE = re.compile(r"<think>|</think>|enable_thinking|reasoning_content|<\|think\|>|<\|channel\|>|thinking_budget|<seed:think>|<\|start_thinking\|>")
_UNCENSORED_RE = re.compile(r"abliterat|uncensor|unfiltered|heretic|(?:^|[^a-z])uncen(?:[^a-z]|$)|(?:^|[^a-z])ablit(?:[^a-z]|$)|refusal-?free|derestricted|josiefied|dolphin")
_MOE_NAME_RE = re.compile(r"(?:^|[^a-z0-9])(?:moe|\d+x\d+(?:\.\d+)?b|a\d+(?:\.\d+)?b)(?:[^a-z0-9]|$)")
_CODE_RE = re.compile(r"coder|codestral|codellama|starcoder|devstral|codegemma|codeqwen|deepseek-coder|(?:^|[-_\s/.])code(?:[-_\s.]|$)|coding")
_EMBED_RE = re.compile(r"embed|nomic-embed|(?:^|[-_\s/])bge(?:[-_\s.]|$)|mxbai|(?:^|[-_\s/])e5(?:[-_\s.]|$)|minilm|(?:^|[-_\s/])gte(?:[-_\s.]|$)|sentence-transformers|feature-extraction")
_EMBED_ARCHES = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "t5encoder", "modern-bert", "neo-bert", "eurobert"}


def is_projector_file(path: Path | str, metadata: dict[str, Any] | None = None) -> bool:
    name = Path(str(path)).name.lower()
    meta = metadata or {}
    if str(meta.get("general.type") or "").lower() == "mmproj":
        return True
    if str(meta.get("general.architecture") or "").lower() == "clip":
        return True
    return "mmproj" in name or "mm-proj" in name or bool(re.search(r"(?:^|[-_.])projector(?:[-_.]|$)", name))


def detect_capabilities(
    path: Path,
    metadata: dict[str, Any] | None = None,
    *,
    filename: str | None = None,
    has_projector: bool = False,
) -> list[str]:
    """Capability badges from GGUF metadata, the chat template and the filename.

    Badges: Chat, Vision, Tools, Thinking, Code, Embedding, MoE, Uncensored (+ Projector
    for mmproj files). ``has_projector`` marks a model with a paired mmproj as Vision.
    """
    meta = metadata or {}
    name = (filename or path.name).lower()
    template = str(meta.get("tokenizer.chat_template") or "")
    arch = str(meta.get("general.architecture") or "").lower()
    haystack = " ".join(
        [
            name,
            str(path).lower(),
            arch,
            str(meta.get("general.name") or "").lower(),
            str(meta.get("general.basename") or "").lower(),
            str(meta.get("general.finetune") or "").lower(),
            str(meta.get("general.tags") or "").lower(),
        ]
    )
    # Filename + model name only (no folder path) for the stricter checks.
    own = " ".join([name, str(meta.get("general.name") or "").lower(), str(meta.get("general.basename") or "").lower(),
                    str(meta.get("general.finetune") or "").lower(), str(meta.get("general.tags") or "").lower()])

    def has(*needles: str) -> bool:
        return any(needle in haystack for needle in needles)

    tags: set[str] = set()
    projector = is_projector_file(Path(name), meta) or "projector" in own
    if projector:
        return ["Projector", "Vision"]
    if has("diffusion", "i2v", "t2v", "wan2", "stable-diffusion", "flux"):
        # Image/video diffusion weights are not chat models; no LLM badges.
        return []

    if not has_projector and not projector:
        try:
            if path.is_file() and find_mmproj(path, check_dims=False) is not None:
                has_projector = True
        except Exception:  # noqa: BLE001
            pass
    vision = has_projector or has("llava", "vision", "-vl-", "_vl_", " vl", "-vl.", "image-text-to-text", "pixtral", "minicpm-v", "moondream")
    if re.search(r"gemma-?3", haystack) or "vl" in arch or bool(meta.get("clip.has_vision_encoder")):
        vision = True
    if vision:
        tags.add("Vision")

    thinking = bool(_THINK_TEMPLATE_RE.search(template))
    if not thinking:
        thinking = bool(re.search(r"(?:^|[-_\s/])(r1|qwq|thinking|reason|reasoning|reasoner)(?:[-_\s.]|$)", own)) or has(
            "deepseek-r1", "openai-r1", "reasoner", "magistral", "gpt-oss"
        )
    if thinking:
        tags.add("Thinking")

    embedding = bool(_EMBED_RE.search(own)) or arch in _EMBED_ARCHES or _arch_value(meta, "pooling_type") is not None
    if embedding:
        tags.add("Embedding")
    reranker = bool(re.search(r"rerank", own))
    speech = bool(re.search(r"(?:^|[-_\s/.])(?:tts|text-to-speech|speech)(?:[-_\s.]|$)", own))
    # A chat LLM can write code. Embedding, reranker, speech, image and diffusion models cannot.
    if not embedding and not reranker and not speech:
        tags.add("Code")

    tools = False
    if template:
        tools = bool(re.search(r"\btools\b", template)) and bool(_TOOL_TEMPLATE_RE.search(template))
    if not tools:
        tools = has("tool-use", "tooluse", "function-call", "function_call", "functionary", "tool-calling", "hermes-2-pro", "hermes-3")
    if tools and not embedding:
        tags.add("Tools")

    if _int_value(_arch_value(meta, "expert_count")) > 1 or _MOE_NAME_RE.search(own):
        tags.add("MoE")

    if _UNCENSORED_RE.search(haystack):
        tags.add("Uncensored")

    if not embedding:
        tags.add("Chat")

    ordered = [tag for tag in _CAP_ORDER if tag in tags]
    if ordered:
        return ordered
    return [] if embedding else ["Chat"]


# --- v1.5.1: mmproj (vision projector) pairing -------------------------------------------------
_PRECISION_RANK = (("f16", 0), ("bf16", 1), ("f32", 2), ("q8", 3))


def _model_base(name: str) -> str:
    text = name.lower()
    if text.endswith(".gguf"):
        text = text[:-5]
    text = re.sub(r"[-_.]?mmproj[-_.]?", "-", text)
    text = re.sub(r"[-_.](?:iq|q)\d[_a-z0-9]*.*$|[-_.](?:bf16|f16|f32|fp16|fp32)$", "", text)
    text = re.sub(r"[-_.](?:ud|qat)$", "", text)
    return text.strip("-_.")


def _precision_rank(name: str) -> int:
    lower = name.lower()
    for token, rank in _PRECISION_RANK:
        if re.search(rf"(?:^|[-_.]){token}(?:[-_.]|$)", lower):
            return rank
    return 9


def _projector_meta(path: Path) -> dict[str, Any]:
    try:
        return describe_info(path)
    except Exception:  # noqa: BLE001
        return {}


def projector_candidates(model_path: Path | str) -> list[Path]:
    """All projector GGUFs that sit in the same folder as ``model_path``."""
    model = Path(str(model_path))
    folder = model.parent
    try:
        from backend.models.scanner import listed_dir

        entries = sorted(listed_dir(folder))
    except OSError:
        return []
    out: list[Path] = []
    for entry in entries:
        name = entry.name
        if name.startswith(".") or not name.lower().endswith(".gguf") or entry == model:
            continue
        if is_projector_file(entry) and entry.is_file():
            out.append(entry)
    return out


def find_mmproj(model_path: Path | str, *, check_dims: bool = True) -> Path | None:
    """Pick the projector that belongs to ``model_path`` (same folder), or None.

    Matching name wins; otherwise a folder with a single main model pairs with its projector.
    When both headers expose sizes, the projector's projection_dim must equal the model's
    embedding_length so a wrong projector is never passed to llama-server.
    """
    model = Path(str(model_path))
    if is_projector_file(model):
        return None
    candidates = projector_candidates(model)
    if not candidates:
        return None
    base = _model_base(model.name)
    model_dim = 0
    if check_dims:
        model_dim = int(_projector_meta(model).get("embedding_length") or 0)

    def dims_ok(candidate: Path) -> bool:
        if not check_dims or not model_dim:
            return True
        proj_dim = int(_projector_meta(candidate).get("projection_dim") or 0)
        return not proj_dim or proj_dim == model_dim

    named = [c for c in candidates if base and (_model_base(c.name) == base or (len(_model_base(c.name)) >= 4 and base.startswith(_model_base(c.name))))]
    named = [c for c in named if dims_ok(c)]
    if named:
        return sorted(named, key=lambda c: (_precision_rank(c.name), len(c.name)))[0]
    try:
        mains = [
            entry for entry in model.parent.iterdir()
            if entry.name.lower().endswith(".gguf") and not entry.name.startswith(".") and not is_projector_file(entry)
            and not entry.name.lower().endswith(".part")
        ]
    except OSError:
        mains = []
    # Split GGUFs (-00001-of-00003) count as one model.
    roots = {re.sub(r"-\d{5}-of-\d{5}", "", entry.name.lower()) for entry in mains}
    if len(roots) <= 1:
        usable = [c for c in candidates if dims_ok(c)]
        if usable:
            return sorted(usable, key=lambda c: (_precision_rank(c.name), len(c.name)))[0]
    return None


def is_draft_file(path: Path | str) -> bool:
    """Sidecar speculative-decoding drafts (``mtp-*.gguf``) are not chat models."""
    name = Path(str(path)).name.lower()
    return name.startswith("mtp-") or name.startswith("mtp_") or name.startswith("draft-")


def find_draft(model_path: Path | str) -> Path | None:
    """Pair ``mtp-<model>*.gguf`` the same way mmproj is paired, including split GGUFs."""
    model = Path(str(model_path))
    if is_draft_file(model) or is_projector_file(model):
        return None
    folder = model.parent
    try:
        entries = [entry for entry in folder.iterdir() if entry.is_file() and is_draft_file(entry)]
    except OSError:
        return None
    if not entries:
        return None
    base = _model_base(model.name)
    # Drop the split suffix so mtp-Model-Q4.gguf matches Model-Q4-00001-of-00003.gguf.
    base = re.sub(r"-\d{5}-of-\d{5}$", "", base)
    named = [entry for entry in entries if base and base in _model_base(entry.name)]
    if named:
        return sorted(named, key=lambda entry: len(entry.name))[0]
    try:
        mains = [
            entry for entry in folder.iterdir()
            if entry.name.lower().endswith(".gguf") and not is_draft_file(entry) and not is_projector_file(entry)
        ]
    except OSError:
        mains = []
    roots = {re.sub(r"-\d{5}-of-\d{5}", "", entry.name.lower()) for entry in mains}
    if len(roots) <= 1 and len(entries) == 1:
        return entries[0]
    return None


# --- describe_info with an on-disk cache (NAS headers are only read once) ----------------------
_DISK_CACHE: dict[str, dict[str, Any]] | None = None
_DISK_DIRTY = False


def _cache_file() -> Path | None:
    try:
        from backend.config import DATA_DIR

        return Path(DATA_DIR) / CACHE_FILE_NAME
    except Exception:  # noqa: BLE001
        return None


def _load_disk_cache() -> dict[str, dict[str, Any]]:
    global _DISK_CACHE
    if _DISK_CACHE is not None:
        return _DISK_CACHE
    _DISK_CACHE = {}
    target = _cache_file()
    if target and target.is_file():
        try:
            import json

            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("format") == CACHE_FORMAT and isinstance(raw.get("entries"), dict):
                _DISK_CACHE = raw["entries"]
        except (OSError, ValueError):
            _DISK_CACHE = {}
    return _DISK_CACHE


def flush_disk_cache() -> None:
    """Persist new header results (data dir, mode 0600). Never touches model folders."""
    global _DISK_DIRTY
    with _CACHE_LOCK:
        if not _DISK_DIRTY or _DISK_CACHE is None:
            return
        target = _cache_file()
        if target is None:
            return
        entries = dict(list(_DISK_CACHE.items())[-_CACHE_LIMIT:])
        _DISK_DIRTY = False
    try:
        import json
        import os

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"format": CACHE_FORMAT, "entries": entries}, handle)
        os.replace(tmp, target)
        os.chmod(target, 0o600)
    except OSError:
        pass


def _header_summary(path: Path) -> dict[str, Any]:
    metadata = read_gguf_kv(path)
    template = str(metadata.get("tokenizer.chat_template") or "")
    return {
        "metadata": {
            key: value
            for key, value in metadata.items()
            if key in URL_KEYS
            or key in {"general.architecture", "general.name", "general.basename", "general.finetune", "general.tags",
                       "general.type", "general.repo", "clip.has_vision_encoder", "general.huggingface_repo"}
            or key.endswith((".expert_count", ".expert_used_count", ".pooling_type"))
        },
        "template_flags": {
            "tools": bool(re.search(r"\btools\b", template)) and bool(_TOOL_TEMPLATE_RE.search(template)),
            "thinking": bool(_THINK_TEMPLATE_RE.search(template)),
        },
        "embedding_length": _int_value(_arch_value(metadata, "embedding_length")) if not is_projector_file(path, metadata) else 0,
        "projection_dim": _int_value(metadata.get("clip.vision.projection_dim")),
        "expert_count": _int_value(_arch_value(metadata, "expert_count")),
        "context_length": _int_value(_arch_value(metadata, "context_length")),
        "context_meta": context_meta(metadata),
    }


def _float_value(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number == number else 0.0


def context_meta(metadata: dict[str, Any]) -> dict[str, Any]:
    """v1.5.5: what the context-length cap, RoPE/YaRN auto-fill and KV-cache estimate need.

    ``context_length`` is the model's trained context (``<arch>.context_length``). Models that
    ship with YaRN already baked in also report ``rope.scaling.original_context_length``.
    """
    head_count = _int_value(_arch_value(metadata, "attention.head_count"))
    head_count_kv = _int_value(_arch_value(metadata, "attention.head_count_kv")) or head_count
    embedding = _int_value(_arch_value(metadata, "embedding_length"))
    key_length = _int_value(_arch_value(metadata, "attention.key_length"))
    value_length = _int_value(_arch_value(metadata, "attention.value_length"))
    if not key_length and head_count and embedding:
        key_length = embedding // head_count
    if not value_length:
        value_length = key_length
    return {
        "block_count": _int_value(_arch_value(metadata, "block_count")),
        "head_count": head_count,
        "head_count_kv": head_count_kv,
        "key_length": key_length,
        "value_length": value_length,
        "rope_freq_base": _float_value(_arch_value(metadata, "rope.freq_base")),
        "rope_scaling_type": str(_arch_value(metadata, "rope.scaling.type") or ""),
        "rope_scaling_factor": _float_value(_arch_value(metadata, "rope.scaling.factor")),
        "rope_original_context": _int_value(_arch_value(metadata, "rope.scaling.original_context_length")),
        "sliding_window": _int_value(_arch_value(metadata, "attention.sliding_window")),
    }


def kv_bytes_per_token(meta: dict[str, Any] | None, *, bytes_per_value: float = 2.0,
                       k_bytes: float | None = None, v_bytes: float | None = None) -> int:
    """KV cache bytes per token: layers × kv_heads × (key_len × k_bytes + value_len × v_bytes).

    f16 is 2 bytes. ``q8_0`` is 1 byte per value. Pass ``k_bytes`` / ``v_bytes`` when the
    server quantises K or V (the context slider does this for the q8_0 tick boxes).
    """
    info = meta or {}
    layers = int(info.get("block_count") or 0)
    kv_heads = int(info.get("head_count_kv") or 0)
    key_len = int(info.get("key_length") or 0)
    value_len = int(info.get("value_length") or 0)
    if not (layers and kv_heads and (key_len or value_len)):
        return 0
    kb = bytes_per_value if k_bytes is None else k_bytes
    vb = bytes_per_value if v_bytes is None else v_bytes
    return int(layers * kv_heads * (key_len * kb + value_len * vb))


def _synthetic_template(flags: dict[str, Any]) -> str:
    parts = []
    if flags.get("tools"):
        parts.append("{% if tools %}<tools></tools>{% endif %}")
    if flags.get("thinking"):
        parts.append("<think>")
    return "".join(parts)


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
    disk_key = f"{key[0]}|{key[1]}|{key[2]}"
    global _DISK_DIRTY
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return dict(cached)
        summary = _load_disk_cache().get(disk_key)
    if summary is not None and "context_meta" not in summary:
        # v1.5.5a: never re-read every GGUF on the first listing after upgrade. Doing so
        # stalled /api/models on NAS libraries, so the Library and the server model
        # picker stayed empty. Fill in context_meta from the cached keys we already have
        # (attention/RoPE fields may be 0 until the file changes or a Scan re-reads it).
        summary = dict(summary)
        summary["context_meta"] = context_meta(summary.get("metadata") or {})
        with _CACHE_LOCK:
            _load_disk_cache()[disk_key] = summary
            _DISK_DIRTY = True
    if summary is None:
        summary = _header_summary(resolved)
        with _CACHE_LOCK:
            _load_disk_cache()[disk_key] = summary
            _DISK_DIRTY = True
    metadata = dict(summary.get("metadata") or {})
    metadata["tokenizer.chat_template"] = _synthetic_template(summary.get("template_flags") or {})
    projector = is_projector_file(resolved, metadata)
    payload = {
        "info_url": infer_hf_repo_url(resolved, metadata),
        "capabilities": detect_capabilities(resolved, metadata),
        "architecture": metadata.get("general.architecture") or "",
        "is_projector": projector,
        "embedding_length": int(summary.get("embedding_length") or 0),
        "projection_dim": int(summary.get("projection_dim") or 0),
        "expert_count": int(summary.get("expert_count") or 0),
        "context_length": int(summary.get("context_length") or 0),
        "context_meta": dict(summary.get("context_meta") or {}),
    }
    payload["kv_bytes_per_token"] = kv_bytes_per_token(payload["context_meta"])
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        _CACHE[key] = payload
    return dict(payload)
