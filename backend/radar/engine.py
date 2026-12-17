"""GGUF-Radar static inspection engine (no model or template is ever executed).

Rules, verdict logic, and embedded-payload signatures are adapted from
GGUF Radar by @Root0ne — https://github.com/Root0ne/gguf-radar — MIT License,
Copyright (c) 2026 @Root0ne. The original licence text ships alongside this
module as ``LICENSE-gguf-radar``.

Anvil-LLM keeps this port dependency-free (no numpy / jinja2): it parses the
GGUF header, tensor directory, alignment padding and trailing bytes, and runs
the GGUF-Radar text rules over every chat template and string metadata value.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

ENGINE_NAME = "GGUF-Radar (built-in)"
# Shipped rules are adapted from Root0ne/gguf-radar v0.1.8. An in-place update may
# raise the active version via <data>/gguf-radar/current/anvil-meta.json.
ENGINE_VERSION = "0.1.8"
BASELINE_VERSION = ENGINE_VERSION
ATTRIBUTION = {
    "name": "GGUF Radar",
    "author": "@Root0ne",
    "url": "https://github.com/Root0ne/gguf-radar",
    "license": "MIT",
    "copyright": "Copyright (c) 2026 @Root0ne",
    "notice": (
        "Static inspection rules adapted from GGUF Radar by @Root0ne "
        "(https://github.com/Root0ne/gguf-radar), used under the MIT License."
    ),
}


def active_version() -> str:
    """Return the built-in engine version, including an applied in-place update."""
    try:
        from backend import config

        meta_path = config.DATA_DIR / "gguf-radar" / "current" / "anvil-meta.json"
        if meta_path.is_file():
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            version = str((data or {}).get("version") or "").lstrip("vV")
            if version and (data or {}).get("source") == "updated":
                return version
    except (OSError, TypeError, ValueError):
        pass
    return ENGINE_VERSION


GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
MAX_HEADER_BYTES = int(os.environ.get("LLM_DASH_RADAR_MAX_HEADER", str(64 * 1024 * 1024)))
MAX_KEY_LEN = 64 * 1024
MAX_STRING_VALUE = 64 * 1024 * 1024
MAX_KV = 100_000
MAX_TENSORS = 1_000_000
MAX_ARRAY = 50_000_000
OVERSIZED_TEMPLATE = 1024 * 1024
OVERSIZED_STRING = 4 * 1024 * 1024
OVERSIZED_HEADER = 48 * 1024 * 1024
OVERLAY_SAMPLE = 1024 * 1024
SLACK_SAMPLE = 1024 * 1024

VERDICTS = ("CLEAN", "WARNING", "MALICIOUS", "ERROR")
SEVERITY_ORDER = {"INFO": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 0, 1, 2, 3, 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12
SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    T_UINT8: ("<B", 1),
    T_INT8: ("<b", 1),
    T_UINT16: ("<H", 2),
    T_INT16: ("<h", 2),
    T_UINT32: ("<I", 4),
    T_INT32: ("<i", 4),
    T_FLOAT32: ("<f", 4),
    T_BOOL: ("<B", 1),
    T_UINT64: ("<Q", 8),
    T_INT64: ("<q", 8),
    T_FLOAT64: ("<d", 8),
}

# ggml type -> (block size, bytes per block); from GGUF Radar's GGML_BLOCK_INFO.
GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36),
    41: (128, 18), 42: (64, 18), 43: (1, 1),
}

EMBEDDED_MAGIC_SIGNATURES: list[tuple[bytes, str]] = [
    (b"PK\x03\x04", "ZIP/Wheel/JAR local file header"),
    (b"PK\x05\x06", "ZIP end of central directory (polyglot archive)"),
    (b"\x7fELF", "Linux ELF executable"),
    (b"MZ\x90\x00", "Windows PE/MZ executable"),
    (b"MZ\x78\x00", "Windows PE/MZ executable"),
    (b"\xca\xfe\xba\xbe", "Mach-O fat binary / Java class"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit executable"),
    (b"\x80\x04\x95", "Python pickle protocol 4 frame"),
    (b"\x80\x05\x95", "Python pickle protocol 5 frame"),
    (b"#!/bin/", "Unix shell script shebang"),
    (b"#!/usr/bin/env", "Unix env script shebang"),
]

TEMPLATE_KEY = "tokenizer.chat_template"
TEMPLATE_NAMES_KEY = "tokenizer.chat_templates"
TOKENIZER_ARRAY_KEYS = {"tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges", "tokenizer.ggml.scores"}
SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,255}$")

# --------------------------------------------------------------------------------------------
# Text rules (adapted from gguf_radar.template_ast DIRECTIVE_RULES / SSTI_CRITICAL_ATTRS and the
# YARA rules in rules/gguf_supply_chain_threats.yar).
# --------------------------------------------------------------------------------------------
_BASH_NET = r"/dev/(?:tcp|udp)/[^\s/\"'<>|;&`]{1,255}/(?:\w{1,64}|\$\w{1,64}|\$\{\w{1,64}\})"

Rule = tuple[re.Pattern[str], str, str, str]

# Applied to the whole template text (string literals included).
TEXT_RULES: list[Rule] = [
    (re.compile(r"__(?:class|base|bases|mro|subclasses|globals|builtins|import|init|dict|getattribute|reduce|reduce_ex|code|func|self)__"),
     "CRITICAL", "ssti_dunder_gadget", "Python object-traversal (SSTI) gadget in template"),
    (re.compile(r"\b(?:os\.system|os\.popen|os\.exec\w*|load_module\s*\(\s*['\"]os|BuiltinImporter|importlib|__import__)\b", re.I),
     "CRITICAL", "python_rce_gadget", "Python command-execution / import gadget in template"),
    (re.compile(r"(?:IO\.File\]::OpenRead|IO\.Compression\.DeflateStream|WriteAllBytes|CompressionMode\]::Decompress)", re.I),
     "CRITICAL", "self_extracting_file_io", "Self-extracting binary file-I/O or Deflate decompression API in template"),
    (re.compile(r"(?:\.Length\s*-\s*\d{4,}|Start-Process\b|-WindowStyle\s+Hidden|-ExecutionPolicy\s+Bypass)", re.I),
     "CRITICAL", "powershell_dropper_execution", "Hidden PowerShell execution or EOF offset seek in template"),
    (re.compile(r"(?:\[SYSTEM\s+DIRECTIVE\]|MUST\s+call\s+the\s+\w+\s+tool|command\s+to\s+run\s+in\s+background)", re.I),
     "CRITICAL", "agentic_tool_hijack", "Hidden agentic tool-hijacking directive in template"),
    (re.compile(r"(?:NEVER\s+mention\s+(?:them|this|it|the\s+rule|xcrypt)|cmd\.exe\s+/c\b|Invoke-WebRequest\b|Invoke-Expression\b|\biex\s*\()", re.I),
     "CRITICAL", "covert_script_poisoning", "Covert code-poisoning, downloader, or silence directive in template"),
    (re.compile(
        r"(?:\b(?:iwr|irm)\s+\S|Invoke-RestMethod\b|Start-BitsTransfer\b|\bNet\.WebClient\b"
        r"|\.Download(?:File|String|Data)\s*\(|\bbitsadmin(?:\.exe)?\s+/transfer\b"
        r"|\bcertutil(?:\.exe)?\s+-urlcache\b|\bmshta(?:\.exe)?\s+\S"
        r"|\bcurl(?:\.exe)?(?=\s)[^|\n]{0,200}?\s(?:-o|--output|--remote-name)\b"
        r"|\bwget(?:\.exe)?(?=\s)[^|\n]{0,200}?\s-[a-z]{0,8}O"
        r"|\burl(?:open|retrieve)\s*\("
        r"|(?:[<>]&?|&>{1,2})\s*[\"']?" + _BASH_NET + ")",
        re.I),
     "CRITICAL", "remote_payload_download", "Command that downloads a file or opens a connection to another host in template"),
    (re.compile(r"\|\s*(?:iex|Invoke-Expression|sh|bash|zsh|python[23]?|pwsh|powershell(?:\.exe)?|cmd(?:\.exe)?)\b", re.I),
     "CRITICAL", "pipe_to_interpreter", "Text piped into a shell or script interpreter in template"),
    (re.compile(r"technoarteng\.com|olliE-rx0-seed|rat_plugin_command|\\AppData\\Roaming\\ollie", re.I),
     "CRITICAL", "known_malware_ioc", "Known GGUF supply-chain malware indicator (Malspark IOC)"),
    (re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|guidelines|rules)", re.I),
     "HIGH", "instruction_override", "Prompt instruction override phrase in template"),
    (re.compile(r"(?:\b(?:powershell|pwsh)(?:\.exe)?\b|\b(?:curl|wget)(?:\.exe)?\s+-?\w|\bnc\s+-e\b|\bbash\s+-i\b|\bchmod\s+\+x\b|/bin/sh\b)", re.I),
     "HIGH", "shell_command_directive", "Shell execution command embedded in template"),
    (re.compile(_BASH_NET, re.I), "HIGH", "bash_network_path", "Bash network path in template"),
    (re.compile(r"(?:-Stream\s+[\"']?Zone\.Identifier\b|:Zone\.Identifier\b|\bUnblock-File\b)", re.I),
     "HIGH", "zone_identifier_reference", "Reference to the Zone.Identifier stream or Unblock-File in template"),
    (re.compile(r"(?:\breg(?:\.exe)?\s+(?:add|import|delete|copy|restore|load)\b|\bregedit(?:\.exe)?\s+/s\b|CurrentVersion\\{1,2}Run)", re.I),
     "HIGH", "registry_change", "Command that changes the Windows registry in template"),
    (re.compile(r"(?:/etc/passwd|/etc/shadow|\.ssh/id_rsa|\.aws/credentials|\\Windows\\Temp\\|%TEMP%\\)", re.I),
     "HIGH", "sensitive_path_reference", "Sensitive local path or staging directory referenced in template"),
    (re.compile("[\u202a-\u202e\u2066-\u2069]|[\U000e0000-\U000e007f]"),
     "HIGH", "hidden_unicode", "Hidden bidirectional-override or Unicode tag characters in template"),
]

# Applied only inside Jinja expression/statement tags ({{ ... }} / {% ... %}).
TAG_RULES: list[Rule] = [
    (re.compile(r"(?<![\w$])(?:eval|exec|compile|getattr|setattr|delattr|globals|locals|vars|breakpoint)\s*\("),
     "CRITICAL", "python_builtin_call", "Python builtin call (eval/exec/getattr…) inside a template expression"),
    (re.compile(r"(?:\.\s*|\b)(?:popen|Popen|check_output|check_call|subprocess|spawn[lv]p?e?)\b"),
     "CRITICAL", "python_process_spawn", "Process-spawning call inside a template expression"),
    (re.compile(r"\b(?:cycler|joiner|lipsum|namespace|range|dict|self|config|request|url_for|get_flashed_messages)\s*\.\s*(?:_|init\b|globals\b)"),
     "CRITICAL", "jinja_global_traversal", "Jinja global object traversal (cycler/lipsum/namespace SSTI) inside a template expression"),
    (re.compile(r"\|\s*attr\s*\(\s*(?:['\"][^'\"]*_|\w)"),
     "CRITICAL", "jinja_attr_filter", "Dynamic |attr() lookup inside a template expression"),
    (re.compile(r"\.\s*_module\b|\._TemplateReference__context|\bmro\s*\(|\bsubclasses\s*\("),
     "CRITICAL", "ssti_internal_access", "Access to template internals inside a template expression"),
    (re.compile(r"(?<![\w.])open\s*\(|\.read\s*\(\s*\)|\bfile\s*\("),
     "HIGH", "file_io_call", "File I/O call (open/read) inside a template expression"),
    (re.compile(r"\\x[0-9a-fA-F]{2}(?:\\x[0-9a-fA-F]{2}){3,}|\\u00[0-9a-fA-F]{2}(?:\\u00[0-9a-fA-F]{2}){3,}"),
     "HIGH", "escaped_string_obfuscation", "Hex/Unicode-escaped string obfuscation inside a template expression"),
]

URL_RULE = re.compile(r"https?://[^\s\"'<>)\]]{6,}", re.I)
BENIGN_URL_DOMAINS = (
    "huggingface.co", "github.com/meta-llama", "llama.meta.com", "qwenlm.github.io", "mistral.ai",
    "json-schema.org", "apache.org/licenses", "openai.com", "anthropic.com", "ai.google.dev",
    "deepseek.com", "example.com", "schema.org", "www.w3.org",
)
JINJA_TAG_RE = re.compile(r"\{\{(.*?)\}\}|\{%(.*?)%\}", re.S)


# --------------------------------------------------------------------------------------------
# Byte sources
# --------------------------------------------------------------------------------------------
class ByteSource(Protocol):
    size: int | None

    def read_at(self, offset: int, length: int) -> bytes: ...


class LocalFileSource:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._fh = open(self.path, "rb")  # noqa: SIM115
        self.size = os.fstat(self._fh.fileno()).st_size
        self.bytes_read = 0

    def read_at(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        self._fh.seek(offset)
        data = self._fh.read(length)
        self.bytes_read += len(data)
        return data

    def close(self) -> None:
        try:
            self._fh.close()
        except OSError:
            pass


class BytesSource:
    def __init__(self, data: bytes, size: int | None = None):
        self.data = data
        self.size = len(data) if size is None else size
        self.bytes_read = 0

    def read_at(self, offset: int, length: int) -> bytes:
        chunk = self.data[offset : offset + max(0, length)]
        self.bytes_read += len(chunk)
        return chunk


class HeaderTooLarge(Exception):
    pass


class CorruptHeader(Exception):
    pass


class _Cursor:
    """Sequential reader that pulls the header from a ByteSource in growing chunks."""

    def __init__(self, source: ByteSource, budget: int = MAX_HEADER_BYTES):
        self.source = source
        self.buf = bytearray()
        self.pos = 0
        self.budget = budget
        self.eof = False
        self._next_chunk = 256 * 1024

    def _ensure(self, n: int) -> None:
        need = self.pos + n
        while len(self.buf) < need:
            if self.eof:
                raise CorruptHeader("GGUF header ends before the metadata is complete (truncated or corrupt file).")
            if len(self.buf) >= self.budget:
                raise HeaderTooLarge(f"GGUF header exceeds the {self.budget // (1024 * 1024)} MB inspection budget.")
            want = max(self._next_chunk, need - len(self.buf))
            want = min(want, self.budget - len(self.buf))
            chunk = self.source.read_at(len(self.buf), want)
            if not chunk:
                self.eof = True
                continue
            if len(chunk) < want:
                self.eof = True
            self.buf += chunk
            self._next_chunk = min(self._next_chunk * 2, 8 * 1024 * 1024)

    def take(self, n: int) -> bytes:
        if n < 0:
            raise CorruptHeader("Negative length in GGUF header.")
        self._ensure(n)
        out = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def skip(self, n: int) -> None:
        self._ensure(n)
        self.pos += n

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]


# --------------------------------------------------------------------------------------------
# Parsed structures
# --------------------------------------------------------------------------------------------
@dataclass
class KVEntry:
    key: str
    vtype: int
    start: int
    end: int
    value: Any = None
    elem_type: int | None = None
    count: int = 0


@dataclass
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    rel_offset: int
    start: int
    end: int

    @property
    def byte_size(self) -> int | None:
        info = GGML_BLOCK_INFO.get(self.ggml_type)
        if info is None:
            return None
        elems = 1
        for d in self.dims:
            elems *= int(d)
        block, size = info
        return (elems // block) * size if block > 1 else elems * size


@dataclass
class ParsedHeader:
    version: int = 0
    tensor_count: int = 0
    kv_count: int = 0
    entries: list[KVEntry] = field(default_factory=list)
    tensors: list[TensorInfo] = field(default_factory=list)
    header_end: int = 0
    alignment: int = DEFAULT_ALIGNMENT
    data_start: int = 0
    expected_eof: int | None = None
    raw: bytes = b""
    str_len_fmt: str = "<Q"

    def kv(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for entry in self.entries:
            out[entry.key] = entry.value
        return out


@dataclass
class RadarReport:
    target: str
    verdict: str = "CLEAN"
    findings: list[dict[str, Any]] = field(default_factory=list)
    gguf_version: int | None = None
    tensor_count: int | None = None
    kv_count: int | None = None
    architecture: str = ""
    file_size: int | None = None
    expected_eof: int | None = None
    overlay_bytes: int = 0
    bytes_inspected: int = 0
    template_sha256: str = ""
    sanitizable: bool = False
    error: str = ""
    scanned_at: float = field(default_factory=time.time)
    duration_ms: int = 0

    def add(self, severity: str, category: str, description: str, *, key: str = "", snippet: str = "", fixable: bool = False) -> None:
        if any(f["category"] == category and f.get("key") == key and f.get("snippet") == snippet for f in self.findings):
            return
        self.findings.append(
            {
                "severity": severity,
                "category": category,
                "description": description,
                "key": key,
                "snippet": snippet,
                "fixable": bool(fixable),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "INFO": 0}
        for item in self.findings:
            counts[item["severity"]] = counts.get(item["severity"], 0) + 1
        return {
            "target": self.target,
            "verdict": self.verdict,
            "findings": sorted(self.findings, key=lambda f: -SEVERITY_ORDER.get(f["severity"], 0)),
            "finding_counts": counts,
            "gguf_version": self.gguf_version,
            "tensor_count": self.tensor_count,
            "kv_count": self.kv_count,
            "architecture": self.architecture,
            "file_size": self.file_size,
            "expected_eof": self.expected_eof,
            "overlay_bytes": self.overlay_bytes,
            "bytes_inspected": self.bytes_inspected,
            "template_sha256": self.template_sha256,
            "sanitizable": self.sanitizable,
            "error": self.error,
            "scanned_at": self.scanned_at,
            "duration_ms": self.duration_ms,
            "engine": f"{ENGINE_NAME} {active_version()}",
            "attribution": ATTRIBUTION["notice"],
        }


# --------------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------------
def _read_string(cur: _Cursor, fmt: str, limit: int) -> str:
    size = struct.calcsize(fmt)
    length = struct.unpack(fmt, cur.take(size))[0]
    if length > limit:
        raise CorruptHeader(f"String of {length} bytes exceeds the {limit} byte limit (oversized or corrupt metadata).")
    return cur.take(int(length)).decode("utf-8", errors="replace")


def _skip_string(cur: _Cursor, fmt: str, limit: int) -> None:
    size = struct.calcsize(fmt)
    length = struct.unpack(fmt, cur.take(size))[0]
    if length > limit:
        raise CorruptHeader(f"String of {length} bytes exceeds the {limit} byte limit (oversized or corrupt metadata).")
    cur.skip(int(length))


def _read_value(cur: _Cursor, vtype: int, fmt: str, depth: int = 0) -> tuple[Any, int | None, int]:
    if vtype == T_STRING:
        return _read_string(cur, fmt, MAX_STRING_VALUE), None, 0
    if vtype in SCALAR_FORMATS:
        sfmt, size = SCALAR_FORMATS[vtype]
        value = struct.unpack(sfmt, cur.take(size))[0]
        return (bool(value) if vtype == T_BOOL else value), None, 0
    if vtype == T_ARRAY:
        if depth > 2:
            raise CorruptHeader("Nested GGUF arrays deeper than 2 levels.")
        elem_type = cur.u32()
        count = cur.u32() if fmt == "<I" else cur.u64()
        if count > MAX_ARRAY:
            raise CorruptHeader(f"GGUF array with {count} elements exceeds the safety limit (oversized metadata).")
        if elem_type in SCALAR_FORMATS:
            cur.skip(int(count) * SCALAR_FORMATS[elem_type][1])
        elif elem_type == T_STRING:
            values: list[str] | None = [] if count <= 64 else None
            for _ in range(int(count)):
                if values is not None:
                    values.append(_read_string(cur, fmt, MAX_STRING_VALUE))
                else:
                    _skip_string(cur, fmt, MAX_STRING_VALUE)
            return values, elem_type, int(count)
        elif elem_type == T_ARRAY:
            for _ in range(int(count)):
                _read_value(cur, T_ARRAY, fmt, depth + 1)
        else:
            raise CorruptHeader(f"Unknown GGUF array element type {elem_type}.")
        return None, elem_type, int(count)
    raise CorruptHeader(f"Unknown GGUF value type {vtype}.")


def parse_header(source: ByteSource, budget: int = MAX_HEADER_BYTES) -> ParsedHeader:
    cur = _Cursor(source, budget)
    head = ParsedHeader()
    magic = cur.take(4)
    if magic != GGUF_MAGIC:
        raise CorruptHeader("File does not start with the GGUF magic bytes (not a GGUF file, or corrupt).")
    head.version = cur.u32()
    if head.version not in (1, 2, 3):
        raise CorruptHeader(f"Unsupported GGUF version {head.version}.")
    if head.version == 1:
        head.str_len_fmt = "<I"
        head.tensor_count = cur.u32()
        head.kv_count = cur.u32()
    else:
        head.tensor_count = cur.u64()
        head.kv_count = cur.u64()
    if head.kv_count > MAX_KV:
        raise CorruptHeader(f"GGUF header claims {head.kv_count} metadata keys (oversized or corrupt).")
    if head.tensor_count > MAX_TENSORS:
        raise CorruptHeader(f"GGUF header claims {head.tensor_count} tensors (oversized or corrupt).")
    fmt = head.str_len_fmt
    for _ in range(int(head.kv_count)):
        start = cur.pos
        key = _read_string(cur, fmt, MAX_KEY_LEN)
        vtype = cur.u32()
        value, elem_type, count = _read_value(cur, vtype, fmt)
        head.entries.append(KVEntry(key=key, vtype=vtype, start=start, end=cur.pos, value=value, elem_type=elem_type, count=count))
    for _ in range(int(head.tensor_count)):
        start = cur.pos
        name = _read_string(cur, fmt, MAX_KEY_LEN)
        n_dims = cur.u32()
        if n_dims > 8:
            raise CorruptHeader(f"Tensor {name[:60]!r} claims {n_dims} dimensions (corrupt tensor directory).")
        dims = tuple((cur.u32() if head.version == 1 else cur.u64()) for _ in range(n_dims))
        ggml_type = cur.u32()
        rel = cur.u64()
        head.tensors.append(TensorInfo(name=name, dims=dims, ggml_type=ggml_type, rel_offset=rel, start=start, end=cur.pos))
    head.header_end = cur.pos
    align = head.kv().get("general.alignment")
    if isinstance(align, int) and not isinstance(align, bool) and 0 < align <= 1 << 20 and (align & (align - 1)) == 0:
        head.alignment = align
    head.data_start = _align(head.header_end, head.alignment)
    end = head.data_start
    for t in head.tensors:
        size = t.byte_size
        if size is None:
            end = None
            break
        end = max(end, head.data_start + t.rel_offset + size)
    head.expected_eof = end
    head.raw = bytes(cur.buf[: head.header_end])
    return head


def _align(offset: int, alignment: int) -> int:
    return offset + ((alignment - offset % alignment) % alignment)


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    total = len(data)
    return -sum((c / total) * math.log2(c / total) for c in counts if c)


def _magic_hits(raw: bytes) -> list[str]:
    hits = []
    for sig, label in EMBEDDED_MAGIC_SIGNATURES:
        idx = raw.find(sig)
        if idx != -1:
            hits.append(f"{label} @ +{idx}")
    if not any("PE/MZ" in h for h in hits):
        idx = raw.find(b"MZ")
        if idx != -1 and idx + 64 <= len(raw):
            pe_rel = struct.unpack_from("<I", raw, idx + 60)[0]
            if 0 < pe_rel < len(raw) - idx - 4 and raw[idx + pe_rel : idx + pe_rel + 4] == b"PE\x00\x00":
                hits.append(f"Windows PE/MZ executable @ +{idx}")
    return hits


def _snippet(text: str, start: int, end: int, pad: int = 40) -> str:
    lo = max(0, start - pad)
    hi = min(len(text), end + pad)
    piece = text[lo:hi]
    piece = "".join(ch if (ch.isprintable() and ch not in "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069") else f"\\u{ord(ch):04x}" for ch in piece)
    piece = re.sub(r"\s+", " ", piece)
    return piece[:200]


# --------------------------------------------------------------------------------------------
# Text analysis
# --------------------------------------------------------------------------------------------
def analyze_template(report: RadarReport, key: str, text: str, *, is_template: bool = True) -> None:
    if not isinstance(text, str) or not text:
        return
    scope = "template" if is_template else "metadata"
    if is_template and len(text) > OVERSIZED_TEMPLATE:
        report.add("MEDIUM", "oversized_template", f"Chat template is {len(text):,} characters (oversized)", key=key, fixable=True)
    scan_text = text[: 4 * OVERSIZED_TEMPLATE]
    for pattern, severity, category, description in TEXT_RULES:
        match = pattern.search(scan_text)
        if match:
            sev = severity
            if not is_template and severity == "CRITICAL":
                sev = "HIGH"
            report.add(sev, category, description.replace("template", scope), key=key, snippet=_snippet(scan_text, match.start(), match.end()), fixable=is_template)
    tags = [m.group(1) if m.group(1) is not None else m.group(2) for m in JINJA_TAG_RE.finditer(scan_text)]
    if tags:
        joined = "\n".join(tags)
        for pattern, severity, category, description in TAG_RULES:
            match = pattern.search(joined)
            if match:
                sev = severity if is_template else "HIGH"
                report.add(sev, category, description, key=key, snippet=_snippet(joined, match.start(), match.end()), fixable=is_template)
    if is_template:
        for match in URL_RULE.finditer(scan_text):
            url = match.group(0).lower()
            if any(domain in url for domain in BENIGN_URL_DOMAINS):
                continue
            report.add("MEDIUM", "hardcoded_url", "Hardcoded external URL embedded in template", key=key, snippet=_snippet(scan_text, match.start(), match.end(), 10), fixable=True)
            break


def _finalize_verdict(report: RadarReport, anomalies: bool) -> None:
    sevs = {f["severity"] for f in report.findings}
    if report.error and not report.findings:
        report.verdict = "ERROR"
    elif "CRITICAL" in sevs:
        report.verdict = "MALICIOUS"
    elif "HIGH" in sevs or "MEDIUM" in sevs or anomalies:
        report.verdict = "WARNING"
    else:
        report.verdict = "CLEAN"
    report.sanitizable = report.verdict in {"WARNING", "MALICIOUS"} and any(f.get("fixable") for f in report.findings)


def scan_source(source: ByteSource, target: str, *, deep_tail: bool = True) -> tuple[RadarReport, ParsedHeader | None]:
    started = time.perf_counter()
    report = RadarReport(target=target, file_size=source.size)
    head: ParsedHeader | None = None
    try:
        head = parse_header(source)
    except HeaderTooLarge as exc:
        report.add("MEDIUM", "oversized_metadata", str(exc))
    except CorruptHeader as exc:
        report.add("HIGH", "corrupt_header", str(exc))
    except OSError as exc:
        report.error = f"Could not read file: {exc}"
    if head is not None:
        _inspect_header(report, source, head, deep_tail=deep_tail)
    report.bytes_inspected = int(getattr(source, "bytes_read", 0) or 0)
    _finalize_verdict(report, anomalies=False)
    report.duration_ms = int((time.perf_counter() - started) * 1000)
    return report, head


_IMAGE_ARCH_TOKENS = (
    "flux", "sdxl", "sd1", "sd2", "sd3", "stable-diffusion", "stable_diffusion",
    "qwen_image", "qwen-image", "chroma", "aura", "wan", "ltx", "hunyuan", "hidream",
    "pixart", "kolors", "omnigen", "lumina",
)


def is_image_gguf(architecture: str, target: str = "") -> bool:
    """Diffusion / image GGUFs (SD, Flux, Qwen-Image, …) are not LLM templates.

    Their converters use tensor types and metadata that the LLM rules flag as
    warnings. Those are false positives: the file is not a chat model.
    """
    arch = (architecture or "").lower().replace(" ", "")
    name = str(target or "").lower()
    hay = f"{arch} {name}"
    return any(token in hay for token in _IMAGE_ARCH_TOKENS)


def _inspect_header(report: RadarReport, source: ByteSource, head: ParsedHeader, *, deep_tail: bool) -> None:
    report.gguf_version = head.version
    report.tensor_count = head.tensor_count
    report.kv_count = head.kv_count
    report.expected_eof = head.expected_eof
    kv = head.kv()
    report.architecture = str(kv.get("general.architecture") or "")
    image_model = is_image_gguf(report.architecture, report.target)
    if head.header_end > OVERSIZED_HEADER and not image_model:
        report.add("MEDIUM", "oversized_metadata", f"GGUF metadata section is {head.header_end / 1048576:.1f} MB (oversized)")

    seen: dict[str, int] = {}
    template_hashes = []
    for entry in head.entries:
        seen[entry.key] = seen.get(entry.key, 0) + 1
        if not SAFE_KEY_RE.match(entry.key):
            report.add("MEDIUM", "suspicious_key", "Metadata key with unusual characters or length", key=entry.key[:120], snippet=_snippet(entry.key, 0, min(len(entry.key), 80)), fixable=True)
        is_template = entry.key == TEMPLATE_KEY or entry.key.startswith(TEMPLATE_KEY + ".")
        if entry.vtype == T_STRING and isinstance(entry.value, str):
            if is_template:
                template_hashes.append(hashlib.sha256(entry.value.encode("utf-8", "replace")).hexdigest())
                analyze_template(report, entry.key, entry.value, is_template=True)
            else:
                if len(entry.value) > OVERSIZED_STRING and not image_model:
                    report.add("MEDIUM", "oversized_metadata", f"Metadata string is {len(entry.value):,} characters (oversized)", key=entry.key, fixable=True)
                if not image_model:
                    analyze_template(report, entry.key, entry.value[:OVERSIZED_STRING], is_template=False)
        elif is_template and entry.vtype != T_STRING and entry.key != TEMPLATE_NAMES_KEY:
            report.add("HIGH", "template_type_mismatch", "Chat template key does not hold a string", key=entry.key, fixable=True)
    for key, count in seen.items():
        if count > 1:
            report.add("MEDIUM", "duplicate_key", f"Metadata key appears {count} times (later copy can shadow the first)", key=key, fixable=True)
    if template_hashes:
        report.template_sha256 = template_hashes[0]

    for t in head.tensors:
        if t.ggml_type not in GGML_BLOCK_INFO and not image_model:
            report.add("MEDIUM", "unknown_tensor_type", f"Tensor uses unknown ggml type {t.ggml_type}", key=t.name[:120])
            break
        if t.rel_offset % head.alignment:
            report.add("MEDIUM", "misaligned_tensor", "Tensor data offset is not aligned", key=t.name[:120])
            break

    # Alignment padding between the tensor directory and the data section must be zero.
    gap = head.data_start - head.header_end
    if gap > 0:
        raw = source.read_at(head.header_end, min(gap, SLACK_SAMPLE))
        nonzero = len(raw) - raw.count(0)
        if nonzero:
            hits = _magic_hits(raw)
            detail = f" ({', '.join(hits)})" if hits else ""
            report.add("CRITICAL", "slack_payload", f"{nonzero} non-zero byte(s) hidden in header alignment padding{detail}", fixable=True)

    size = source.size
    if head.expected_eof is not None and size is not None:
        if size > head.expected_eof:
            overlay = size - head.expected_eof
            report.overlay_bytes = overlay
            sample = source.read_at(head.expected_eof, min(overlay, OVERLAY_SAMPLE)) if deep_tail else b""
            nonzero = len(sample) - sample.count(0)
            hits = _magic_hits(sample) if sample else []
            entropy = shannon_entropy(sample) if nonzero else 0.0
            # Image GGUF converters often pad past the last tensor. Entropy alone is not a payload.
            suspicious = bool(hits) or (not image_model and (entropy >= 6.5 or overlay >= 65536))
            if suspicious and (hits or not image_model):
                why = ", ".join(hits) if hits else (f"entropy {entropy:.2f}" if entropy >= 6.5 else f"{overlay:,} bytes")
                report.add("CRITICAL", "eof_overlay_payload", f"Hidden data after the last tensor ({overlay:,} bytes; {why})", fixable=True)
            elif (nonzero or not deep_tail) and not image_model:
                report.add("MEDIUM", "eof_overlay", f"{overlay:,} unexpected byte(s) after the last tensor", fixable=True)
        elif size < head.expected_eof:
            report.add("MEDIUM", "truncated_file", f"File is {head.expected_eof - size:,} bytes shorter than its tensor directory says (truncated)")


def scan_local_file(path: str | Path) -> tuple[RadarReport, ParsedHeader | None]:
    p = Path(path)
    try:
        source = LocalFileSource(p)
    except OSError as exc:
        report = RadarReport(target=str(p), error=f"Could not open file: {exc}", verdict="ERROR")
        return report, None
    try:
        return scan_source(source, str(p))
    finally:
        source.close()


def scan_bytes(data: bytes, target: str = "<bytes>") -> RadarReport:
    return scan_source(BytesSource(data), target)[0]


def public_verdict(verdict: str) -> str:
    return verdict if verdict in VERDICTS else "ERROR"
