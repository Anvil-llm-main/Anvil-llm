"""v1.6.2m: KV-cache quantisation, speculative decoding and cache reuse.

Flags are passed only when the installed llama-server lists them, and a flag already
present in Extra flags always wins (so the launch line is not doubled).
"""

from __future__ import annotations

import shlex
from typing import Any

_CACHE_K = {"-ctk", "--cache-type-k"}
_CACHE_V = {"-ctv", "--cache-type-v"}
_SPEC_TYPE = {"--spec-type"}
_SPEC_DRAFT = {"-md", "--model-draft", "--spec-draft-model"}
_SPEC_N = {"--spec-draft-n-max", "--draft-max", "--draft"}
_SPEC_GPU = {"--spec-draft-n-gpu-layers", "-ngld"}
_REUSE = {"--cache-reuse"}
_FLASH = {"-fa", "--flash-attn", "--flash-attention"}

SPEC_TYPES = ("none", "draft-mtp", "draft-simple", "ngram-simple", "ngram-map-k", "ngram-map-k4", "ngram-mod", "ngram-cache")


def _user_flags(extra: str) -> set[str]:
    try:
        return {part.split("=", 1)[0] for part in shlex.split(extra or "")}
    except ValueError:
        return set()


def _cfg(runtime: Any) -> dict:
    return dict(getattr(runtime, "config", None) or {})


def supported_spec_types(help_text: str, flags: set[str] | None) -> list[str]:
    """Speculative-decoding types this binary's --help actually lists, plus ``none``."""
    if not flags or "--spec-type" not in flags:
        return ["none"]
    text = help_text or ""
    found = ["none"]
    for name in SPEC_TYPES:
        if name != "none" and name in text:
            found.append(name)
    return found


def cache_type_args(runtime: Any, flags: set[str] | None) -> tuple[list[str], str]:
    """``(-ctk/-ctv argv, warning)``. V quantisation needs flash attention."""
    cfg = _cfg(runtime)
    user = _user_flags(getattr(runtime, "extra_flags", "") or "")
    args: list[str] = []
    warning = ""
    k = bool(cfg.get("cache_type_k_q8"))
    v = bool(cfg.get("cache_type_v_q8"))
    if k and not (user & _CACHE_K):
        if flags is None or (flags & _CACHE_K):
            flag = "--cache-type-k" if flags and "--cache-type-k" in flags else "-ctk"
            args += [flag, "q8_0"]
    if v and not (user & _CACHE_V):
        flash = str(cfg.get("flash_attn") or "auto").lower()
        if flash == "off" and not (user & _FLASH):
            warning = "Quantise V cache needs flash attention. Turn Flash Attention on, or it is turned on automatically when the server starts."
        if flags is None or (flags & _CACHE_V):
            flag = "--cache-type-v" if flags and "--cache-type-v" in flags else "-ctv"
            args += [flag, "q8_0"]
    return args, warning


def ensure_flash_for_v(runtime: Any) -> None:
    """V cache q8_0 requires flash attention. Auto-enable it unless Extra flags already set it."""
    cfg = _cfg(runtime)
    if not cfg.get("cache_type_v_q8"):
        return
    if _user_flags(getattr(runtime, "extra_flags", "") or "") & _FLASH:
        return
    if str(cfg.get("flash_attn") or "auto").lower() == "on":
        return
    cfg["flash_attn"] = "on"
    if getattr(runtime, "config", None) is not None:
        runtime.config["flash_attn"] = "on"


def spec_args(runtime: Any, flags: set[str] | None, help_text: str = "") -> list[str]:
    cfg = _cfg(runtime)
    user = _user_flags(getattr(runtime, "extra_flags", "") or "")
    kind = str(cfg.get("spec_type") or "none").strip().lower()
    if kind in {"", "none", "off"}:
        return []
    allowed = supported_spec_types(help_text, flags)
    if kind not in allowed:
        return []
    if user & _SPEC_TYPE:
        return []
    args = ["--spec-type", kind]
    draft = str(cfg.get("spec_draft_model") or "").strip()
    if draft and not (user & _SPEC_DRAFT) and (flags is None or flags & _SPEC_DRAFT):
        flag = "--spec-draft-model" if flags and "--spec-draft-model" in flags else ("--model-draft" if flags and "--model-draft" in flags else "-md")
        args += [flag, draft]
    try:
        nmax = int(cfg.get("spec_draft_n_max") if cfg.get("spec_draft_n_max") not in (None, "") else 3)
    except (TypeError, ValueError):
        nmax = 3
    nmax = max(1, min(16, nmax))
    if not (user & _SPEC_N) and (flags is None or flags & {"--spec-draft-n-max", "--draft-max", "--draft"}):
        flag = "--spec-draft-n-max" if flags is None or "--spec-draft-n-max" in (flags or set()) else ("--draft-max" if "--draft-max" in (flags or set()) else "--draft")
        if flags is None or flag in flags or "--spec-draft-n-max" in (flags or set()):
            args += [flag if flags is None or flag in (flags or set()) else "--spec-draft-n-max", str(nmax)]
    try:
        layers = int(cfg.get("spec_draft_gpu_layers") or 0)
    except (TypeError, ValueError):
        layers = 0
    if layers > 0 and not (user & _SPEC_GPU) and (flags is None or flags & _SPEC_GPU):
        flag = "--spec-draft-n-gpu-layers" if flags is None or "--spec-draft-n-gpu-layers" in (flags or set()) else "-ngld"
        args += [flag, str(min(999, layers))]
    return args


def cache_reuse_args(runtime: Any, flags: set[str] | None) -> list[str]:
    cfg = _cfg(runtime)
    if _user_flags(getattr(runtime, "extra_flags", "") or "") & _REUSE:
        return []
    try:
        n = int(cfg.get("cache_reuse") or 0)
    except (TypeError, ValueError):
        return []
    if n <= 0:
        return []
    if flags is not None and "--cache-reuse" not in flags:
        return []
    return ["--cache-reuse", str(min(1_048_576, n))]


def engine_option_args(runtime: Any, binary) -> list[str]:
    from backend.runner.moe import help_output

    help = help_output(binary)
    flags = help[0] if help else None
    text = help[1] if help else ""
    ensure_flash_for_v(runtime)
    args, _warning = cache_type_args(runtime, flags)
    args += spec_args(runtime, flags, text)
    args += cache_reuse_args(runtime, flags)
    return args
