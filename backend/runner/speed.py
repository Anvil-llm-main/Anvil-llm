"""v1.6.1: speed options for llama-server — op offload (LDP-88), tensor overrides and n-gram lookup.

Every flag is passed only when the installed llama-server lists it in ``--help``; a flag the
user already put in Extra flags always wins.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

_OP_FLAGS = {"--no-op-offload", "--op-offload", "-nopo"}
_OT_FLAGS = {"-ot", "--override-tensor"}
_SPEC_FLAGS = {"--spec-type", "-lcd", "--lookup-cache-dynamic", "-lcs", "--lookup-cache-static", "-md", "--model-draft"}


def _user_flags(extra: str) -> set[str]:
    try:
        return {part.split("=", 1)[0] for part in shlex.split(extra or "")}
    except ValueError:
        return set()


def _cfg(runtime: Any) -> dict:
    return dict(getattr(runtime, "config", None) or {})


def _block_count(runtime: Any) -> int:
    try:
        from backend.runner.placement import _model_layers

        return int(_model_layers(runtime) or 0)
    except Exception:  # noqa: BLE001
        return 0


def partial_offload(runtime: Any, layers: int) -> bool:
    """True when some weights stay on the CPU: fewer layers offloaded than the model has,
    experts kept in RAM, or a tensor override that targets the CPU."""
    cfg = _cfg(runtime)
    extra = _user_flags(getattr(runtime, "extra_flags", "") or "")
    if cfg.get("cpu_moe") or int(cfg.get("n_cpu_moe") or 0) > 0 or extra & {"--cpu-moe", "-cmoe", "--n-cpu-moe", "-ncmoe"}:
        return True
    if "cpu" in str(cfg.get("override_tensor") or "").lower():
        return True
    if layers <= 0:
        return True
    blocks = _block_count(runtime)
    # llama.cpp counts the output layer too, so blocks + 1 layers means "everything".
    return bool(blocks) and layers < blocks + 1


def op_offload_args(runtime: Any, flags: set[str] | None, layers: int, rpc: bool) -> list[str]:
    mode = str(_cfg(runtime).get("op_offload") or "auto").lower()
    if mode == "on":
        return []
    if _user_flags(getattr(runtime, "extra_flags", "") or "") & _OP_FLAGS:
        return []
    if mode == "auto" and not (rpc and partial_offload(runtime, layers)):
        return []
    if flags is None or "--no-op-offload" not in flags:
        _warn(runtime, "op offload: this llama-server build does not list --no-op-offload; the setting is skipped.")
        return []
    return ["--no-op-offload"]


def override_tensor_args(runtime: Any, flags: set[str] | None) -> list[str]:
    value = str(_cfg(runtime).get("override_tensor") or "").strip()
    if not value or _user_flags(getattr(runtime, "extra_flags", "") or "") & _OT_FLAGS:
        return []
    if flags is not None and not (flags & _OT_FLAGS):
        _warn(runtime, "tensor overrides: this llama-server build does not list -ot / --override-tensor; skipped.")
        return []
    return ["--override-tensor" if flags and "--override-tensor" in flags else "-ot", value]


def ngram_cache_dir(runtime: Any) -> Path:
    custom = str(_cfg(runtime).get("ngram_cache_dir") or "").strip()
    if custom:
        return Path(custom).expanduser()
    from backend.config import DATA_DIR

    return Path(DATA_DIR) / "ngram-cache"


def ngram_support(flags: set[str] | None, help_text: str = "") -> dict:
    """Which n-gram lookup form the installed llama-server takes."""
    if flags is None:
        return {"supported": False, "reason": "llama-server --help could not be read."}
    has_lcd = bool(flags & {"-lcd", "--lookup-cache-dynamic"})
    if "--spec-type" in flags and "ngram-cache" in (help_text or "") and has_lcd:
        return {"supported": True, "form": "spec-type"}
    return {
        "supported": False,
        "reason": "This llama-server build has no --spec-type ngram-cache / --lookup-cache-dynamic (update the llama.cpp core).",
    }


def ngram_args(runtime: Any, flags: set[str] | None, help_text: str = "") -> list[str]:
    if not _cfg(runtime).get("ngram_lookup"):
        return []
    if _user_flags(getattr(runtime, "extra_flags", "") or "") & _SPEC_FLAGS:
        return []
    support = ngram_support(flags, help_text)
    if not support["supported"]:
        _warn(runtime, "n-gram lookup: " + support["reason"])
        return []
    folder = ngram_cache_dir(runtime)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _warn(runtime, f"n-gram lookup: cannot create the lookup cache folder ({exc.strerror}); skipped.")
        return []
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(getattr(runtime, "id", "") or "server"))[:80] or "server"
    lcd = "--lookup-cache-dynamic" if "--lookup-cache-dynamic" in flags else "-lcd"
    return ["--spec-type", "ngram-cache", lcd, str(folder / f"{name}.bin")]


def speed_args(runtime: Any, binary: Path, layers: int, rpc: bool) -> list[str]:
    from backend.runner.moe import help_output

    try:
        help = help_output(binary)
    except Exception:  # noqa: BLE001
        help = None
    flags = help[0] if help else None
    text = help[1] if help else ""
    out: list[str] = []
    out.extend(op_offload_args(runtime, flags, layers, rpc))
    out.extend(override_tensor_args(runtime, flags))
    out.extend(ngram_args(runtime, flags, text))
    return out


def flag_support(binary: Path | None) -> dict:
    from backend.runner.moe import help_output

    help = help_output(binary) if binary else None
    flags = help[0] if help else None
    text = help[1] if help else ""
    known = flags is not None
    return {
        "known": known,
        "no_op_offload": bool(known and "--no-op-offload" in flags),
        "override_tensor": bool(known and flags & _OT_FLAGS),
        "ngram": ngram_support(flags, text),
    }


def _warn(runtime: Any, message: str) -> None:
    try:
        from backend.runner.manager import append_log

        append_log("WARN", "llama.cpp", getattr(runtime, "name", "") or getattr(runtime, "id", ""), message)
    except Exception:  # noqa: BLE001
        pass
