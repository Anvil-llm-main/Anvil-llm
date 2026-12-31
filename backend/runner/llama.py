"""Real llama.cpp ``llama-server`` runner (Live inference mode)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import os
import shlex
import signal
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

from backend.runner.base import Runner, ServerRuntime

# llama.cpp server-context.cpp / server-task.cpp: HTTP 400 exceed_context_size_error.
_STRATA_PROMPT_TOKENS = re.compile(r"prompt \((\d+) tokens\)", re.IGNORECASE)
_STRATA_CTX_HYPHEN = re.compile(r"(\d+)-token context", re.IGNORECASE)
_STRATA_CTX_PAREN = re.compile(r"context \((\d+)\)", re.IGNORECASE)


def _runtime_engine(runtime: Any) -> str:
    return str((getattr(runtime, "config", None) or {}).get("engine") or "llama.cpp").strip().lower()


def _upstream_error_text(raw: str) -> str:
    text = str(raw or "").strip()
    if not text.startswith("{"):
        return text
    try:
        data = json.loads(text)
    except ValueError:
        return text
    if not isinstance(data, dict):
        return text
    err = data.get("error")
    if isinstance(err, dict) and err.get("message"):
        return str(err.get("message"))
    if data.get("message"):
        return str(data.get("message"))
    if isinstance(data.get("detail"), str):
        return data["detail"]
    return text


def _strata_context_limit(text: str) -> bool:
    lower = text.lower()
    return "exceeds the context window" in lower


def _strata_token_counts(text: str) -> tuple[int | None, int | None]:
    prompt = None
    ctx = None
    match = _STRATA_PROMPT_TOKENS.search(text)
    if match:
        prompt = int(match.group(1))
    match = _STRATA_CTX_HYPHEN.search(text) or _STRATA_CTX_PAREN.search(text)
    if match:
        ctx = int(match.group(1))
    return prompt, ctx


def llama_cpp_context_error(original: str) -> dict[str, Any]:
    """llama.cpp JSON body for a context-limit 400, with Strata's original text kept at the end."""
    prompt, ctx = _strata_token_counts(original)
    if prompt is not None and ctx is not None:
        message = f"request ({prompt} tokens) exceeds the available context size ({ctx} tokens), try increasing it"
    elif prompt is not None:
        message = f"request ({prompt} tokens) exceeds the available context size, try increasing it"
    elif ctx is not None:
        message = f"request exceeds the available context size ({ctx} tokens), try increasing it"
    else:
        message = "the request exceeds the available context size, try increasing it"
    if original:
        message = f"{message}. {original}"
    error: dict[str, Any] = {
        "code": 400,
        "message": message,
        "type": "exceed_context_size_error",
    }
    if prompt is not None:
        error["n_prompt_tokens"] = prompt
    if ctx is not None:
        error["n_ctx"] = ctx
    return {"error": error}


def forwarded_upstream_detail(runtime: Any, status_code: int, raw: str, fallback: str = "") -> str:
    """Pass upstream errors through, except a Strata context-limit 400 which is reworded for llama.cpp clients."""
    text = str(raw or "")
    if int(status_code) == 400 and _runtime_engine(runtime) == "strata":
        original = _upstream_error_text(text)
        if _strata_context_limit(original) or _strata_context_limit(text):
            return json.dumps(llama_cpp_context_error(original or text))
    clipped = text[:500]
    if clipped:
        return clipped
    return fallback


DEFAULT_START_TIMEOUT = 600.0
MIN_START_TIMEOUT = 60.0
MAX_START_TIMEOUT = 3600.0
STOP_TIMEOUT = 10.0


def start_timeout() -> float:
    """Seconds to wait for llama-server to become healthy.

    Default is 10 minutes so large NAS + vision (mmproj) models can finish
    loading on a 1 Gb link. Override with ``LLM_DASH_LLAMA_START_TIMEOUT``
    (clamped to 60–3600 seconds). Invalid values fall back to the default.
    """
    raw = os.environ.get("LLM_DASH_LLAMA_START_TIMEOUT", str(int(DEFAULT_START_TIMEOUT)))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = DEFAULT_START_TIMEOUT
    return max(MIN_START_TIMEOUT, min(MAX_START_TIMEOUT, value))


# Back-compat alias; prefer :func:`start_timeout` so env changes are honoured at
# launch time rather than at import time.
START_TIMEOUT = DEFAULT_START_TIMEOUT
MAX_THREADS = 8
# Flags the dashboard already controls; extra_flags may not override them.
_RESERVED_FLAGS = {"-m", "--model", "--port", "--host", "-c", "--ctx-size", "-ngl", "--n-gpu-layers", "-t", "--threads"}


def find_binary(prefer: str | None = None) -> Path | None:
    override = os.environ.get("LLM_DASH_LLAMA_SERVER")
    if override:
        path = Path(override).expanduser()
        return path if path.is_file() and os.access(path, os.X_OK) else None
    from backend.updater.core import find_llama_server

    return find_llama_server(prefer=prefer)


def _find(prefer: str | None) -> Path | None:
    """Call find_binary. A zero-argument stand-in (tests) still works."""
    try:
        return find_binary(prefer)
    except TypeError:
        return find_binary()


def binary_for(runtime: ServerRuntime) -> Path | None:
    """GPU build, CPU build, a llama-core/test-* binary, or whichever the server asked for."""
    cfg = runtime.config or {}
    choice = str(cfg.get("llama_device") or "auto").strip().lower()
    if choice.startswith("test-"):
        from backend.updater.core import find_test_llama_server

        return find_test_llama_server(choice)
    if choice in {"cpu"}:
        return _find("cpu") or _find("gpu") or _find(None)
    if choice in {"gpu", "cuda", "vulkan", "rocm"}:
        return _find("gpu") or _find("cpu") or _find(None)
    return _find("auto")


def host_has_gpu() -> bool:
    try:
        from backend.system import detect_backend

        return str(detect_backend().get("detected_backend") or "cpu").lower() != "cpu"
    except Exception:  # noqa: BLE001
        return False


def default_threads() -> int:
    return max(1, min(os.cpu_count() or 1, MAX_THREADS))


def cpu_safe_defaults() -> dict[str, Any]:
    gpu = host_has_gpu()
    return {
        "context": 4096 if gpu else 2048,
        "layers": 33 if gpu else 0,
        "threads": default_threads(),
        "has_gpu": gpu,
    }


_FREE_MULTI_GPU_FLAGS = {"--tensor-split", "-ts", "--split-mode", "-sm", "--main-gpu", "-mg"}


def strip_free_multi_gpu_flags(extra: str) -> tuple[str, list[str]]:
    """On Free, drop multi-GPU flags (and their values) from Extra flags. Saved text is unchanged."""
    if not extra or not extra.strip():
        return extra or "", []
    try:
        parts = shlex.split(extra)
    except ValueError:
        return extra, []
    kept: list[str] = []
    dropped: list[str] = []
    skip_value = False
    for part in parts:
        if skip_value:
            dropped.append(part)
            skip_value = False
            continue
        flag = part.split("=", 1)[0]
        if flag in _FREE_MULTI_GPU_FLAGS:
            dropped.append(part)
            if "=" not in part:
                skip_value = True
            continue
        kept.append(part)
    return " ".join(shlex.quote(p) for p in kept), dropped


def extra_flags_for_launch(runtime: ServerRuntime) -> str:
    extra = getattr(runtime, "extra_flags", "") or ""
    try:
        from backend.licensing.gate import feature_allowed

        if feature_allowed("multi_gpu"):
            return extra
    except Exception:  # noqa: BLE001
        return extra
    filtered, dropped = strip_free_multi_gpu_flags(extra)
    if dropped:
        try:
            from backend.runner.manager import append_log

            append_log(
                "WARN",
                "licence",
                getattr(runtime, "name", None) or getattr(runtime, "id", "server"),
                "ignored multi-GPU Extra flags on Free ("
                + ", ".join(dropped)
                + "): tensor split and GPU pinning need a Pro licence",
            )
        except Exception:  # noqa: BLE001
            pass
    return filtered


def _extra_args(extra: str) -> list[str]:
    if not extra or not extra.strip():
        return []
    try:
        parts = shlex.split(extra)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Extra flags could not be parsed: {exc}") from exc
    for part in parts:
        flag = part.split("=", 1)[0]
        if flag in _RESERVED_FLAGS:
            raise HTTPException(status_code=400, detail=f"{flag} is set by Anvil-LLM; change it in the instance settings instead.")
    return parts


def bind_host(runtime: ServerRuntime) -> str:
    """127.0.0.1 by default; 0.0.0.0 when LAN Bind is enabled for this server."""
    return "0.0.0.0" if (runtime.lan_bind or runtime.config.get("lan_bind")) else "127.0.0.1"


_MMPROJ_FLAGS = {"--mmproj", "-mm", "--no-mmproj", "--mmproj-url", "-mmu"}
_REASONING_FLAGS = {"--reasoning-budget", "--reasoning-format"}


def _user_flags(extra: str) -> set[str]:
    try:
        return {part.split("=", 1)[0] for part in shlex.split(extra or "")}
    except ValueError:
        return set()


def _inside_model_folders(path: Path, model: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    try:
        if resolved.parent == model.resolve().parent:
            return True
    except OSError:
        pass
    try:
        from backend.config import get_folders

        for folder in get_folders():
            root = Path(folder["path"]).expanduser()
            try:
                resolved.relative_to(root.resolve())
                return True
            except (ValueError, OSError):
                continue
    except Exception:  # noqa: BLE001
        pass
    return False


def resolve_mmproj(runtime: ServerRuntime) -> Path | None:
    """The projector to pass with --mmproj for this runtime, or None.

    ``auto`` pairs a matching mmproj*.gguf in the model's folder, ``none`` disables it and an
    absolute path picks one explicitly (must be a projector inside a model folder).
    Turning the Vision capability off also skips the projector (saves RAM).
    """
    from backend.models.gguf_info import find_mmproj, is_projector_file

    choice = str(runtime.mmproj or runtime.config.get("mmproj") or "auto").strip()
    if choice.lower() in {"none", "off"}:
        return None
    if _user_flags(runtime.extra_flags) & _MMPROJ_FLAGS:
        return None
    flags = runtime.enabled_capabilities or {}
    if flags.get("Vision") is False:
        return None
    model = Path(runtime.model or "")
    if choice.lower() in {"", "auto"}:
        return find_mmproj(model) if model.is_file() else None
    candidate = Path(choice).expanduser()
    if not candidate.is_absolute() or not candidate.is_file() or not is_projector_file(candidate):
        raise HTTPException(status_code=400, detail=f"Vision projector not found or not an mmproj GGUF: {choice}")
    if not _inside_model_folders(candidate, model):
        raise HTTPException(status_code=400, detail="Vision projector must be in the model's folder or a configured model folder.")
    return candidate


def thinking_disabled(runtime: ServerRuntime) -> bool:
    flags = runtime.enabled_capabilities or {}
    return (not runtime.thinking) or flags.get("Thinking") is False


def resolved_thinking_budget(runtime: ServerRuntime) -> int:
    """Token budget for ``--reasoning-budget``. ``-1`` means unlimited (omit the flag)."""
    raw = getattr(runtime, "thinking_budget", None)
    if raw is None:
        raw = (runtime.config or {}).get("thinking_budget", -1)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return -1


def reasoning_budget_args(runtime: ServerRuntime) -> list[str]:
    """``--reasoning-budget`` arguments for this server.

    Thinking off passes ``0`` unless extra flags already set the flag.
    Thinking on passes a budget of ``0`` or more, and omits the flag when the
    budget is ``-1`` so older llama.cpp builds keep their unrestricted default.
    """
    if _user_flags(runtime.extra_flags) & {"--reasoning-budget"}:
        return []
    if thinking_disabled(runtime):
        return ["--reasoning-budget", "0"]
    budget = resolved_thinking_budget(runtime)
    if budget >= 0:
        return ["--reasoning-budget", str(budget)]
    return []


_EMBEDDING_FLAGS = {"--embedding", "--embeddings"}


def runtime_capabilities(runtime: ServerRuntime) -> set[str]:
    caps = {str(item) for item in (runtime.detected_capabilities or [])}
    if caps or not runtime.model:
        return caps
    try:
        from backend.models.gguf_info import detect_capabilities

        return {str(item) for item in detect_capabilities(Path(runtime.model))}
    except Exception:  # noqa: BLE001
        return set()


def _test_llama_mmproj_args(runtime: ServerRuntime, projector: Path | None, command: list[str]) -> list[str]:
    """Launch-only flags for a selected test llama.cpp build. Saved extra flags stay unchanged."""
    choice = str((runtime.config or {}).get("llama_device") or "").strip().lower()
    if not choice.startswith("test-"):
        return []
    present = set(command) | _user_flags(runtime.extra_flags)
    extra: list[str] = []
    if projector and "--mmproj-vram-swap" not in present:
        extra.append("--mmproj-vram-swap")
    if "--no-mmproj-offload" not in present:
        extra.append("--no-mmproj-offload")
    return extra


def embedding_mode(runtime: ServerRuntime) -> bool:
    """v1.5.2: embedding models (nomic-embed, bge, ...) are launched with --embedding."""
    caps = runtime_capabilities(runtime)
    if "Embedding" not in caps or "Chat" in caps:
        return False
    return (runtime.enabled_capabilities or {}).get("Embedding", True) is not False


def build_command(binary: Path, runtime: ServerRuntime) -> list[str]:
    original_extra = runtime.extra_flags
    runtime.extra_flags = extra_flags_for_launch(runtime)
    try:
        return _build_command(binary, runtime)
    finally:
        runtime.extra_flags = original_extra


def _build_command(binary: Path, runtime: ServerRuntime) -> list[str]:
    layers = int(runtime.layers or 0) if host_has_gpu() else 0
    rpc_endpoints = list(runtime.rpc_endpoints or [])
    if rpc_endpoints:
        # Stage 4c-5: layers must be "offloaded" for llama.cpp to place them on RPC devices,
        # even on a CPU-only master. 0 means "all" here.
        if "--rpc" in _user_flags(runtime.extra_flags):
            raise HTTPException(status_code=400, detail="Remove --rpc from Extra flags: cluster workers are chosen in the server's Cluster section.")
        layers = int(runtime.layers or 0) or 999
    threads = int(runtime.config.get("threads") or 0) or default_threads()
    command = [
        str(binary),
        "--model", runtime.model,
        "--host", bind_host(runtime),
        "--port", str(int(runtime.port)),
        "--ctx-size", str(max(256, int(runtime.context or 2048))),
        "--n-gpu-layers", str(max(0, layers)),
        "--threads", str(threads),
        "--alias", runtime.model_name or Path(runtime.model).stem,
        "--metrics",
    ]
    projector = resolve_mmproj(runtime)
    runtime.mmproj_path = str(projector) if projector else ""
    if projector:
        command.extend(["--mmproj", str(projector)])
    command.extend(_test_llama_mmproj_args(runtime, projector, command))
    command.extend(reasoning_budget_args(runtime))
    if embedding_mode(runtime) and not (_user_flags(runtime.extra_flags) & _EMBEDDING_FLAGS):
        command.append("--embedding")
    command.extend(gpu_args(runtime))
    from backend.second_slot import launch_args as second_slot_args
    from backend.second_slot import strip_extra

    second_args = second_slot_args(runtime, binary)
    if second_args:
        runtime.extra_flags = strip_extra(runtime.extra_flags)
    command.extend(context_args(runtime))
    command.extend(ubatch_args(runtime))
    command.extend(embedding_batch_args(runtime))
    command.extend(moe_command_args(runtime, binary))
    command.extend(flash_attn_args(runtime, binary))
    # v1.6.1: --no-op-offload (auto for partial offload over RPC), -ot and n-gram lookup.
    from backend.runner.speed import speed_args

    command.extend(speed_args(runtime, binary, layers, bool(rpc_endpoints)))
    # v1.5.10i: per-server chat template (--chat-template / --chat-template-file) and template
    # thinking (--chat-template-kwargs '{"enable_thinking":...}'). Extra flags win.
    from backend.chat_templates import chat_template_args

    command.extend(chat_template_args(runtime))
    from backend.runner.engine_opts import engine_option_args

    command.extend(engine_option_args(runtime, binary))
    if rpc_endpoints:
        from backend.cluster.master import rpc_command_args

        command.extend(rpc_command_args(runtime, binary))
    command.extend(_extra_args(runtime.extra_flags))
    command.extend(second_args)
    try:
        from backend.kv_cache import launch_args

        command.extend(launch_args(runtime))
    except Exception:  # noqa: BLE001
        pass
    return command


def normalize_flash_attn(value: Any) -> str:
    text = str(value or "auto").strip().lower()
    if text in {"on", "1", "true", "yes"}:
        return "on"
    if text in {"off", "0", "false", "no"}:
        return "off"
    return "auto"


_FLASH_FLAGS = {"-fa", "--flash-attn", "--flash-attention"}
# Newer llama.cpp: "-fa, --flash-attn [on|off|auto]". Older builds take a bare -fa.
_FLASH_VALUE_RE = re.compile(
    r"(?:-fa|--flash-attn|--flash-attention)\b[^\n]{0,120}?(?:on\|off\|auto|auto\|on\|off)",
    re.I,
)


def flash_attn_syntax(help_text: str = "", flags: set[str] | None = None) -> str:
    """``value`` if the core wants ``-fa on|off|auto``, ``flag`` if it takes a bare ``-fa``, else ``""``."""
    listed = flags is None or "--flash-attn" in flags or "-fa" in flags or "--flash-attention" in flags
    if flags is not None and not listed:
        return ""
    if _FLASH_VALUE_RE.search(help_text or ""):
        return "value"
    if flags is not None and listed:
        return "flag"
    if help_text and ("--flash-attn" in help_text or "-fa " in help_text or help_text.startswith("-fa")):
        return "flag"
    return ""


def _flash_flag_name(flags: set[str] | None, help_text: str = "") -> str:
    if flags is not None:
        if "--flash-attn" in flags:
            return "--flash-attn"
        if "-fa" in flags:
            return "-fa"
    if "--flash-attn" in (help_text or ""):
        return "--flash-attn"
    return "--flash-attn"


def flash_attn_args(runtime: ServerRuntime, binary: Path) -> list[str]:
    """v1.5.9m: map the server's Flash Attention setting to the installed llama-server flag.

    Auto omits the flag (same as before this option existed). Extra flags that already
    contain ``-fa`` / ``--flash-attn`` win. The value form is used when ``--help`` lists
    ``on|off|auto``; otherwise On is a bare ``--flash-attn`` and Off is skipped.
    """
    mode = normalize_flash_attn((runtime.config or {}).get("flash_attn"))
    if mode == "auto":
        return []
    if _user_flags(runtime.extra_flags) & _FLASH_FLAGS:
        return []
    from backend.runner.moe import help_output

    help = help_output(binary)
    flags = help[0] if help else None
    text = help[1] if help else ""
    syntax = flash_attn_syntax(text, flags)
    if not syntax:
        _flash_attn_warn(runtime, "Flash Attention is not listed by this llama.cpp core, or --help could not be read; the setting was not passed.")
        return []
    flag = _flash_flag_name(flags, text)
    if mode == "on":
        return [flag, "on"] if syntax == "value" else [flag]
    if syntax == "value":
        return [flag, "off"]
    _flash_attn_warn(runtime, "This llama.cpp core only supports a bare --flash-attn (On); Off was not passed.")
    return []


def _flash_attn_warn(runtime: ServerRuntime, message: str) -> None:
    try:
        from backend.runner.manager import append_log

        append_log("WARN", "llama-server", runtime.name or runtime.id, message)
    except Exception:  # noqa: BLE001
        pass


def moe_command_args(runtime: ServerRuntime, binary: Path) -> list[str]:
    """v1.5.6: --cpu-moe / --n-cpu-moe / --moe-cache-mib / --moe-cache-cpu-share.

    Only flags the installed llama-server lists in --help are passed (never breaks a start
    on an older core); the cache flags need a GPU. Empty settings add nothing, so commands
    for existing servers are unchanged and zero-downtime re-attach still matches.
    """
    cfg = runtime.config or {}
    if not (cfg.get("cpu_moe") or cfg.get("n_cpu_moe") or cfg.get("moe_cache_mib")):
        return []
    from backend.runner.moe import help_flags, moe_args

    args, skipped = moe_args(cfg, _user_flags(runtime.extra_flags), flags=help_flags(binary), gpu=host_has_gpu())
    if skipped:
        try:
            from backend.runner.manager import append_log

            append_log("WARN", "llama-server", runtime.name or runtime.id, "MoE option skipped: " + ", ".join(skipped))
        except Exception:  # noqa: BLE001
            pass
    return args


_PARALLEL_FLAGS = {"--parallel", "-np"}
_ROPE_SCALING_FLAGS = {"--rope-scaling"}
_ROPE_SCALE_FLAGS = {"--rope-scale"}
_YARN_ORIG_FLAGS = {"--yarn-orig-ctx"}
_ROPE_FREQ_FLAGS = {"--rope-freq-base"}
_ROPE_TYPES = {"none", "linear", "yarn"}


def _num_arg(value: Any, cast=float, *, low: float = 0.0, high: float = 1e10) -> Any:
    try:
        number = cast(value)
    except (TypeError, ValueError):
        return None
    if number != number or number <= low or number > high:  # NaN / out of range
        return None
    return number


def _fmt(number: float) -> str:
    return f"{float(number):.6g}"


def context_args(runtime: ServerRuntime) -> list[str]:
    """v1.5.5: --parallel and RoPE / YaRN flags from the instance's dedicated settings.

    Values are validated numbers / a fixed set of words (never free text) and are passed as
    argv entries (no shell). A flag the user already put in Extra flags wins.
    """
    cfg = runtime.config or {}
    user = _user_flags(runtime.extra_flags)
    args: list[str] = []
    slots = _num_arg(cfg.get("parallel"), int, low=0, high=64)
    if slots and not (user & _PARALLEL_FLAGS) and not getattr(runtime, "second_slot_active", False):
        args += ["--parallel", str(int(slots))]
    scaling = str(cfg.get("rope_scaling") or "").strip().lower()
    if scaling in _ROPE_TYPES and not (user & _ROPE_SCALING_FLAGS):
        args += ["--rope-scaling", scaling]
    if scaling in {"linear", "yarn"}:
        scale = _num_arg(cfg.get("rope_scale"), float, low=0.0, high=64.0)
        if scale and not (user & _ROPE_SCALE_FLAGS):
            args += ["--rope-scale", _fmt(scale)]
        if scaling == "yarn":
            orig = _num_arg(cfg.get("yarn_orig_ctx"), int, low=0, high=1_048_576)
            if orig and not (user & _YARN_ORIG_FLAGS):
                args += ["--yarn-orig-ctx", str(int(orig))]
    base = _num_arg(cfg.get("rope_freq_base"), float, low=0.0, high=1e10)
    if base and not (user & _ROPE_FREQ_FLAGS):
        args += ["--rope-freq-base", _fmt(base)]
    return args


_UBATCH_FLAGS = {"-ub", "--ubatch-size"}


def embedding_batch_args(runtime: ServerRuntime) -> list[str]:
    """Embedding inputs fail when batch is smaller than ubatch or the context. Use those settings."""
    if not embedding_mode(runtime):
        return []
    if _user_flags(runtime.extra_flags) & {"-b", "--batch-size"}:
        return []
    context = max(0, int(runtime.context or 0))
    ubatch = _num_arg((runtime.config or {}).get("ubatch_size"), int, low=0, high=65536) or 0
    batch = max(context, int(ubatch or 0))
    if batch <= 0:
        return []
    return ["-b", str(batch)]


def ubatch_args(runtime: ServerRuntime) -> list[str]:
    """v1.6.2k: -ub N from the per-server Ubatch size setting; blank / 0 passes nothing (llama default 512)."""
    size = _num_arg((runtime.config or {}).get("ubatch_size"), int, low=0, high=65536)
    if not size or (_user_flags(runtime.extra_flags) & _UBATCH_FLAGS):
        return []
    return ["-ub", str(int(size))]


_TENSOR_FLAGS = {"--tensor-split", "-ts"}
_MAIN_GPU_FLAGS = {"--main-gpu", "-mg"}
_SPLIT_FLAGS = {"--split-mode", "-sm"}


def _rpc_worker_only(runtime: ServerRuntime) -> bool:
    """Worker-only mode with at least one live RPC endpoint (host GPUs stay unused)."""
    if not list(runtime.rpc_endpoints or []):
        return False
    from backend.cluster.master import rpc_worker_only_enabled

    return rpc_worker_only_enabled(runtime)


def gpu_args(runtime: ServerRuntime) -> list[str]:
    """v1.5.3a: --main-gpu / --tensor-split / --split-mode from the instance's GPU settings."""
    cfg = runtime.config or {}
    if not host_has_gpu():
        return []
    user = _user_flags(runtime.extra_flags)
    args: list[str] = []
    split = str(cfg.get("tensor_split") or "").strip()
    assignment = str(runtime.gpu_assignment or cfg.get("gpu_assignment") or "auto").strip().lower()
    if split and not (user & _TENSOR_FLAGS):
        args += ["--tensor-split", split]
        if not (user & _SPLIT_FLAGS):
            args += ["--split-mode", "layer"]
    elif assignment == "split" and not (user & _SPLIT_FLAGS):
        args += ["--split-mode", "layer"]
    try:
        main_gpu = int(cfg.get("main_gpu", -1))
    except (TypeError, ValueError):
        main_gpu = -1
    # --main-gpu indexes a host GPU. Worker-only runs have none in the device list;
    # an explicit --main-gpu / -mg in Extra flags is still appended later.
    if main_gpu >= 0 and not (user & _MAIN_GPU_FLAGS) and not _rpc_worker_only(runtime):
        args += ["--main-gpu", str(main_gpu)]
    return args


def gpu_env(runtime: ServerRuntime) -> dict[str, str]:
    """Pin an instance to specific GPUs (CUDA / ROCm / Vulkan device visibility).

    CPU-only hosts always get an empty env: setting ``CUDA_VISIBLE_DEVICES=0``
    when ``host_has_gpu()`` is false is misleading and can confuse backends.

    Worker-only RPC also leaves visibility unset. Restricting
    ``CUDA_VISIBLE_DEVICES`` (or hiding every local GPU) stops llama.cpp from
    registering the RPC devices.
    """
    if not host_has_gpu() or _rpc_worker_only(runtime):
        return {}
    assignment = str(runtime.gpu_assignment or (runtime.config or {}).get("gpu_assignment") or "auto").strip().lower().replace(" ", "")
    if assignment in {"", "auto", "split", "all"}:
        return {}
    import re as _re

    if not _re.fullmatch(r"\d{1,2}(,\d{1,2}){0,15}", assignment):
        return {}
    return {"CUDA_VISIBLE_DEVICES": assignment, "HIP_VISIBLE_DEVICES": assignment, "GGML_VK_VISIBLE_DEVICES": assignment}


_GPU_VISIBILITY = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES")


def _env_for(binary: Path, api_key: str | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(extra or {})
    # llama-server reads LLAMA_API_KEY, which keeps the key out of `ps` output.
    env.pop("LLAMA_API_KEY", None)
    if api_key:
        env["LLAMA_API_KEY"] = api_key
    lib_dir = str(binary.parent)
    env["LD_LIBRARY_PATH"] = lib_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def launch_env(runtime: ServerRuntime, binary: Path, api_key: str | None = None) -> dict[str, str]:
    """Process environment for a llama-server (or Basalt) start.

    Worker-only RPC sets local GPU visibility variables to empty strings so
    llama-server hides host GPUs and sees only the RPC worker devices (RPC0, ...).
    """
    env = _env_for(binary, api_key, gpu_env(runtime))
    if _rpc_worker_only(runtime) and not (_user_flags(runtime.extra_flags) & {"--device", "-dev"}):
        for key in _GPU_VISIBILITY:
            env[key] = ""
    return env


def _log_level(line: str) -> str:
    lower = line.lower()
    if "error" in lower or "failed" in lower:
        return "ERROR"
    if "warn" in lower:
        return "WARN"
    return "INFO"


# --- v1.5.4e: zero-downtime Anvil-LLM updates -------------------------------------------------
# llama-server runs in its own session with its output going to a log file (not a pipe tied to
# this process), and its PID metadata is persisted so a restarted dashboard can re-attach.
RECORD_FILE = "runtime_pids.json"
_ATTACH_POLL = 2.0


def keep_servers_on_exit() -> bool:
    """True when a normal dashboard shutdown must leave llama-server processes running."""
    if os.environ.get("ANVIL_STOP_SERVERS_ON_EXIT", "").strip().lower() in {"1", "true", "yes", "on"}:
        return False
    if os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules:
        return False
    return True


def _runtime_dir() -> Path:
    from backend import config

    return Path(config.DATA_DIR)


def _record_path() -> Path:
    return _runtime_dir() / RECORD_FILE


def _startup_exit_detail(runtime: ServerRuntime, code: int | None) -> str:
    engine = str((runtime.config or {}).get("engine") or "llama.cpp")
    names = {"llama.cpp": "llama-server", "strata": "Strata", "qengine": "QEngine", "basalt": "Basalt"}
    label = names.get(engine, engine)
    line = _last_useful_log(runtime.id, int(getattr(runtime, "log_start", 0) or 0))
    lower = line.lower()
    if "out of memory" in lower or "cuda error: out of memory" in lower or "insufficient memory" in lower:
        gpu = _gpu_number(line)
        if gpu is None:
            return "Not enough GPU memory."
        return f"Not enough GPU memory on GPU {gpu}."
    detail = f"{label} exited during startup (code {code})."
    if line:
        detail += " " + line
    else:
        detail += " See Live Server Logs."
    return detail


def _gpu_number(line: str) -> str | None:
    import re

    match = re.search(r"(?:gpu|cuda|device)\s*([0-9]+)", line, re.IGNORECASE)
    return match.group(1) if match else None


def _last_useful_log(server_id: str, offset: int = 0) -> str:
    path = _log_path(server_id)
    try:
        data = path.read_bytes()
        lines = data[offset:].decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    for line in reversed(lines[-80:]):
        text = line.strip()
        if not text:
            continue
        low = text.lower()
        if "api_key" in low or "api-key" in low or text.startswith("exec ") or "--api-key" in low:
            continue
        if any(word in low for word in ("error", "avx", "memory", "needs", "failed", "exited", "unsupported")):
            return text[:240]
    return ""


def _log_path(server_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in server_id)
    return _runtime_dir() / "runtime-logs" / f"llama-{safe}.log"


def load_records() -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(_record_path().read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_records(records: dict[str, dict[str, Any]]) -> None:
    path = _record_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, indent=2))
    os.replace(tmp, path)


def save_record(server_id: str, record: dict[str, Any]) -> None:
    records = load_records()
    records[server_id] = record
    try:
        _write_records(records)
    except OSError:
        pass


def clear_record(server_id: str) -> None:
    records = load_records()
    if records.pop(server_id, None) is not None:
        try:
            _write_records(records)
        except OSError:
            pass


def _key_fingerprint(api_key: str | None) -> str:
    return hashlib.sha256((api_key or "").encode()).hexdigest()[:16]


def pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        if stat.rsplit(")", 1)[1].split()[0] == "Z":
            return False
    except (OSError, IndexError):
        pass
    return True


def _settings_fp(runtime: Any) -> str:
    import hashlib
    import json

    cfg = dict(getattr(runtime, "config", None) or {})
    blob = json.dumps({
        "model": str(getattr(runtime, "model", "") or ""),
        "context": getattr(runtime, "context", 0),
        "strata_vision": cfg.get("strata_vision"),
        "strata_kv": cfg.get("strata_kv"),
        "strata_spec": cfg.get("strata_spec"),
        "strata_vram_reserve_mib": cfg.get("strata_vram_reserve_mib"),
        "strata_layer_split": cfg.get("strata_layer_split"),
        "gpu_assignment": cfg.get("gpu_assignment"),
    }, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def pid_cmdline(pid: int) -> str:
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.parent.exists():
        return ""
    try:
        return cmdline.read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def pid_is_llama_server(pid: int) -> bool:
    """On Linux confirm the PID really is a llama-server (guards against PID reuse)."""
    if not Path(f"/proc/{pid}").exists() and Path("/proc").exists():
        return False
    if not Path("/proc").exists():
        return True  # no /proc (non-Linux): rely on the health check
    return "llama-server" in pid_cmdline(pid)


def pid_matches_engine(pid: int, engine: str) -> bool:
    """Confirm the PID still belongs to the engine recorded for this server."""
    if not Path("/proc").exists():
        return True
    text = pid_cmdline(pid)
    if not text:
        return False
    engine = engine or "llama.cpp"
    if engine == "basalt":
        return "basalt" in text
    if engine == "strata":
        return "strata" in text and "serve" in text
    if engine == "qengine":
        return "run.sh" in text or "qengine" in text.lower()
    return "llama-server" in text


def _signal_pid(pid: int, sig: int) -> bool:
    """Signal the process group (llama-server is a session leader) falling back to the PID."""
    try:
        os.killpg(os.getpgid(pid), sig)
        return True
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        try:
            os.kill(pid, sig)
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return False


def _strata_single_gpu_warning(runtime: ServerRuntime, pid: int) -> str:
    from backend.runner.strata import _gpus_for, collect_process_tree, gpus_used_by_tree

    wanted = _gpus_for(runtime)
    if len(wanted) < 2:
        return ""
    used = gpus_used_by_tree(collect_process_tree(int(pid or 0)))
    if len(used) == 1:
        return "Running on one GPU. This multi-GPU Strata server did not split across the selected cards."
    return ""


def _previous_strata_tree(self, server_id: str, engine: str) -> list:
    from backend.runner.strata import collect_process_tree

    previous_pid = None
    proc_now = self._procs.get(server_id)
    if proc_now is not None:
        previous_pid = proc_now.pid
    elif server_id in self._attached:
        previous_pid = self._attached.get(server_id)
    else:
        record = load_records().get(server_id)
        stale = int((record or {}).get("pid") or 0)
        rec_engine = str((record or {}).get("engine") or engine or "llama.cpp")
        if stale and pid_alive(stale) and pid_matches_engine(stale, rec_engine):
            previous_pid = stale
    return collect_process_tree(previous_pid)


def _running_text(runtime: ServerRuntime) -> str:
    skipped = list(getattr(runtime, "rpc_skipped_names", None) or [])
    if skipped:
        return "degraded: running without " + ", ".join(skipped)
    waiting = list(getattr(runtime, "rpc_rejoin_available", None) or [])
    count = len(runtime.rpc_endpoints or [])
    if _rpc_worker_only(runtime):
        noun = "worker" if count == 1 else "workers"
        base = f"Running · worker only ({count} {noun})"
    elif count:
        base = f"Running · split over {count} worker{'s' if count != 1 else ''}"
    else:
        base = "Running"
    note = str(getattr(runtime, "second_slot_note", "") or "")
    if note:
        base = f"{base} · {note}"
    if waiting:
        names = ", ".join(item.get("name") or item.get("id") or "worker" for item in waiting if isinstance(item, dict))
        suffix = f" · Worker back: restart to use {names}" if names else " · Worker back: restart to use it"
        return base + suffix
    return base


def _make_tracker(runtime: ServerRuntime, log_file: Path, pid: int | None, log_start: int) -> Any:
    """Load-stage tracker for this start (v1.5.10e). Never allowed to break a start."""
    try:
        from backend.runner.loadprogress import LoadTracker

        endpoints = list(runtime.rpc_endpoints or [])
        names: list[str] = []
        if endpoints:
            try:
                from backend.cluster import store
                from backend.cluster.master import _worker_label

                for wid in list(runtime.rpc_workers or []):
                    names.append(_worker_label(store.get_worker(wid), wid))
            except Exception:  # noqa: BLE001
                names = []
        return LoadTracker(endpoints, names, runtime.model, log_file, pid, log_start)
    except Exception:  # noqa: BLE001
        return None


async def _apply_tracker(runtime: ServerRuntime, tracker: Any) -> None:
    try:
        from backend.runner.loadprogress import status_line

        snap = await tracker.poll()
        runtime.load = snap
        if tracker.workers:
            # Cluster load: the stage text and bar replace the generic time-based figure.
            runtime.progress = max(0, min(99, int(snap.get("progress") or 0)))
            runtime.status_text = status_line(snap, runtime.model_name or "model")
    except Exception:  # noqa: BLE001
        pass


class LlamaServerRunner(Runner):
    name = "llama-server"

    def __init__(self) -> None:
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._readers: dict[str, asyncio.Task] = {}
        # Key each process was launched with; proxies keep using it until a restart.
        self._launch_keys: dict[str, str] = {}
        # v1.5.4e: servers re-attached after a dashboard restart (we own no Process handle).
        self._attached: dict[str, int] = {}
        self._monitors: dict[str, asyncio.Task] = {}
        self._detached = False

    def upstream_headers(self, runtime: ServerRuntime) -> dict[str, str]:
        key = self._launch_keys.get(runtime.id)
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def start(self, runtime: ServerRuntime) -> ServerRuntime:
        from backend.runner.manager import append_log

        # v1.6.1: per-server engine switch. Basalt servers launch `basalt serve` with the same
        # process handling, log file and /health readiness as llama-server.
        engine = str((runtime.config or {}).get("engine") or "llama.cpp")
        if engine == "basalt":
            return await self._start_basalt(runtime)
        if engine in {"strata", "qengine"}:
            return await self._start_engine(runtime, engine)
        try:
            from backend.runner.autotune import apply_to_runtime

            apply_to_runtime(runtime)
        except Exception:  # noqa: BLE001
            pass
        spec = str((runtime.config or {}).get("spec_type") or "")
        if spec.startswith("draft") and not (runtime.config or {}).get("spec_draft_model"):
            try:
                from backend.models.gguf_info import find_draft

                draft = find_draft(runtime.model)
                if draft is not None:
                    runtime.config["spec_draft_model"] = str(draft)
            except Exception:  # noqa: BLE001
                pass
        binary = binary_for(runtime)
        if not binary:
            choice = str((runtime.config or {}).get("llama_device") or "auto").strip().lower()
            if choice.startswith("test-"):
                raise HTTPException(
                    status_code=503,
                    detail=f"The selected test llama.cpp build ({choice}) is not installed.",
                )
            raise HTTPException(
                status_code=503,
                detail="llama-server is not installed. Install the llama.cpp core from Settings → Updates & Core Sync, or switch Inference Mode to Emulated.",
            )
        model = Path(runtime.model or "")
        if not runtime.model or not model.is_file():
            raise HTTPException(status_code=400, detail="Choose a .gguf model that exists on this host before starting.")
        from backend.models.shards import missing_parts_message

        missing = missing_parts_message(model)
        if missing:
            raise HTTPException(status_code=400, detail=missing)
        runtime.emulated = False
        # Stage 4c-5: pick reachable cluster workers (probes rpc-server; may raise on policy "fail").
        from backend.cluster.master import resolve_rpc_endpoints

        await resolve_rpc_endpoints(runtime)
        command = build_command(binary, runtime)
        from backend.inference_key import active_key

        api_key = active_key()
        label = runtime.name or runtime.id
        append_log("INFO", self.name, label, "exec " + " ".join(shlex.quote(part) for part in command))
        if api_key:
            append_log("INFO", self.name, label, "API key authentication is on for this instance (key hidden)")
        pinned = gpu_env(runtime)
        if pinned:
            append_log("INFO", self.name, label, f"GPU pinning: CUDA_VISIBLE_DEVICES={pinned['CUDA_VISIBLE_DEVICES']}")
        self._detached = False
        if await self._try_reattach(runtime, command, api_key):
            return runtime
        # Any stale, non-matching llama-server from a previous dashboard run is stopped first.
        await self._terminate(runtime.id)
        log_file = _log_path(runtime.id)
        try:
            log_start = log_file.stat().st_size
            runtime.log_start = log_start
        except OSError:
            log_start = 0
            runtime.log_start = 0
        runtime.load = None
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            out = open(log_file, "ab")
        except OSError:
            out = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                stdout=out if out is not None else asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.STDOUT,
                env=launch_env(runtime, binary, api_key),
                start_new_session=True,
            )
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not launch llama-server: {exc}") from exc
        finally:
            if out is not None:
                out.close()
        self._procs[runtime.id] = proc
        save_record(
            runtime.id,
            {
                "pid": proc.pid,
                "port": int(runtime.port),
                "host": "127.0.0.1",
                "model": str(runtime.model),
                "binary": str(binary),
                "command": command,
                "key_fp": _key_fingerprint(api_key),
                "log": str(log_file),
                "started_at": time.time(),
            },
        )
        if api_key:
            self._launch_keys[runtime.id] = api_key
        else:
            self._launch_keys.pop(runtime.id, None)
        self._readers[runtime.id] = asyncio.create_task(self._pump(runtime, proc, log_file))

        base = f"http://127.0.0.1:{int(runtime.port)}"
        tracker = _make_tracker(runtime, log_file, proc.pid, log_start)
        try:
            await self._wait_healthy(runtime, proc, base, tracker)
        except BaseException:
            if tracker is not None:
                try:
                    snap = tracker.snapshot()
                    snap.update({"stage": "failed", "stage_text": "Failed", "stalled": False})
                    runtime.load = snap
                except Exception:  # noqa: BLE001
                    runtime.load = None
            if not self._detached:
                await self._terminate(runtime.id)
            raise
        runtime.load = None
        runtime.status = "running"
        try:
            from backend.kv_cache import note_process_started

            note_process_started(runtime.id)
        except Exception:  # noqa: BLE001
            pass
        runtime.progress = 100
        runtime.status_text = _running_text(runtime)
        runtime.endpoint = f"{base}/v1"
        append_log("INFO", self.name, label, f"healthy on {base}")
        return runtime

    async def _start_basalt(self, runtime: ServerRuntime) -> ServerRuntime:
        from backend.inference_key import active_key
        from backend.runner import basalt
        from backend.runner.manager import append_log

        binary = basalt.preflight(runtime)
        runtime.emulated = False
        api_key = active_key()
        command = basalt.build_command(binary, runtime, api_key, bind_host(runtime))
        label = runtime.name or runtime.id
        append_log("INFO", "basalt", label, "exec " + " ".join(shlex.quote(part) for part in command))
        self._detached = False
        if await self._try_reattach(runtime, command, api_key):
            return runtime
        await self._terminate(runtime.id)
        log_file = _log_path(runtime.id)
        runtime.load = None
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            out = open(log_file, "ab")
        except OSError:
            out = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                stdout=out if out is not None else asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.STDOUT,
                env=basalt.env_for(binary, launch_env(runtime, binary, None)),
                start_new_session=True,
            )
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not launch Basalt: {exc}") from exc
        finally:
            if out is not None:
                out.close()
        self._procs[runtime.id] = proc
        save_record(runtime.id, {
            "pid": proc.pid, "port": int(runtime.port), "host": "127.0.0.1", "model": str(runtime.model),
            "binary": str(binary), "command": command, "key_fp": _key_fingerprint(api_key),
            "log": str(log_file), "started_at": time.time(), "engine": "basalt",
        })
        if api_key:
            self._launch_keys[runtime.id] = api_key
        else:
            self._launch_keys.pop(runtime.id, None)
        self._readers[runtime.id] = asyncio.create_task(self._pump(runtime, proc, log_file))
        base = f"http://127.0.0.1:{int(runtime.port)}"
        try:
            await self._wait_healthy(runtime, proc, base, None)
        except BaseException:
            if not self._detached:
                await self._terminate(runtime.id)
            raise
        runtime.status = "running"
        try:
            from backend.kv_cache import note_process_started

            note_process_started(runtime.id)
        except Exception:  # noqa: BLE001
            pass
        runtime.progress = 100
        runtime.status_text = _running_text(runtime)
        runtime.endpoint = f"{base}/v1"
        append_log("INFO", "basalt", label, f"healthy on {base}")
        return runtime

    async def _start_engine(self, runtime: ServerRuntime, engine: str) -> ServerRuntime:
        from backend.inference_key import active_key
        from backend.runner.engines.registry import adapter_for
        from backend.runner.manager import append_log

        adapter = adapter_for(engine)
        binary = adapter.preflight(runtime)
        runtime.emulated = False
        api_key = active_key()
        # QEngine has no key check: always loopback. Other engines follow LAN bind.
        bind = "127.0.0.1" if engine == "qengine" else bind_host(runtime)
        command = adapter.build_command(binary, runtime, api_key, bind)
        label = runtime.name or runtime.id
        append_log("INFO", engine, label, "exec " + " ".join(shlex.quote(part) for part in command))
        self._detached = False
        if await self._try_reattach(runtime, command, api_key):
            return runtime
        previous_tree = _previous_strata_tree(self, runtime.id, engine) if engine == "strata" else []
        await self._terminate(runtime.id)
        if engine == "strata":
            from backend.runner.strata import wait_for_gpu_release

            note = await wait_for_gpu_release(previous_tree)
            if note:
                append_log("WARN", engine, label, note)
        log_file = _log_path(runtime.id)
        runtime.load = None
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            out = open(log_file, "ab")
        except OSError:
            out = None
        env_base = launch_env(runtime, binary, None)
        env = adapter.env_for(binary, env_base, runtime)
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                stdout=out if out is not None else asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not launch {engine}: {exc}") from exc
        finally:
            if out is not None:
                out.close()
        self._procs[runtime.id] = proc
        save_record(runtime.id, {
            "pid": proc.pid, "port": int(runtime.port), "host": "127.0.0.1", "model": str(runtime.model),
            "binary": str(binary), "command": command, "key_fp": _key_fingerprint(api_key),
            "log": str(log_file), "started_at": time.time(), "engine": engine,
            "settings_fp": _settings_fp(runtime) if engine == "strata" else "",
        })
        if api_key:
            self._launch_keys[runtime.id] = api_key
        else:
            self._launch_keys.pop(runtime.id, None)
        self._readers[runtime.id] = asyncio.create_task(self._pump(runtime, proc, log_file))
        base = f"http://127.0.0.1:{int(runtime.port)}"
        try:
            await self._wait_healthy(runtime, proc, base, None)
        except BaseException:
            if not self._detached:
                await self._terminate(runtime.id)
            raise
        runtime.status = "running"
        try:
            from backend.kv_cache import note_process_started

            note_process_started(runtime.id)
        except Exception:  # noqa: BLE001
            pass
        runtime.progress = 100
        runtime.status_text = _running_text(runtime)
        if engine == "strata":
            warning = await asyncio.to_thread(_strata_single_gpu_warning, runtime, proc.pid)
            if warning:
                runtime.status_text = warning
                append_log("WARN", engine, label, warning)
        runtime.endpoint = f"{base}/v1"
        append_log("INFO", engine, label, f"healthy on {base}")
        return runtime

    async def _wait_healthy(self, runtime: ServerRuntime, proc: asyncio.subprocess.Process, base: str, tracker: Any = None) -> None:
        timeout = start_timeout()
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient(timeout=3.0) as client:
            while time.monotonic() < deadline:
                if proc.returncode is not None:
                    raise HTTPException(status_code=500, detail=_startup_exit_detail(runtime, proc.returncode))
                try:
                    response = await client.get(f"{base}/health")
                    if response.status_code == 200:
                        engine = str((runtime.config or {}).get("engine") or "llama.cpp")
                        if engine == "strata":
                            from backend.runner.strata import health_ok

                            if health_ok(response):
                                return
                        else:
                            return
                except httpx.HTTPError:
                    pass
                elapsed = timeout - (deadline - time.monotonic())
                runtime.progress = min(95, int(elapsed * 4))
                if tracker is not None:
                    await _apply_tracker(runtime, tracker)
                await asyncio.sleep(0.5)
        raise HTTPException(status_code=504, detail="llama-server did not become healthy in time.")

    async def _tail_log(self, runtime: ServerRuntime, path: Path, offset: int) -> int:
        """Forward any new lines of the llama-server log file to Live Server Logs."""
        from backend.runner.manager import append_log

        label = runtime.name or runtime.id

        def _read(off: int) -> tuple[bytes, int]:
            try:
                with open(path, "rb") as handle:
                    handle.seek(0, os.SEEK_END)
                    if handle.tell() < off:
                        off = 0
                    handle.seek(off)
                    chunk = handle.read(1 << 20)
                    return chunk, off + len(chunk)
            except OSError:
                return b"", off

        chunk, offset = await asyncio.to_thread(_read, offset)
        for raw in chunk.decode("utf-8", "replace").splitlines():
            line = raw.rstrip()
            if line:
                append_log(_log_level(line), self.name, label, line[:2000])
        return offset

    async def _pump(self, runtime: ServerRuntime, proc: asyncio.subprocess.Process, log_file: Path | None = None) -> None:
        from backend.runner.manager import append_log

        label = runtime.name or runtime.id
        offset = 0
        if log_file is not None:
            try:
                offset = log_file.stat().st_size
            except OSError:
                offset = 0
        while proc.returncode is None:
            if log_file is not None:
                offset = await self._tail_log(runtime, log_file, offset)
            try:
                await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=0.4)
            except asyncio.TimeoutError:
                pass
        if log_file is not None:
            await self._tail_log(runtime, log_file, offset)
        code = await proc.wait()
        if self._procs.get(runtime.id) is proc:
            self._procs.pop(runtime.id, None)
            clear_record(runtime.id)
            if runtime.status == "running":
                runtime.status = "error"
                runtime.error = f"llama-server exited unexpectedly (code {code})."
                runtime.status_text = runtime.error
                runtime.endpoint = ""
                append_log("ERROR", self.name, label, runtime.error)
                try:
                    from backend.runner.manager import handle_unexpected_exit

                    handle_unexpected_exit(runtime, code)
                except Exception as exc:  # noqa: BLE001
                    append_log("ERROR", "auto-restart", label, f"auto-restart hook failed: {exc}")

    # ---- re-attach support (v1.5.4e) -------------------------------------------------------
    def attached_pid(self, server_id: str) -> int | None:
        return self._attached.get(server_id)

    async def _health_status(self, base: str) -> int | None:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                return (await client.get(f"{base}/health")).status_code
        except httpx.HTTPError:
            return None

    async def _try_reattach(self, runtime: ServerRuntime, command: list[str], api_key: str | None) -> bool:
        """Adopt a still-running llama-server recorded by a previous dashboard process."""
        from backend.runner.manager import append_log

        record = load_records().get(runtime.id)
        if not record:
            return False
        pid = int(record.get("pid") or 0)
        label = runtime.name or runtime.id
        engine = str(record.get("engine") or (runtime.config or {}).get("engine") or "llama.cpp")
        if not pid_alive(pid) or not pid_matches_engine(pid, engine):
            clear_record(runtime.id)
            return False
        same = (
            record.get("command") == command
            and int(record.get("port") or 0) == int(runtime.port)
            and record.get("key_fp") == _key_fingerprint(api_key)
            and (engine != "strata" or record.get("settings_fp") == _settings_fp(runtime))
        )
        host = record.get("host") or "127.0.0.1"
        base = f"http://{host}:{int(runtime.port)}"
        status = await self._health_status(base) if same else None
        if not same or status not in (200, 503):
            reason = "settings changed" if not same else "not healthy"
            append_log("INFO", self.name, label, f"Not re-attaching to llama-server (PID {pid}): {reason}; replacing it")
            return False
        self._attached[runtime.id] = pid
        if api_key:
            self._launch_keys[runtime.id] = api_key
        else:
            self._launch_keys.pop(runtime.id, None)
        append_log("INFO", self.name, label, f"Re-attached to running llama-server (PID {pid}) on {base}")
        log_file = Path(record.get("log") or _log_path(runtime.id))
        try:
            offset = log_file.stat().st_size
        except OSError:
            offset = 0
        self._monitors[runtime.id] = asyncio.create_task(self._monitor(runtime, pid, log_file, offset))
        if status != 200:
            runtime.status_text = f"Loading {runtime.model_name or 'model'}…"
            deadline = time.monotonic() + start_timeout()
            while time.monotonic() < deadline:
                if not pid_alive(pid):
                    self._attached.pop(runtime.id, None)
                    clear_record(runtime.id)
                    raise HTTPException(status_code=500, detail="Re-attached llama-server exited during startup. See Live Server Logs.")
                if await self._health_status(base) == 200:
                    break
                await asyncio.sleep(0.5)
            else:
                raise HTTPException(status_code=500, detail="Re-attached llama-server did not become healthy in time.")
        runtime.status = "running"
        try:
            from backend.kv_cache import note_process_started

            note_process_started(runtime.id)
        except Exception:  # noqa: BLE001
            pass
        runtime.progress = 100
        runtime.status_text = _running_text(runtime)
        runtime.endpoint = f"{base}/v1"
        runtime.error = ""
        return True

    async def _monitor(self, runtime: ServerRuntime, pid: int, log_file: Path, offset: int) -> None:
        """PID/health watcher for a re-attached server (no Process handle to await)."""
        from backend.runner.manager import append_log

        label = runtime.name or runtime.id
        while self._attached.get(runtime.id) == pid and pid_alive(pid):
            offset = await self._tail_log(runtime, log_file, offset)
            await asyncio.sleep(_ATTACH_POLL)
        if self._attached.get(runtime.id) != pid:
            return  # stopped or detached deliberately
        await self._tail_log(runtime, log_file, offset)
        self._attached.pop(runtime.id, None)
        self._monitors.pop(runtime.id, None)
        clear_record(runtime.id)
        if runtime.status == "running":
            runtime.status = "error"
            runtime.error = "llama-server exited unexpectedly."
            runtime.status_text = runtime.error
            runtime.endpoint = ""
            append_log("ERROR", self.name, label, runtime.error)
            try:
                from backend.runner.manager import handle_unexpected_exit

                handle_unexpected_exit(runtime, None)
            except Exception as exc:  # noqa: BLE001
                append_log("ERROR", "auto-restart", label, f"auto-restart hook failed: {exc}")

    async def _terminate_pid(self, pid: int) -> None:
        if not _signal_pid(pid, signal.SIGTERM):
            return
        deadline = time.monotonic() + STOP_TIMEOUT
        while time.monotonic() < deadline and pid_alive(pid):
            await asyncio.sleep(0.1)
        if pid_alive(pid):
            _signal_pid(pid, signal.SIGKILL)
            for _ in range(50):
                if not pid_alive(pid):
                    break
                await asyncio.sleep(0.1)

    def detach_all(self) -> list[str]:
        """Dashboard shutdown: stop watching but leave every llama-server running."""
        ids = list(set(self._procs) | set(self._attached))
        self._detached = True
        for task in list(self._readers.values()) + list(self._monitors.values()):
            task.cancel()
        self._readers.clear()
        self._monitors.clear()
        self._attached.clear()
        self._procs.clear()
        return ids

    async def _terminate(self, server_id: str) -> None:
        proc = self._procs.pop(server_id, None)
        self._launch_keys.pop(server_id, None)
        pid = self._attached.pop(server_id, None)
        monitor = self._monitors.pop(server_id, None)
        if monitor:
            monitor.cancel()
        if pid is None and proc is None:
            # Stale record from a previous dashboard run (e.g. settings changed): stop that process.
            record = load_records().get(server_id)
            stale = int((record or {}).get("pid") or 0)
            engine = str((record or {}).get("engine") or "llama.cpp")
            if stale and pid_alive(stale) and pid_matches_engine(stale, engine):
                pid = stale
        clear_record(server_id)
        if pid is not None:
            await self._terminate_pid(pid)
            return
        if not proc or proc.returncode is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=STOP_TIMEOUT)
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
        reader = self._readers.pop(server_id, None)
        if reader:
            try:
                await asyncio.wait_for(reader, timeout=2)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
                reader.cancel()

    async def stop(self, runtime: ServerRuntime) -> ServerRuntime:
        engine = str((runtime.config or {}).get("engine") or "llama.cpp")
        previous_tree = _previous_strata_tree(self, runtime.id, engine) if engine == "strata" else []
        await self._terminate(runtime.id)
        if engine == "strata":
            from backend.runner.manager import append_log
            from backend.runner.strata import wait_for_gpu_release

            note = await wait_for_gpu_release(previous_tree)
            if note:
                append_log("WARN", engine, runtime.name or runtime.id, note)
        runtime.status = "stopped"
        runtime.progress = 0
        runtime.status_text = ""
        runtime.endpoint = ""
        runtime.error = ""
        return runtime

    async def stop_all(self) -> None:
        for server_id in list(set(self._procs) | set(self._attached)):
            await self._terminate(server_id)

    def openai_models(self, runtime: ServerRuntime) -> dict[str, Any]:
        try:
            response = httpx.get(f"{runtime.endpoint}/models", headers=self.upstream_headers(runtime), timeout=10.0)
            response.raise_for_status()
            return response.json()
        except Exception:  # noqa: BLE001
            return super().openai_models(runtime)

    def openai_chat(self, runtime: ServerRuntime, body: dict[str, Any]) -> dict[str, Any]:
        payload = dict(body or {})
        payload["stream"] = False
        try:
            from backend.second_slot import pin_main_sync

            payload = pin_main_sync(runtime, payload)
        except Exception:  # noqa: BLE001
            pass
        started = time.perf_counter()
        try:
            response = httpx.post(
                f"{runtime.endpoint}/chat/completions",
                json=payload,
                headers=self.upstream_headers(runtime),
                timeout=300.0,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach llama-server: {exc}") from exc
        if response.status_code >= 400:
            raise HTTPException(
                status_code=response.status_code,
                detail=forwarded_upstream_detail(runtime, response.status_code, response.text),
            )
        data = response.json()
        from backend import throughput

        throughput.record_from_response(runtime.id, data, time.perf_counter() - started)
        return data


_runner: LlamaServerRunner | None = None


def get_runner() -> LlamaServerRunner:
    global _runner
    if _runner is None:
        _runner = LlamaServerRunner()
    return _runner
