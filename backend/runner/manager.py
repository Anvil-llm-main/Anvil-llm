"""Server lifecycle API and runner selection.

This module stays when the dev emulator is removed. Wire a real llama-server
Runner in active_runner() and keep the /api/servers and /api/logs routes.
"""

from __future__ import annotations

import asyncio
import os
import time
from threading import Lock
from typing import Any

import re

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from backend.licensing import feature_allowed
from backend.runner.base import (
    KNOWN_CAPABILITIES,
    Runner,
    ServerRuntime,
    canonical_capability,
    normalize_enabled_capabilities,
)

router = APIRouter(tags=["servers"])

_LOCK = Lock()
_RUNTIMES: dict[str, ServerRuntime] = {}
_LOGS: list[dict[str, Any]] = []
_LOG_LIMIT = 500
_TASKS: dict[str, asyncio.Task] = {}
TENSOR_SPLIT_RE = re.compile(r"^\d{1,4}(\.\d{1,4})?(,\d{1,4}(\.\d{1,4})?){0,15}$")
GPU_LIST_RE = re.compile(r"^\d{1,2}(,\d{1,2}){0,15}$")
ROPE_SCALING_TYPES = {"none", "linear", "yarn"}
_FAILOVER_EVENTS: list[dict[str, Any]] = []


class ServerStartBody(BaseModel):
    id: str | None = None
    name: str = ""
    port: int = Field(default=1234, ge=1, le=65535)
    model: str = ""
    model_name: str = ""
    standby_model: str = ""
    standby_model_name: str = ""
    context: int = Field(default=2048, ge=1)
    layers: int = Field(default=0, ge=0)
    threads: int = Field(default=0, ge=0, le=256)
    # v1.6.2k: micro-batch size (llama-server -ub / --ubatch-size). 0 = flag omitted (llama default, 512).
    ubatch_size: int = Field(default=0, ge=0, le=65536)
    temperature: float = 0.7
    gpu_assignment: str = "auto"
    extra_flags: str = ""
    power_limit_enabled: bool = False
    power_limit: int = 0
    detected_capabilities: list[str] = Field(default_factory=list)
    enabled_capabilities: dict[str, bool] = Field(default_factory=dict)
    lan_bind: bool = False
    # v1.5.1: "auto" pairs a matching mmproj in the model's folder, "none" disables, or a path.
    mmproj: str = "auto"
    # v1.5.1: False passes --reasoning-budget 0 (Qwen 3 / Gemma 4 / R1 style models).
    thinking: bool = True
    # v1.8.0c: -1 (unlimited) omits --reasoning-budget. 1..131072 passes --reasoning-budget N when thinking is on.
    thinking_budget: int = -1
    # v1.5.3a (Pro): multi-GPU pinning + tensor split, standby / fallback auto-failover.
    main_gpu: int = Field(default=-1, ge=-1, le=63)
    tensor_split: str = Field(default="", max_length=128)
    failover: bool = False
    fallback_server_id: str = Field(default="", max_length=80)
    # v1.5.5: dedicated Parallel Slots + RoPE / YaRN context-extension settings (0/"" = model default).
    parallel: int = Field(default=0, ge=0, le=64)
    rope_scaling: str = Field(default="", max_length=10)
    rope_scale: float = Field(default=0.0, ge=0.0, le=64.0)
    yarn_orig_ctx: int = Field(default=0, ge=0, le=1_048_576)
    rope_freq_base: float = Field(default=0.0, ge=0.0, le=1e10)
    # v1.5.6: MoE options (llama.cpp --cpu-moe / --n-cpu-moe / --moe-cache-mib / --moe-cache-cpu-share).
    cpu_moe: bool = False
    n_cpu_moe: int = Field(default=0, ge=0, le=4096)
    moe_cache_mib: int = Field(default=0, ge=0, le=1_048_576)
    moe_cache_cpu_share: float = Field(default=-1.0, ge=-1.0, le=1.0)
    # Stage 4c-5 (Pro: cluster_control): split the model across cluster workers with
    # llama.cpp RPC. "skip" leaves unreachable workers out; "fail" refuses to start.
    rpc_workers: list[str] = Field(default_factory=list, max_length=32)
    rpc_policy: str = Field(default="skip", max_length=8)
    rpc_auto_rejoin: bool = False
    # v1.8.0a: don't use this machine's GPUs; offload only onto the selected RPC workers.
    rpc_worker_only: bool = False
    # v1.5.9m: Flash Attention. "auto" omits the flag so existing servers keep current behaviour.
    flash_attn: str = Field(default="auto", max_length=8)
    # v1.5.10i: chat template. "builtin" omits the flag (template from the GGUF), a llama.cpp
    # built-in name, or "file:<name>" for an uploaded template.
    chat_template: str = Field(default="builtin", max_length=160)
    # v1.5.10i: template thinking via --chat-template-kwargs {"enable_thinking": ...}. auto = no flag.
    chat_template_thinking: str = Field(default="auto", max_length=8)
    # v1.6.1 (LDP-88): op offload. "auto" passes --no-op-offload when the model is split over RPC
    # with some weights left on the CPU (prompt processing over the LAN was ~60x slower), "on"
    # keeps llama.cpp's default, "off" always passes --no-op-offload.
    op_offload: str = Field(default="auto", max_length=8)
    # v1.6.1: tensor overrides (-ot / --override-tensor PATTERN=BUFFER,...), e.g. "exps=CPU".
    override_tensor: str = Field(default="", max_length=512)
    # v1.6.1: n-gram lookup speculative decoding (--spec-type ngram-cache + -lcd FILE) and where
    # the lookup cache files live (empty = <data>/ngram-cache).
    ngram_lookup: bool = False
    ngram_cache_dir: str = Field(default="", max_length=4096)
    # v1.6.1: inference engine for this server: "llama.cpp" (default) or "basalt".
    engine: str = Field(default="llama.cpp", max_length=16)
    strata_vision: str = Field(default="off", max_length=8)
    strata_vram_reserve_by_gpu: dict[str, int] = Field(default_factory=dict)
    strata_kv: str = Field(default="int8", max_length=12)
    strata_layer_split: str = Field(default="", max_length=64)
    strata_vram_reserve_mib: int = Field(default=700, ge=0, le=65536)
    strata_vram_reserve_later_mib: int = Field(default=700, ge=0, le=65536)
    strata_spec: str = Field(default="mtp", max_length=24)
    strata_tp: str = Field(default="1", max_length=8)
    qengine_max_seqs: int = Field(default=4, ge=1, le=64)
    qengine_kv_bits: int = Field(default=8, ge=4, le=8)
    qengine_small_vram: str = Field(default="auto", max_length=8)
    qengine_metrics_port: int = Field(default=0, ge=0, le=65535)
    # v1.5.5: diffusion (stable-diffusion.cpp) servers live in the same Servers list.
    kind: str = Field(default="llama", max_length=12)
    sd_steps: int = Field(default=20, ge=1, le=150)
    sd_cfg_scale: float = Field(default=7.0, ge=0.0, le=30.0)
    sd_width: int = Field(default=512, ge=64, le=3840)
    sd_height: int = Field(default=512, ge=64, le=3840)
    sd_sampler: str = Field(default="", max_length=20)
    sd_negative_prompt: str = Field(default="", max_length=2000)
    sd_seed: int = Field(default=-1, ge=-1, le=2**32)
    sd_model_mode: str = Field(default="auto", max_length=10)
    sd_vae: str = Field(default="", max_length=4096)
    sd_clip_l: str = Field(default="", max_length=4096)
    sd_clip_g: str = Field(default="", max_length=4096)
    sd_t5xxl: str = Field(default="", max_length=4096)
    sd_llm: str = Field(default="", max_length=4096)
    # v1.6.1 (LDP-107): LoRA folder (--lora-model-dir; empty = <models>/loras) and CLIP skip
    # (0 = model default, 2 for Pony / most anime SDXL models).
    sd_lora_dir: str = Field(default="", max_length=4096)
    sd_clip_skip: int = Field(default=0, ge=0, le=12)
    # v1.6.2m: KV cache quant, speculative decoding, cache reuse, engine device, idle unload.
    cache_type_k_q8: bool = False
    cache_type_v_q8: bool = False
    spec_type: str = Field(default="none", max_length=24)
    spec_draft_model: str = Field(default="", max_length=4096)
    spec_draft_n_max: int = Field(default=3, ge=0, le=16)
    spec_draft_gpu_layers: int = Field(default=0, ge=0, le=999)
    cache_reuse: int = Field(default=0, ge=0, le=1_048_576)
    llama_device: str = Field(default="auto", max_length=80)
    idle_minutes: int = Field(default=0, ge=0, le=10080)
    follow_autotune: bool = True
    # v1.9.3: reserved second slot for plugin quick replies (llama.cpp chat servers).
    second_slot: bool = False
    second_slot_size: int = Field(default=2048, ge=1024, le=6144)


    @field_validator("op_offload")
    @classmethod
    def _check_op_offload(cls, value: str) -> str:
        text = str(value or "auto").strip().lower()
        if text not in {"auto", "on", "off"}:
            raise ValueError("op_offload must be auto, on or off.")
        return text

    @field_validator("override_tensor")
    @classmethod
    def _check_override_tensor(cls, value: str) -> str:
        text = str(value or "").strip()
        if text and not re.fullmatch(r"[^\s=,]+=[A-Za-z0-9_]+(?:,[^\s=,]+=[A-Za-z0-9_]+)*", text):
            raise ValueError("Tensor overrides look like PATTERN=BUFFER, for example exps=CPU (comma separated, no spaces).")
        return text

    @field_validator("engine")
    @classmethod
    def _check_engine(cls, value: str) -> str:
        text = str(value or "llama.cpp").strip().lower()
        if text in {"", "llama", "llama.cpp", "llamacpp"}:
            return "llama.cpp"
        if text in {"basalt", "strata", "qengine"}:
            return text
        raise ValueError("engine must be llama.cpp, basalt, strata or qengine.")

    @field_validator("flash_attn")
    @classmethod
    def _check_flash_attn(cls, value: str) -> str:
        text = str(value or "auto").strip().lower()
        if text in {"", "auto", "default"}:
            return "auto"
        if text in {"on", "1", "true", "yes"}:
            return "on"
        if text in {"off", "0", "false", "no"}:
            return "off"
        raise ValueError("flash_attn must be auto, on or off.")

    @field_validator("chat_template")
    @classmethod
    def _check_chat_template(cls, value: str) -> str:
        from backend.chat_templates import normalize_chat_template

        return normalize_chat_template(value)

    @field_validator("chat_template_thinking")
    @classmethod
    def _check_chat_template_thinking(cls, value: str) -> str:
        from backend.chat_templates import normalize_thinking

        return normalize_thinking(value)

    @field_validator("thinking_budget", mode="before")
    @classmethod
    def _check_thinking_budget(cls, value: Any) -> int:
        if value is None or value == "":
            return -1
        if isinstance(value, bool):
            raise ValueError("thinking_budget must be -1 (unlimited) or an integer from 1 to 131072.")
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise ValueError("thinking_budget must be -1 (unlimited) or an integer from 1 to 131072.") from None
        if number == -1 or 1 <= number <= 131072:
            return number
        raise ValueError("thinking_budget must be -1 (unlimited) or an integer from 1 to 131072.")

    @field_validator("second_slot_size", mode="before")
    @classmethod
    def _check_second_slot_size(cls, value: Any) -> int:
        from backend.second_slot import clamp_size

        return clamp_size(value if value not in (None, "") else 2048)

    @field_validator("spec_type")
    @classmethod
    def _check_spec_type(cls, value: str) -> str:
        text = str(value or "none").strip().lower()
        allowed = {"none", "draft-mtp", "draft-simple", "ngram-simple", "ngram-map-k", "ngram-map-k4", "ngram-mod", "ngram-cache"}
        if text not in allowed:
            raise ValueError("spec_type is not a supported speculative decoding type.")
        return text

    @field_validator("strata_tp")
    @classmethod
    def _check_strata_tp(cls, value: str) -> str:
        text = str(value or "1").strip().lower()
        if text in {"off", "0", "1"}:
            return "1"
        if text in {"auto", "2"}:
            return text
        raise ValueError("strata_tp must be 1 (off), auto, or 2.")

    @field_validator("llama_device")
    @classmethod
    def _check_llama_device(cls, value: str) -> str:
        text = str(value or "auto").strip().lower()
        if text in {"auto", "cpu", "gpu", "cuda", "vulkan", "rocm"}:
            return text
        if text.startswith("test-") and all(ch.isalnum() or ch in "._-" for ch in text) and 6 <= len(text) <= 80:
            return text
        raise ValueError("llama_device must be auto, cpu, gpu, or a test-* llama.cpp build.")

    @field_validator("kind")
    @classmethod
    def _check_kind(cls, value: str) -> str:
        text = str(value or "llama").strip().lower()
        if text in {"", "llm", "llama", "llama-server"}:
            return "llama"
        if text in {"diffusion", "image", "sd"}:
            return "diffusion"
        raise ValueError("kind must be llama or diffusion.")

    @field_validator("rpc_workers")
    @classmethod
    def _check_rpc_workers(cls, value: list[str]) -> list[str]:
        out: list[str] = []
        for item in value or []:
            text = str(item or "").strip()
            if not re.fullmatch(r"[A-Za-z0-9_.\-]{1,40}", text):
                raise ValueError("Invalid cluster worker id.")
            if text not in out:
                out.append(text)
        return out

    @field_validator("rpc_policy")
    @classmethod
    def _check_rpc_policy(cls, value: str) -> str:
        text = str(value or "skip").strip().lower()
        if text not in {"skip", "fail"}:
            raise ValueError("rpc_policy must be skip or fail.")
        return text

    @field_validator("sd_sampler")
    @classmethod
    def _check_sampler(cls, value: str) -> str:
        from backend.runner.diffusion import SAMPLERS

        text = str(value or "").strip().lower()
        if text in {"", "default", "auto"}:
            return ""
        if text not in SAMPLERS:
            raise ValueError(f"sd_sampler must be one of: {', '.join(SAMPLERS)}.")
        return text

    @field_validator("sd_model_mode")
    @classmethod
    def _check_model_mode(cls, value: str) -> str:
        from backend.runner.diffusion import MODEL_MODES

        text = str(value or "auto").strip().lower()
        return text if text in MODEL_MODES else "auto"

    @field_validator("sd_width", "sd_height")
    @classmethod
    def _round_size(cls, value: int) -> int:
        return max(64, (int(value) // 64) * 64)

    @field_validator("rope_scaling")
    @classmethod
    def _check_rope_scaling(cls, value: str) -> str:
        text = str(value or "").strip().lower()
        if text in {"", "default", "auto"}:
            return ""
        if text not in ROPE_SCALING_TYPES:
            raise ValueError("rope_scaling must be none, linear or yarn.")
        return text

    @field_validator("tensor_split")
    @classmethod
    def _check_tensor_split(cls, value: str) -> str:
        text = str(value or "").strip().replace(" ", "")
        if text and not TENSOR_SPLIT_RE.match(text):
            raise ValueError("tensor_split must be comma-separated numbers, e.g. 3,1 or 0.6,0.4 (max 16 GPUs).")
        return text

    @field_validator("gpu_assignment")
    @classmethod
    def _check_gpu_assignment(cls, value: str) -> str:
        text = str(value or "auto").strip().lower().replace(" ", "")
        if text in {"", "auto", "split", "all"}:
            return text or "auto"
        # Lenient: older saved payloads with unexpected values fall back to auto.
        return text if GPU_LIST_RE.match(text) else "auto"

    @field_validator("fallback_server_id")
    @classmethod
    def _check_fallback(cls, value: str) -> str:
        text = str(value or "").strip()
        if text and not re.fullmatch(r"[A-Za-z0-9_.\-]{1,80}", text):
            raise ValueError("Invalid fallback server id.")
        return text


class NullRunner(Runner):
    """Placeholder until a real llama-server runner is connected."""

    name = "none"

    async def start(self, runtime: ServerRuntime) -> ServerRuntime:
        raise HTTPException(
            status_code=503,
            detail=(
                "No inference runner is configured. Enable the Dev Emulator in Settings, "
                "or connect a llama-server runner."
            ),
        )

    async def stop(self, runtime: ServerRuntime) -> ServerRuntime:
        runtime.status = "stopped"
        runtime.progress = 0
        runtime.status_text = ""
        runtime.endpoint = ""
        runtime.error = ""
        return runtime

    def openai_chat(self, runtime: ServerRuntime, body: dict[str, Any]) -> dict[str, Any]:
        raise HTTPException(status_code=503, detail="No inference runner is configured.")


def active_runner() -> Runner:
    # --- DEV EMULATOR WIRING (remove with backend/runner/dev_emulator.py) ---
    try:
        from backend.runner import dev_emulator

        if dev_emulator.is_enabled():
            return dev_emulator.get_runner()
    except ImportError:
        pass
    # --- end DEV EMULATOR WIRING ---
    from backend.runner.llama import get_runner as llama_runner

    return llama_runner()


def runner_for(runtime: ServerRuntime) -> Runner:
    """Runner that owns an existing runtime, even if the mode changed since it started."""
    if getattr(runtime, "kind", "llama") == "diffusion":
        from backend.runner.diffusion import get_runner as diffusion_runner

        return diffusion_runner()
    if runtime.emulated:
        try:
            from backend.runner import dev_emulator

            return dev_emulator.get_runner()
        except ImportError:
            return NullRunner()
    from backend.runner.llama import get_runner as llama_runner

    return llama_runner()


def append_log(level: str, source: str, instance: str, message: str) -> dict[str, Any]:
    from backend.inference_key import redact as redact_inference_key
    from backend.status_key import redact as redact_status_key

    message = redact_status_key(redact_inference_key(str(message)))
    entry = {
        "id": f"log-{time.time_ns()}",
        "time": time.strftime("%H:%M:%S", time.localtime()),
        "ts": time.time(),
        "level": (level or "INFO").upper(),
        "source": source or "system",
        "instance": instance or "all",
        "msg": message,
    }
    with _LOCK:
        _LOGS.append(entry)
        if len(_LOGS) > _LOG_LIMIT:
            del _LOGS[: len(_LOGS) - _LOG_LIMIT]
    return entry


def list_logs() -> list[dict[str, Any]]:
    with _LOCK:
        return list(_LOGS)


def list_runtimes() -> list[dict[str, Any]]:
    with _LOCK:
        rows = [item.public() for item in _RUNTIMES.values()]
    try:
        from backend.models.scanner import effective_capabilities
    except Exception:  # noqa: BLE001
        return rows
    for row in rows:
        try:
            caps = effective_capabilities(str(row.get("model") or ""))
        except Exception:  # noqa: BLE001
            continue
        if caps:
            row["detected_capabilities"] = caps
    return rows


def get_runtime(server_id: str) -> ServerRuntime | None:
    with _LOCK:
        return _RUNTIMES.get(server_id)


def upsert_runtime(body: ServerStartBody, server_id: str) -> ServerRuntime:
    with _LOCK:
        current = _RUNTIMES.get(server_id) or ServerRuntime(id=server_id)
        current.name = body.name or current.name or server_id
        current.port = body.port
        current.model = body.model
        current.model_name = body.model_name or _model_label(body.model)
        current.standby_model = body.standby_model
        current.standby_model_name = body.standby_model_name or _model_label(body.standby_model)
        current.context = body.context
        current.layers = body.layers
        current.temperature = body.temperature
        current.gpu_assignment = body.gpu_assignment
        current.extra_flags = body.extra_flags
        current.detected_capabilities = [
            canonical_capability(name)
            for name in (body.detected_capabilities or [])
            if canonical_capability(name) in KNOWN_CAPABILITIES
        ]
        current.enabled_capabilities = normalize_enabled_capabilities(
            current.detected_capabilities,
            body.enabled_capabilities or current.enabled_capabilities,
        )
        current.config = body.model_dump()
        current.lan_bind = bool(body.lan_bind)
        current.mmproj = str(body.mmproj or "auto")
        current.thinking = bool(body.thinking)
        current.thinking_budget = int(body.thinking_budget)
        current.kind = body.kind or "llama"
        current.rpc_worker_only = bool(body.rpc_worker_only)
        _RUNTIMES[server_id] = current
        return current


def running_servers(*, include_diffusion: bool = False) -> list[ServerRuntime]:
    """Running/loading llama-server instances (diffusion servers only when asked)."""
    with _LOCK:
        return [
            item
            for item in _RUNTIMES.values()
            if item.status in {"running", "loading"} and (include_diffusion or item.kind != "diffusion")
        ]


def diffusion_servers(*, running_only: bool = True) -> list[ServerRuntime]:
    """v1.5.5: diffusion (image) servers, in Servers-list order of creation."""
    with _LOCK:
        return [
            item
            for item in _RUNTIMES.values()
            if item.kind == "diffusion" and (not running_only or item.status == "running")
        ]


def _model_label(model: str) -> str:
    if not model:
        return "model"
    name = model.replace("\\", "/").rstrip("/").split("/")[-1]
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    return name or "model"


def _enforce_license(server_id: str) -> None:
    if feature_allowed("multi_server"):
        return
    for item in running_servers():
        if item.id != server_id:
            raise HTTPException(
                status_code=403,
                detail="Multiple servers are a Pro feature. Stop the running server or switch to Pro.",
            )


def _host_gpu_count() -> int:
    try:
        from backend.system import list_gpus

        data = list_gpus() or {}
        return int(data.get("count") or len(data.get("gpus") or []))
    except Exception:  # noqa: BLE001
        return 0


def apply_free_limits(body: ServerStartBody, server_id: str = "") -> ServerStartBody:
    """v1.6.0 (LDP-87): enforce the Pro-only server options on the server, not just in the UI.

    On Free the Pro-only fields are dropped (logged, never an error) so a saved Pro configuration
    still starts as a Free server after a licence ends: standby model, auto-failover, multi-GPU
    pinning / tensor split / main GPU. Cluster (RPC) workers are refused by the cluster gate.
    """
    changes: dict[str, Any] = {}
    notes: list[str] = []
    if not feature_allowed("standby_models") and (body.standby_model or body.standby_model_name):
        changes.update(standby_model="", standby_model_name="")
        notes.append("standby model")
    if not feature_allowed("failover") and (body.failover or body.fallback_server_id):
        changes.update(failover=False, fallback_server_id="")
        notes.append("auto-failover")
    if not feature_allowed("multi_gpu"):
        if body.tensor_split:
            changes["tensor_split"] = ""
            notes.append("tensor split")
        if body.main_gpu >= 0:
            changes["main_gpu"] = -1
            notes.append("main GPU")
        assignment = str(body.gpu_assignment or "auto")
        if _host_gpu_count() > 1:
            from backend.config import get_app_settings_light

            try:
                primary = str(int(get_app_settings_light().get("primary_gpu_index", 0) or 0))
            except Exception:  # noqa: BLE001
                primary = "0"
            if assignment != primary:
                changes["gpu_assignment"] = primary
                if assignment not in {"", "auto"}:
                    notes.append("GPU assignment")
    if not changes:
        return body
    if notes:
        append_log("INFO", "licence", body.name or server_id or "server",
                   f"Free tier: ignoring Pro-only setting(s): {', '.join(notes)}")
    return body.model_copy(update=changes)


FREE_INSTANCE_LIMIT = 1


def enforce_instance_limit(server_id: str, card: dict[str, Any]) -> None:
    """v1.6.0 (LDP-87): 'Unlimited saved instances' is Pro. Free keeps one saved LLM server.

    Existing cards can always be edited (nothing is taken away when a licence ends); only adding
    a new LLM server card beyond the Free allowance is refused. Image (diffusion) cards are not counted.
    """
    if feature_allowed("unlimited_instances"):
        return
    if str(card.get("kind") or "llama") == "diffusion":
        return
    from backend import servers_store

    configs = servers_store.list_configs()
    if any(item["id"] == server_id for item in configs):
        return
    llm = [item for item in configs if str((item.get("card") or {}).get("kind") or "llama") != "diffusion"]
    if len(llm) >= FREE_INSTANCE_LIMIT:
        raise HTTPException(status_code=403, detail="More than one saved server is a Pro feature (Unlimited saved instances).")


def _enforce_unique_port(server_id: str, port: int) -> None:
    """v1.5.3a: every concurrent instance needs its own port."""
    for item in running_servers():
        if item.id != server_id and int(item.port) == int(port):
            raise HTTPException(
                status_code=409,
                detail=f"Port {port} is already used by {item.name or item.id}. Pick another port (next free: {next_free_port()}).",
            )


def _port_bindable(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def next_free_port(start: int = 1234, *, probe: bool = True) -> int:
    """Lowest port >= start not used by a configured/running instance (and bindable on this host)."""
    used = {int(item.port) for item in list(_RUNTIMES.values())}
    try:
        from backend import servers_store

        used |= {int(item["port"]) for item in servers_store.list_configs()}
    except Exception:  # noqa: BLE001
        pass
    port = max(1, int(start))
    while port <= 65535:
        if port not in used and (not probe or _port_bindable(port)):
            return port
        port += 1
    raise HTTPException(status_code=503, detail="No free port is available.")


def _http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


# --- v1.5.0: SQLite persistence, auto-restore, crash auto-restart ---------------------------
_RESTART_STATE: dict[str, dict[str, Any]] = {}
_RESTART_TASKS: dict[str, asyncio.Task] = {}
TENSOR_SPLIT_RE = re.compile(r"^\d{1,4}(\.\d{1,4})?(,\d{1,4}(\.\d{1,4})?){0,15}$")
GPU_LIST_RE = re.compile(r"^\d{1,2}(,\d{1,2}){0,15}$")
_FAILOVER_EVENTS: list[dict[str, Any]] = []


def _restart_backoff() -> list[float]:
    raw = os.environ.get("LLM_DASH_RESTART_BACKOFF", "3,6,10")
    try:
        values = [max(0.0, float(part)) for part in raw.split(",") if part.strip()]
    except ValueError:
        values = []
    return values or [3.0, 6.0, 10.0]


def _restart_reset_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("LLM_DASH_RESTART_RESET_SECONDS", "300")))
    except ValueError:
        return 300.0


def _persist_start(server_id: str, body: ServerStartBody) -> None:
    try:
        from backend import servers_store

        servers_store.record_start(server_id, body.model_dump())
    except Exception as exc:  # noqa: BLE001
        append_log("WARN", "persistence", server_id, f"could not record desired state: {exc}")


def _persist_stop(server_id: str) -> None:
    try:
        from backend import servers_store

        servers_store.set_desired_running(server_id, False)
    except Exception as exc:  # noqa: BLE001
        append_log("WARN", "persistence", server_id, f"could not record desired state: {exc}")


def _delete_persisted(server_id: str) -> None:
    try:
        from backend import servers_store

        servers_store.delete_config(server_id)
    except Exception:  # noqa: BLE001
        pass


def _reset_restarts(server_id: str) -> None:
    state = _RESTART_STATE.setdefault(server_id, {})
    state["count"] = 0
    runtime = get_runtime(server_id)
    if runtime:
        runtime.restart_count = 0


def _mark_healthy_start(server_id: str) -> None:
    _RESTART_STATE.setdefault(server_id, {"count": 0})["started_at"] = time.monotonic()


def _cancel_restart(server_id: str) -> None:
    task = _RESTART_TASKS.pop(server_id, None)
    if task and not task.done() and task is not asyncio.current_task():
        task.cancel()


def restart_policy() -> tuple[bool, int]:
    from backend.config import get_app_settings_light

    settings = get_app_settings_light()
    return bool(settings["auto_restart_enabled"]), int(settings["max_auto_restarts"])


def handle_unexpected_exit(runtime: ServerRuntime, code: int | None) -> None:
    """Called by a runner when its process exits without the user stopping it."""
    sid = runtime.id
    label = runtime.name or sid
    if runtime.status in {"stopped", "stopping", "unloaded"}:
        return
    try:
        from backend.kv_cache import clear_server

        clear_server(sid)
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend.cluster.master import cluster_handle_crash

        if cluster_handle_crash(runtime, runtime.error or f"llama-server exited unexpectedly (code {code})"):
            return
    except Exception:  # noqa: BLE001
        pass
    enabled, max_restarts = restart_policy()
    state = _RESTART_STATE.setdefault(sid, {"count": 0})
    started = state.get("started_at")
    if started is not None and time.monotonic() - started >= _restart_reset_seconds() and state.get("count"):
        append_log("INFO", "auto-restart", label, "server had been healthy for a while; restart counter reset")
        state["count"] = 0
    if not enabled:
        append_log("WARN", "auto-restart", label, "auto-restart is off; leaving server in error state")
        schedule_failover(runtime, runtime.error or f"exit code {code}")
        return
    if state.get("count", 0) >= max_restarts:
        runtime.status = "error"
        runtime.error = f"llama-server crashed and auto-restart gave up after {max_restarts} attempt(s) (last exit code {code})."
        runtime.status_text = runtime.error
        append_log("ERROR", "auto-restart", label, runtime.error)
        schedule_failover(runtime, runtime.error)
        return
    state["count"] = state.get("count", 0) + 1
    attempt = state["count"]
    runtime.restart_count = attempt
    backoff = _restart_backoff()
    delay = backoff[min(attempt - 1, len(backoff) - 1)]
    append_log("WARN", "auto-restart", label, f"llama-server exited unexpectedly (code {code}); auto-restart attempt {attempt}/{max_restarts} in {delay:g}s")
    runtime.status_text = f"Crashed — auto-restart {attempt}/{max_restarts} in {delay:g}s"

    async def _later() -> None:
        try:
            await asyncio.sleep(delay)
            current = get_runtime(sid)
            if current is not runtime or runtime.status != "error":
                return
            runner = runner_for(runtime)
            runtime.status = "loading"
            runtime.progress = 0
            runtime.error = ""
            runtime.status_text = f"Auto-restarting ({attempt}/{max_restarts})…"
            append_log("INFO", "auto-restart", label, f"restarting {runtime.model_name or runtime.model} (attempt {attempt}/{max_restarts})")
            try:
                await runner.start(runtime)
                _mark_healthy_start(sid)
                append_log("INFO", "auto-restart", label, f"restart attempt {attempt} succeeded")
            except Exception as exc:  # noqa: BLE001
                detail = getattr(exc, "detail", None) or str(exc)
                runtime.status = "error"
                runtime.error = str(detail)
                runtime.status_text = runtime.error
                append_log("ERROR", "auto-restart", label, f"restart attempt {attempt} failed: {detail}")
                handle_unexpected_exit(runtime, None)
        except asyncio.CancelledError:
            return
        finally:
            if _RESTART_TASKS.get(sid) is asyncio.current_task():
                _RESTART_TASKS.pop(sid, None)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    _RESTART_TASKS[sid] = loop.create_task(_later())


def failover_events() -> list[dict[str, Any]]:
    return list(reversed(_FAILOVER_EVENTS))


def schedule_failover(runtime: ServerRuntime, reason: str) -> bool:
    """v1.5.3a (Pro): primary failed to start or crashed past its retries -> standby takes over.

    Uses the instance's standby model (same port) or, when ``fallback_server_id`` is set, starts
    that saved instance instead. Runs at most once per failure (the standby itself never chains).
    """
    cfg = runtime.config or {}
    if not cfg.get("failover") or runtime.config.get("_failover_from"):
        return False
    if not feature_allowed("failover"):
        append_log("WARN", "failover", runtime.name or runtime.id, "auto-failover is a Pro feature; skipped")
        return False
    fallback_id = str(cfg.get("fallback_server_id") or "").strip()
    standby = str(runtime.standby_model or cfg.get("standby_model") or "").strip()
    if not fallback_id and not standby:
        append_log("WARN", "failover", runtime.name or runtime.id, "failover is on but no standby model or fallback instance is set")
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False

    async def _run() -> None:
        label = runtime.name or runtime.id
        event: dict[str, Any] = {"ts": time.time(), "server_id": runtime.id, "server": label, "reason": str(reason)[:300], "from_model": runtime.model_name}
        try:
            if fallback_id and fallback_id != runtime.id:
                from backend import servers_store

                saved = servers_store.get_config(fallback_id) or {}
                payload = dict(saved.get("start_payload") or {})
                if not payload:
                    raise HTTPException(status_code=404, detail=f"Fallback instance {fallback_id} has no saved start settings (start it once first).")
                payload["id"] = fallback_id
                payload["_failover_from"] = runtime.id
                body = ServerStartBody(**{k: v for k, v in payload.items() if k in ServerStartBody.model_fields})
                event.update(kind="instance", to_server=fallback_id, to_model=body.model_name)
                append_log("WARN", "failover", label, f"FAILOVER: primary failed ({reason}); starting fallback instance {saved.get('name') or fallback_id}")
                await start_server(fallback_id, body)
                fallback = get_runtime(fallback_id)
                if fallback:
                    fallback.config["_failover_from"] = runtime.id
            else:
                payload = dict(cfg)
                payload.update(
                    id=runtime.id,
                    model=standby,
                    model_name=runtime.standby_model_name or _model_label(standby),
                    standby_model=runtime.model,
                    standby_model_name=runtime.model_name,
                )
                detected, enabled = _capabilities_for_model(standby)
                payload["detected_capabilities"] = detected
                payload["enabled_capabilities"] = enabled
                body = ServerStartBody(**{k: v for k, v in payload.items() if k in ServerStartBody.model_fields})
                event.update(kind="standby", to_server=runtime.id, to_model=body.model_name)
                append_log("WARN", "failover", label, f"FAILOVER: primary {runtime.model_name} failed ({reason}); loading standby {body.model_name}")
                _cancel_restart(runtime.id)
                current = upsert_runtime(body, runtime.id)
                current.config["_failover_from"] = runtime.id
                current.status = "stopped"
                await start_server(runtime.id, body)
                current = get_runtime(runtime.id)
                if current:
                    current.config["_failover_from"] = runtime.id
            event["ok"] = True
        except Exception as exc:  # noqa: BLE001
            event.update(ok=False, error=str(getattr(exc, "detail", None) or exc)[:300])
            append_log("ERROR", "failover", label, f"failover failed: {event['error']}")
        _FAILOVER_EVENTS.append(event)
        del _FAILOVER_EVENTS[:-50]
        try:
            from backend import switching

            switching.record_event("failover", **{k: v for k, v in event.items() if k != "ts"})
            switching.fire_webhooks("failover", {k: v for k, v in event.items() if k != "ts"})
        except Exception:  # noqa: BLE001
            pass

    loop.create_task(_run())
    return True


_RESTORE_CAMEL = {
    "modelName": "model_name",
    "standbyModel": "standby_model",
    "standbyModelName": "standby_model_name",
    "gpuAssignment": "gpu_assignment",
    "extraFlags": "extra_flags",
    "powerLimitEnabled": "power_limit_enabled",
    "powerLimit": "power_limit",
    "detectedCapabilities": "detected_capabilities",
    "enabledCapabilities": "enabled_capabilities",
    "lanBind": "lan_bind",
    "thinkingBudget": "thinking_budget",
    "mainGpu": "main_gpu",
    "tensorSplit": "tensor_split",
    "fallbackServerId": "fallback_server_id",
    "ubatchSize": "ubatch_size",
    "parallelSlots": "parallel",
    "ropeScaling": "rope_scaling",
    "ropeScale": "rope_scale",
    "yarnOrigCtx": "yarn_orig_ctx",
    "ropeFreqBase": "rope_freq_base",
    "cpuMoe": "cpu_moe",
    "nCpuMoe": "n_cpu_moe",
    "moeCacheMib": "moe_cache_mib",
    "moeCacheCpuShare": "moe_cache_cpu_share",
    "rpcWorkers": "rpc_workers",
    "rpcPolicy": "rpc_policy",
    "rpcAutoRejoin": "rpc_auto_rejoin",
    "rpcWorkerOnly": "rpc_worker_only",
    "flashAttn": "flash_attn",
    "chatTemplate": "chat_template",
    "chatTemplateThinking": "chat_template_thinking",
    "opOffload": "op_offload",
    "overrideTensor": "override_tensor",
    "ngramLookup": "ngram_lookup",
    "ngramCacheDir": "ngram_cache_dir",
    "cacheTypeK": "cache_type_k_q8",
    "cacheTypeV": "cache_type_v_q8",
    "specType": "spec_type",
    "specDraft": "spec_draft_model",
    "specN": "spec_draft_n_max",
    "specLayers": "spec_draft_gpu_layers",
    "cacheReuse": "cache_reuse",
    "llamaDevice": "llama_device",
    "idleMinutes": "idle_minutes",
    "followAutotune": "follow_autotune",
    "secondSlot": "second_slot",
    "secondSlotSize": "second_slot_size",
}


def _restore_payload(item: dict[str, Any]) -> dict[str, Any]:
    """Rebuild a start payload from the saved start settings, card, and columns."""
    raw = dict(item.get("start_payload") or {})
    card = item.get("card") if isinstance(item.get("card"), dict) else {}
    payload: dict[str, Any] = {}
    for source in (card, raw):
        for key, value in source.items():
            mapped = _RESTORE_CAMEL.get(str(key), str(key))
            if mapped in ServerStartBody.model_fields and value is not None:
                payload[mapped] = value
    payload["id"] = item["id"]
    if not str(payload.get("name") or "").strip():
        payload["name"] = item.get("name") or item["id"]
    if not payload.get("port"):
        payload["port"] = item.get("port") or 1234
    if not str(payload.get("model") or "").strip():
        payload["model"] = item.get("model") or card.get("model") or ""
    if not str(payload.get("model_name") or "").strip() and payload.get("model"):
        payload["model_name"] = _model_label(str(payload["model"]))
    if payload.get("thinking_budget") in (0, "0"):
        payload["thinking_budget"] = -1
    if "detected_capabilities" in payload and not isinstance(payload.get("detected_capabilities"), list):
        payload.pop("detected_capabilities", None)
    if "enabled_capabilities" in payload and not isinstance(payload.get("enabled_capabilities"), dict):
        payload.pop("enabled_capabilities", None)
    if "rpc_workers" in payload and not isinstance(payload.get("rpc_workers"), list):
        payload.pop("rpc_workers", None)
    payload["llama_device"] = _migrate_llama_device(payload.get("llama_device"))
    return payload


def _migrate_llama_device(value: Any) -> str:
    """Pre-2.0 saved ``test`` as the test llama.cpp build. Map it to the matching test-* folder."""
    text = str(value or "auto").strip().lower()
    if text != "test":
        return text or "auto"
    try:
        from backend.updater.core import list_test_llama_builds

        builds = list_test_llama_builds()
    except Exception:  # noqa: BLE001
        builds = []
    for item in builds:
        if item.get("id") == "test-mmproj-vram-swap":
            return "test-mmproj-vram-swap"
    if len(builds) == 1:
        return str(builds[0].get("id") or "auto")
    return "auto"


def _restore_body(item: dict[str, Any]) -> ServerStartBody:
    payload = _restore_payload(item)
    fields = {k: v for k, v in payload.items() if k in ServerStartBody.model_fields}
    try:
        return ServerStartBody(**fields)
    except Exception as exc:
        raise ValueError(str(exc)) from exc


async def _wait_restore_status(server_id: str, timeout: float | None = None) -> str:
    if timeout is None:
        from backend.runner.llama import start_timeout

        timeout = start_timeout()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        runtime = get_runtime(server_id)
        status = str(getattr(runtime, "status", "") or "")
        if status in {"running", "error", "stopped"}:
            return status
        await asyncio.sleep(0.2)
    runtime = get_runtime(server_id)
    return str(getattr(runtime, "status", "") or "timeout")


async def auto_restore_servers() -> list[str]:
    """Start every server whose desired_running flag survived a reboot/restart."""
    from backend import servers_store
    from backend.config import get_app_settings_light

    try:
        from backend.licensing.store import licence_status

        licence_status()
    except Exception:  # noqa: BLE001
        pass

    handoff = take_restart_handoff()
    items = servers_store.desired_running()
    if not get_app_settings_light()["auto_restore_enabled"]:
        # v1.5.6: a dashboard restart (self-update / rollback) is not a reboot: servers that were
        # running a moment ago come straight back (llama-server re-attaches, diffusion servers
        # are marked Ready again) even with auto-restore off.
        items = [item for item in items if item["id"] in handoff]
        if not items:
            append_log("INFO", "auto-restore", "all", "auto-restore is off in Settings")
            return []
        append_log("INFO", "auto-restore", "all", f"restart hand-off: bringing back {len(items)} server(s) that were running before the restart")
    restored: list[str] = []
    skipped: list[str] = []
    primary = ""
    try:
        from backend.config import get_setting

        primary = (get_setting("primary_server_id", "") or "").strip()
    except Exception:  # noqa: BLE001
        primary = ""
    if primary:
        items = sorted(items, key=lambda item: 0 if item.get("id") == primary else 1)
    append_log("INFO", "auto-restore", "all", f"found {len(items)} server(s) with desired_running")
    try:
        return await _restore_desired_servers(items, restored, skipped)
    except Exception as exc:  # noqa: BLE001
        append_log("ERROR", "auto-restore", "all", f"auto-restore crashed: {exc}")
        return restored


async def _restore_desired_servers(items: list[dict[str, Any]], restored: list[str], skipped: list[str]) -> list[str]:
    for item in items:
        label = item.get("name") or item["id"]
        try:
            body = _restore_body(item)
        except Exception as exc:  # noqa: BLE001
            message = f"Saved start settings were not restored: {exc}"
            append_log("ERROR", "auto-restore", label, message)
            runtime = get_runtime(item["id"])
            if runtime is None:
                runtime = ServerRuntime(id=item["id"], name=label)
                with _LOCK:
                    _RUNTIMES[item["id"]] = runtime
            runtime.status = "error"
            runtime.error = message
            runtime.status_text = message
            skipped.append(label)
            continue
        started = False
        last_error = ""
        for attempt in (1, 2):
            try:
                append_log(
                    "INFO",
                    "auto-restore",
                    label,
                    f"restoring {body.model_name or body.model} on port {body.port}"
                    + ("" if attempt == 1 else " (retry)"),
                )
                await start_server(item["id"], body)
                status = await _wait_restore_status(item["id"])
                runtime = get_runtime(item["id"])
                if status == "running" or (status not in {"error", "stopped"} and runtime is not None):
                    restored.append(item["id"])
                    started = True
                    if status != "running":
                        append_log("WARN", "auto-restore", label, f"start accepted; still {status} after wait")
                    break
                last_error = str(getattr(runtime, "error", "") or status or "did not reach running")
                append_log("WARN", "auto-restore", label, f"not restored: {last_error}")
            except HTTPException as exc:
                last_error = str(exc.detail)
                append_log("WARN", "auto-restore", label, f"not restored: {exc.detail}")
                if exc.status_code == 403:
                    # v1.6.0: refused by the Free tier -> bring it back automatically when Pro returns.
                    try:
                        from backend.licensing.watch import note_suspended

                        note_suspended([item["id"]])
                    except Exception:  # noqa: BLE001
                        pass
                    if attempt == 1:
                        await asyncio.sleep(1.0)
                        try:
                            from backend.licensing.store import licence_status

                            licence_status()
                        except Exception:  # noqa: BLE001
                            pass
                        continue
                break
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                append_log("ERROR", "auto-restore", label, f"not restored: {exc}")
            if attempt == 1 and not started:
                await asyncio.sleep(0.5)
        if not started:
            skipped.append(label)
            if last_error:
                append_log("ERROR", "auto-restore", label, f"giving up after retry: {last_error}")
    if skipped:
        append_log("WARN", "auto-restore", "all", f"restored {len(restored)}/{len(items)}; skipped: {', '.join(skipped)}")
    else:
        append_log("INFO", "auto-restore", "all", f"restored {len(restored)}/{len(items)} server(s)")
    return restored


class ServerCardBody(BaseModel):
    card: dict[str, Any]
    position: int | None = None


class ServerOrderBody(BaseModel):
    ids: list[str] = Field(default_factory=list)


class ServerMigrateBody(BaseModel):
    cards: list[dict[str, Any]] = Field(default_factory=list)


def _adopt_runtimes() -> None:
    """Seed an empty store from servers this process already knows about."""
    from backend import servers_store

    if servers_store.count_configs():
        return
    for runtime in list(_RUNTIMES.values()):
        cfg = runtime.config or {}
        card = {
            "id": runtime.id,
            "name": runtime.name or runtime.id,
            "port": runtime.port,
            "model": runtime.model,
            "context": runtime.context,
            "layers": runtime.layers,
            "threads": cfg.get("threads") or 0,
            "temperature": runtime.temperature,
            "extraFlags": runtime.extra_flags,
            "lanBind": runtime.lan_bind,
            "standbyModel": runtime.standby_model,
            "enabledCapabilities": runtime.enabled_capabilities,
            "chatTemplate": cfg.get("chat_template") or "builtin",
            "chatTemplateThinking": cfg.get("chat_template_thinking") or "auto",
            "thinkingBudget": int(getattr(runtime, "thinking_budget", -1) if getattr(runtime, "thinking_budget", None) is not None else -1),
        }
        servers_store.upsert_card(card)
        if runtime.status in {"running", "loading"} and cfg:
            servers_store.record_start(runtime.id, cfg)


def _config_payload() -> dict:
    from backend import servers_store

    configs = servers_store.list_configs()
    runtimes = {item["id"]: item for item in list_runtimes()}
    for item in configs:
        item["runtime"] = runtimes.get(item["id"])
    return {
        "servers": configs,
        "revision": servers_store.revision(),
        "migrated": servers_store.migrated(),
    }


@router.get("/api/servers/config")
def read_server_configs() -> dict:
    _adopt_runtimes()
    return _config_payload()


@router.put("/api/servers/config/order")
def write_server_order(body: ServerOrderBody) -> dict:
    from backend import servers_store

    servers_store.set_order(body.ids)
    return _config_payload()


@router.post("/api/servers/config/migrate")
def migrate_server_configs(body: ServerMigrateBody) -> dict:
    """One-time import of a browser's localStorage cards. Backend wins for ids it already has."""
    from backend import servers_store

    imported: list[str] = []
    if not servers_store.migrated():
        existing = {item["id"]: item for item in servers_store.list_configs()}
        known = set(existing)
        for card in body.cards[:512]:
            sid = str((card or {}).get("id") or "").strip()
            if not sid:
                continue
            stub = bool(((existing.get(sid) or {}).get("card") or {}).get("autoCreated"))
            if sid in known and not stub:
                continue
            try:
                servers_store.upsert_card({k: v for k, v in card.items() if k != "autoCreated"})
                imported.append(sid)
                known.add(sid)
            except ValueError:
                continue
        servers_store.mark_migrated()
        if imported:
            append_log("INFO", "persistence", "all", f"imported {len(imported)} server card(s) from browser storage")
    return {**_config_payload(), "imported": imported}


@router.put("/api/servers/config/{server_id}")
def write_server_config(server_id: str, body: ServerCardBody) -> dict:
    from backend import servers_store

    card = dict(body.card)
    card["id"] = server_id
    enforce_instance_limit(server_id, card)
    try:
        saved = servers_store.upsert_card(card, position=body.position)
    except ValueError as exc:
        raise _http_error(400, str(exc)) from exc
    runtime = get_runtime(server_id)
    if runtime and runtime.status not in {"running", "loading"}:
        runtime.lan_bind = bool(saved.get("lan_bind"))
    return {"ok": True, "server": saved, "revision": servers_store.revision()}


@router.delete("/api/servers/config/{server_id}")
def delete_server_config(server_id: str) -> dict:
    from backend import servers_store

    removed = servers_store.delete_config(server_id)
    return {"ok": True, "removed": removed, "revision": servers_store.revision()}


@router.get("/api/servers/defaults")
def read_server_defaults() -> dict:
    from backend.runner.llama import cpu_safe_defaults, find_binary

    binary = find_binary()
    from backend.updater.core import list_test_llama_builds

    return {
        **cpu_safe_defaults(),
        "llama_server_installed": bool(binary),
        "llama_server_path": str(binary) if binary else None,
        "llama_test_builds": list_test_llama_builds(),
    }


@router.get("/api/servers/next-port")
def read_next_port(start: int = 1234) -> dict:
    return {"port": next_free_port(max(1, min(65535, int(start))))}


@router.get("/api/servers/failover-events")
def read_failover_events() -> dict:
    return {"events": failover_events()}


@router.get("/api/servers")
def read_servers() -> dict:
    runner = active_runner()
    return {
        "servers": list_runtimes(),
        "runner": runner.name,
        "mode": "emulated" if runner.name == "emulator" else "live",
        # --- DEV EMULATOR WIRING (remove with backend/runner/dev_emulator.py) ---
        "dev_emulator_enabled": runner.name == "emulator",
        # --- end DEV EMULATOR WIRING ---
    }


@router.get("/api/servers/stats")
def read_server_stats() -> dict:
    """v1.5.10b: live per-server tok/s, context and slot stats from llama-server /metrics and /slots."""
    from backend import throughput

    return {"servers": throughput.live_stats()}


@router.get("/api/logs")
def read_logs() -> dict:
    return {"logs": list_logs(), "count": len(list_logs())}


def _saved_start_body(server_id: str) -> ServerStartBody | None:
    from backend import servers_store

    cfg = servers_store.get_config(server_id)
    payload = dict((cfg or {}).get("start_payload") or {})
    if not payload:
        runtime = get_runtime(server_id)
        payload = dict((runtime.config if runtime else {}) or {})
    if not payload:
        return None
    payload["id"] = server_id
    fields = {key: value for key, value in payload.items() if key in ServerStartBody.model_fields}
    try:
        return ServerStartBody(**fields)
    except Exception:  # noqa: BLE001
        return None


@router.post("/api/servers/{server_id}/start")
async def start_server_http(server_id: str, request: Request) -> dict:
    raw = b""
    try:
        raw = await request.body()
    except Exception:  # noqa: BLE001
        raw = b""
    text = raw.strip()
    parsed: Any = None
    if text:
        try:
            import json

            parsed = json.loads(text)
        except ValueError:
            parsed = text
    if not text or parsed in ({}, None):
        saved = _saved_start_body(server_id)
        if saved is None:
            raise _http_error(400, "This server has no saved start settings. Send the start settings in the request body.")
        return await start_server(server_id, saved)
    try:
        body = ServerStartBody.model_validate_json(text)
    except Exception as exc:  # noqa: BLE001
        raise _http_error(422, f"Start settings are not valid: {exc}") from exc
    return await start_server(server_id, body)


async def start_server(server_id: str, body: ServerStartBody) -> dict:
    sid = (body.id or server_id).strip()
    if not sid:
        raise _http_error(400, "Server id is required.")
    if body.kind == "diffusion" and body.model:
        from backend.models.diffusion import is_video_model, video_rejection

        if is_video_model(body.model):  # v1.5.9: video-only models can't serve images
            raise _http_error(400, video_rejection(body.model))
    _enforce_license(sid)
    requested = body  # saved as asked, so a renewed Pro licence gets the full settings back
    body = apply_free_limits(body, sid)
    if body.kind != "diffusion":  # diffusion servers run per request and never bind a port
        from backend.models.shards import missing_parts_message

        missing = missing_parts_message(body.model)
        if missing:
            raise _http_error(400, missing)
        _enforce_unique_port(sid, body.port)
    runtime = upsert_runtime(body, sid)
    _persist_start(sid, requested)
    if runtime.status == "running":
        return {"ok": True, "server": runtime.public(), "already": True}
    if runtime.status == "loading":
        return {"ok": True, "server": runtime.public()}

    runner = runner_for(runtime) if runtime.kind == "diffusion" else active_runner()
    try:
        from backend.plugins.hooks import request_release_vram

        gpu_index = body.main_gpu if isinstance(getattr(body, "main_gpu", None), int) and body.main_gpu >= 0 else None
        await request_release_vram(gpu_index=gpu_index, reason="server_start")
    except Exception:  # noqa: BLE001
        pass
    runtime.status = "loading"
    runtime.progress = 0
    runtime.error = ""
    runtime.status_text = f"Loading {runtime.model_name or 'model'}…"
    runtime.emulated = runner.name == "emulator"
    append_log("INFO", runner.name, runtime.name or sid, f"starting {runtime.model_name or runtime.model or sid}")

    _reset_restarts(sid)

    async def _run() -> None:
        try:
            await runner.start(runtime)
            _mark_healthy_start(sid)
            if str((runtime.config or {}).get("engine") or "") == "strata":
                try:
                    from backend.runner.strata import clear_update_marker

                    clear_update_marker()
                except Exception:  # noqa: BLE001
                    pass
            _plugin_event("server_started", {"server_id": sid, "model": runtime.model_name or runtime.model, "port": runtime.port})
            _plugin_event("model_loaded", {"server_id": sid, "model": runtime.model_name or runtime.model})
        except HTTPException as exc:
            runtime.status = "error"
            runtime.progress = 0
            runtime.error = str(exc.detail)
            if str((runtime.config or {}).get("engine") or "") == "strata":
                try:
                    from backend.runner.strata import note_start_failure

                    runtime.error = note_start_failure(runtime.error)
                except Exception:  # noqa: BLE001
                    pass
            runtime.status_text = runtime.error
            append_log("ERROR", runner.name, runtime.name or sid, runtime.error)
            _plugin_event("server_failed", {"server_id": sid, "error": runtime.error})
            schedule_failover(runtime, runtime.error)
        except Exception as exc:  # noqa: BLE001
            runtime.status = "error"
            runtime.progress = 0
            runtime.error = str(exc)
            if str((runtime.config or {}).get("engine") or "") == "strata":
                try:
                    from backend.runner.strata import note_start_failure

                    runtime.error = note_start_failure(runtime.error)
                except Exception:  # noqa: BLE001
                    pass
            runtime.status_text = runtime.error
            append_log("ERROR", runner.name, runtime.name or sid, runtime.error)
            _plugin_event("server_failed", {"server_id": sid, "error": runtime.error})
            schedule_failover(runtime, runtime.error)
        finally:
            if _TASKS.get(sid) is asyncio.current_task():
                _TASKS.pop(sid, None)

    _TASKS[sid] = asyncio.create_task(_run())
    return {"ok": True, "server": runtime.public()}


async def stop_runtime(server_id: str, *, user: bool = True, persist: bool | None = None) -> dict:
    """Stop a runtime. ``user=True`` records that the user wants it stopped (no auto-restore).

    ``persist=True`` also clears desired_running for a system stop (eviction, idle unload).
    Service shutdown, licence suspend, restart and core updates keep desired_running.
    """
    runtime = get_runtime(server_id)
    if not runtime:
        raise _http_error(404, "Server was not found.")
    runtime.status = "stopping"
    _cancel_restart(server_id)
    task = _TASKS.pop(server_id, None)
    if task:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    runner = runner_for(runtime)
    await runner.stop(runtime)
    try:
        from backend.kv_cache import clear_server

        clear_server(server_id)
    except Exception:  # noqa: BLE001
        pass
    runtime.status = "stopped"
    runtime.progress = 0
    runtime.status_text = "Stopped"
    runtime.endpoint = ""
    if user or persist:
        _persist_stop(server_id)
        _reset_restarts(server_id)
    append_log("INFO", runner.name, runtime.name or server_id, "stopped")
    _plugin_event("server_stopped", {"server_id": server_id, "reason": "user" if user else "system"})
    return {"ok": True, "server": runtime.public()}


def _plugin_event(event: str, payload: dict[str, Any]) -> None:
    """v1.6.0: tell running plugins (never raises)."""
    try:
        from backend.plugins import emit

        emit(event, payload)
    except Exception:  # noqa: BLE001
        pass


@router.post("/api/servers/{server_id}/stop")
async def stop_server(server_id: str) -> dict:
    runtime = get_runtime(server_id)
    if runtime is not None:
        try:
            from backend.kv_cache import save_runtime

            await save_runtime(runtime)
        except Exception:  # noqa: BLE001
            pass
    return await stop_runtime(server_id, user=True)


HANDOFF_FILE = "restart_handoff.json"
HANDOFF_MAX_AGE = 15 * 60


def _handoff_path():
    from pathlib import Path

    from backend import config

    return Path(config.DATA_DIR) / HANDOFF_FILE


_RESTART_PENDING = False


def mark_restart_pending() -> None:
    """v1.5.6: an update/rollback restart is coming — hand running servers to the next process.

    Only updater-initiated restarts write the hand-off, so a plain stop/start with auto-restore
    turned off still comes back with nothing running (the documented toggle behaviour).
    """
    global _RESTART_PENDING
    _RESTART_PENDING = True


def write_restart_handoff(ids: list[str]) -> None:
    """v1.5.6: remember which servers were running when the dashboard stopped."""
    import json as _json

    path = _handoff_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_json.dumps({"at": time.time(), "ids": sorted(set(ids))}))
    except OSError:
        pass


def take_restart_handoff() -> set[str]:
    """Ids from a recent (< 15 min) shutdown hand-off; the file is consumed."""
    import json as _json

    path = _handoff_path()
    try:
        data = _json.loads(path.read_text())
    except (OSError, ValueError):
        return set()
    try:
        path.unlink()
    except OSError:
        pass
    if not isinstance(data, dict) or time.time() - float(data.get("at") or 0) > HANDOFF_MAX_AGE:
        return set()
    return {str(item) for item in data.get("ids") or [] if isinstance(item, str)}


async def shutdown_all() -> None:
    """Service shutdown: stop processes but keep desired_running so they auto-restore.

    v1.5.4e: real llama-server processes are left running (own session, PID persisted) so an
    Anvil-LLM self-update never unloads models; the next startup re-attaches to them. Set
    ANVIL_STOP_SERVERS_ON_EXIT=1 (or run under pytest) to stop them instead.
    """
    from backend.runner import llama

    keep = llama.keep_servers_on_exit()
    if _RESTART_PENDING:
        write_restart_handoff([
            item["id"] for item in list_runtimes()
            if (rt := get_runtime(item["id"])) and not rt.emulated and rt.status in {"running", "loading"}
        ])
    if keep and any(
        (rt := get_runtime(i["id"])) and not rt.emulated and rt.kind != "diffusion" and rt.status in {"running", "loading"}
        for i in list_runtimes()
    ):
        # Detach first so cancelled start tasks / readers never terminate the processes.
        llama.get_runner().detach_all()
    else:
        keep = False
    for item in list_runtimes():
        runtime = get_runtime(item["id"])
        if keep and runtime and not runtime.emulated and runtime.kind != "diffusion" and runtime.status in {"running", "loading"}:
            _cancel_restart(item["id"])
            task = _TASKS.pop(item["id"], None)
            if task:
                # still loading: the next start re-attaches via /health
                task.cancel()
            append_log("INFO", "llama-server", runtime.name or item["id"], "left running for re-attach after restart")
            continue
        if runtime and (runtime.status in {"running", "loading"} or item["id"] in _TASKS):
            try:
                await stop_runtime(item["id"], user=False)
            except Exception:  # noqa: BLE001
                pass


@router.delete("/api/servers/{server_id}")
async def delete_server(server_id: str, configured: int | None = None) -> dict:
    """Stop (if needed) and remove a server. Never removes the last one.

    ``configured`` is the dashboard's count of configured servers; without it the
    backend only knows about servers that have been started.
    """
    runtime = get_runtime(server_id)
    if configured is not None:
        total = configured
    else:
        if runtime is None:
            raise _http_error(404, "Server was not found.")
        with _LOCK:
            total = len(_RUNTIMES)
    if total <= 1:
        raise _http_error(400, "You can't delete the last remaining server. Add another server first.")
    try:
        from backend.kv_cache import drop_server

        drop_server(server_id)
    except Exception:  # noqa: BLE001
        pass
    _delete_persisted(server_id)
    if runtime is None:
        return {"ok": True, "removed": False, "id": server_id}
    name = runtime.name or server_id
    if runtime.status in {"running", "loading"} or server_id in _TASKS:
        await stop_server(server_id)
    _cancel_restart(server_id)
    with _LOCK:
        _RUNTIMES.pop(server_id, None)
    from backend import throughput

    throughput.forget(server_id)
    append_log("INFO", "system", name, "server removed")
    return {"ok": True, "removed": True, "id": server_id}


@router.post("/api/servers/{server_id}/restart")
async def restart_server(server_id: str, body: ServerStartBody) -> dict:
    if get_runtime(server_id):
        await stop_runtime(server_id, user=False)
    return await start_server(server_id, body)


class ServerSwapBody(ServerStartBody):
    start: bool = True


def _capabilities_for_model(path: str) -> tuple[list[str], dict[str, bool]]:
    if not path:
        return [], {}
    try:
        from pathlib import Path as FsPath

        from backend.models.gguf_info import describe_info

        candidate = FsPath(path)
        if candidate.is_file():
            info = describe_info(candidate)
            caps = list(info.get("capabilities") or [])
            try:
                from backend.models.scanner import effective_capabilities

                caps = effective_capabilities(str(candidate)) or caps
            except Exception:  # noqa: BLE001
                pass
            return caps, normalize_enabled_capabilities(caps)
    except Exception:
        pass
    return [], {}


@router.post("/api/servers/{server_id}/swap")
async def swap_server_models(server_id: str, body: ServerSwapBody) -> dict:
    sid = (body.id or server_id).strip()
    if not sid:
        raise _http_error(400, "Server id is required.")
    if not feature_allowed("standby_models"):  # v1.6.0 (LDP-87): server-side Pro gate
        raise _http_error(403, "Standby models are a Pro feature.")
    runtime = get_runtime(sid)
    current_model = body.model or (runtime.model if runtime else "")
    current_standby = body.standby_model or (runtime.standby_model if runtime else "")
    current_model_name = body.model_name or (runtime.model_name if runtime else "") or _model_label(current_model)
    current_standby_name = body.standby_model_name or (runtime.standby_model_name if runtime else "") or _model_label(current_standby)
    if not current_standby:
        raise _http_error(400, "A standby model is required to swap.")
    if not current_model:
        raise _http_error(400, "An active model is required to swap.")
    was_active = bool(runtime and runtime.status in {"running", "loading"})
    detected, enabled = _capabilities_for_model(current_standby)
    swapped = body.model_copy(
        update={
            "id": sid,
            "model": current_standby,
            "model_name": current_standby_name,
            "standby_model": current_model,
            "standby_model_name": current_model_name,
            "detected_capabilities": detected or body.detected_capabilities,
            "enabled_capabilities": enabled or body.enabled_capabilities,
        }
    )
    runtime = upsert_runtime(swapped, sid)
    append_log(
        "INFO",
        "config",
        runtime.name or sid,
        f"swapped models: now loading {current_standby_name} (standby is {current_model_name})",
    )
    if body.start or was_active:
        started = await restart_server(sid, swapped)
        started["swapped"] = True
        started["server"] = get_runtime(sid).public() if get_runtime(sid) else started.get("server")
        return started
    return {"ok": True, "swapped": True, "server": runtime.public()}


class CapabilityPatch(BaseModel):
    capability: str | None = None
    enabled: bool | None = None
    capabilities: dict[str, bool] | None = None


def apply_capability_patch(runtime: ServerRuntime, body: CapabilityPatch) -> dict[str, bool]:
    updates: dict[str, bool] = {}
    if body.capabilities:
        updates.update(body.capabilities)
    if body.capability:
        if body.enabled is None:
            raise _http_error(400, "enabled is required when setting a single capability.")
        updates[body.capability] = bool(body.enabled)
    if not updates:
        raise _http_error(400, "Provide capability and enabled, or a capabilities map.")
    updates = {canonical_capability(name): value for name, value in updates.items()}
    unknown = [name for name in updates if name not in KNOWN_CAPABILITIES]
    if unknown:
        raise _http_error(400, f"Unknown capability: {', '.join(unknown)}.")
    runtime.enabled_capabilities = normalize_enabled_capabilities(
        runtime.detected_capabilities,
        {**(runtime.enabled_capabilities or {}), **{key: bool(value) for key, value in updates.items()}},
    )
    return {key: bool(updates[key]) for key in updates}


@router.patch("/api/servers/{server_id}/capabilities")
async def patch_capabilities(server_id: str, body: CapabilityPatch) -> dict:
    runtime = get_runtime(server_id)
    if not runtime:
        raise _http_error(404, "Server was not found.")
    changes = apply_capability_patch(runtime, body)
    try:
        runner_for(runtime).apply_capabilities(runtime)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _http_error(500, f"Could not apply capability changes: {exc}") from exc
    for name, enabled in changes.items():
        state = "enabled" if enabled else "disabled"
        append_log(
            "INFO",
            "config",
            runtime.name or server_id,
            f"[config] {name} {state} in real time",
        )
    return {"ok": True, "server": runtime.public(), "enabled_capabilities": runtime.enabled_capabilities}


TEST_PROMPT = "Reply with exactly the word OK."


def _test_result_from(data: dict[str, Any], latency: float, healthy: bool) -> dict[str, Any]:
    from backend import throughput

    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    tg, pp = throughput.timings_from_response(data)
    completion = int(throughput._num(usage.get("completion_tokens")) or throughput._num(timings.get("predicted_n")))
    prompt_tokens = int(throughput._num(usage.get("prompt_tokens")) or throughput._num(timings.get("prompt_n")))
    if tg <= 0 and completion > 0 and latency > 0:
        tg = completion / latency
    choice = ((data.get("choices") or [{}])[0] or {}) if isinstance(data.get("choices"), list) else {}
    message = choice.get("message") or {}
    reply = str(message.get("content") or choice.get("text") or "").strip()
    return {
        "ok": True,
        "healthy": healthy,
        "latency_ms": round(latency * 1000.0, 1),
        "pp_tps": round(pp, 1),
        "tg_tps": round(tg, 1),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion,
        "reply": reply[:200],
    }


@router.post("/api/servers/{server_id}/test")
async def test_server(server_id: str) -> dict:
    """One-click health + speed test: short deterministic prompt, reports latency, pp and tg tok/s."""
    import httpx

    runtime = get_runtime(server_id)
    if not runtime:
        raise _http_error(404, "Server was not found.")
    label = runtime.name or server_id
    if runtime.kind == "diffusion":
        # v1.5.6: a diffusion server has no HTTP port — never run the llama-server health
        # check; validate the files and render one tiny image with stable-diffusion.cpp.
        from backend.runner import diffusion

        append_log("INFO", "test", label, "diffusion test: rendering a 256x256, 4-step image with stable-diffusion.cpp")
        try:
            result = await diffusion.run_test(runtime)
        except HTTPException as exc:
            message = exc.detail.get("message") if isinstance(exc.detail, dict) else exc.detail
            append_log("WARN", "test", label, f"diffusion test failed: {str(message)[:300]}")
            raise
        append_log("INFO", "test", label, f"diffusion test OK · {result['size']} · {result['steps']} steps · {result['elapsed_seconds']} s")
        result["server"] = runtime.public()
        return result
    if runtime.status != "running":
        raise _http_error(409, "Start the server before testing it.")
    body = {
        "model": runtime.model_name or "model",
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 16,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.perf_counter()
    if runtime.emulated:
        try:
            data = await asyncio.to_thread(runner_for(runtime).openai_chat, runtime, body)
        except HTTPException as exc:
            raise _http_error(502, f"Test failed: {exc.detail}") from exc
        result = _test_result_from(data, time.perf_counter() - started, True)
    else:
        from backend import throughput
        from backend.runner.llama import get_runner as llama_runner

        headers = llama_runner().upstream_headers(runtime)
        base = f"http://127.0.0.1:{int(runtime.port)}"
        healthy = False
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                health = await client.get(f"{base}/health", headers=headers)
                healthy = health.status_code == 200
        except httpx.HTTPError:
            healthy = False
        if not healthy:
            append_log("WARN", "test", label, "server test: /health did not answer")
            raise _http_error(502, "Server did not answer its health check.")
        try:
            try:
                from backend.second_slot import pin_main

                body = await pin_main(runtime, body)
            except Exception:  # noqa: BLE001
                pass
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(f"{base}/v1/chat/completions", json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise _http_error(502, f"Test request failed: {exc}") from exc
        latency = time.perf_counter() - started
        if response.status_code >= 400:
            raise _http_error(502, f"Test request failed ({response.status_code}): {response.text[:200]}")
        try:
            data = response.json()
        except ValueError as exc:
            raise _http_error(502, "Server returned a non-JSON reply.") from exc
        throughput.record_from_response(runtime.id, data, latency)
        result = _test_result_from(data, latency, healthy)
    append_log(
        "INFO",
        "test",
        label,
        f"server test OK · {result['latency_ms']:.0f} ms · pp {result['pp_tps']:.1f} tok/s · tg {result['tg_tps']:.1f} tok/s",
    )
    result["server"] = runtime.public()
    return result


@router.get("/api/servers/{server_id}/v1/models")
def proxy_models(server_id: str) -> dict:
    runtime = get_runtime(server_id)
    if not runtime or runtime.status != "running":
        raise _http_error(409, "Server is not running.")
    return runner_for(runtime).openai_models(runtime)


@router.post("/api/servers/{server_id}/v1/chat/completions")
async def proxy_chat(server_id: str, request: Request):
    runtime = get_runtime(server_id)
    if not runtime or runtime.status != "running":
        raise _http_error(409, "Server is not running.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    from backend.plugins.chat_meta import begin_chat_request, finish_json

    begin_chat_request(request, body, stream=bool(body.get("stream")))
    if isinstance(body.get("messages"), list):
        from backend.plugins.hooks import apply_before_chat

        body = {**body, "messages": await apply_before_chat(body["messages"], runtime)}
        from backend.plugins.hooks import take_direct_reply

        reply = take_direct_reply()
        if reply is not None:
            from backend.runner.router import _direct_reply_response

            return await _direct_reply_response(runtime, body, reply, bool(body.get("stream")), None)
        from backend.time_context import apply_chat_time

        body = apply_chat_time(runtime, body)
    try:
        from backend.second_slot import pin_main

        body = await pin_main(runtime, body)
    except Exception:  # noqa: BLE001
        pass
    data = await asyncio.to_thread(runner_for(runtime).openai_chat, runtime, body)
    return await finish_json(data, runtime)


# --- DEV EMULATOR WIRING (remove with backend/runner/dev_emulator.py) ---
try:
    from backend.runner.dev_emulator import router as dev_emulator_router

    router.include_router(dev_emulator_router)
except ImportError:
    pass
# --- end DEV EMULATOR WIRING ---
