"""Pluggable inference-server runner interface.

Real llama.cpp / llama-server can drop in by implementing Runner and
registering it with the manager. The dev emulator is an optional stand-in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


STATUSES = ("stopped", "loading", "running", "error")
KNOWN_CAPABILITIES = ("Chat", "Vision", "Tools", "Thinking", "Code", "Embedding", "MoE", "Uncensored")
# v1.5.1 renamed two badges; old saved cards/requests still use these names.
CAPABILITY_ALIASES = {"Coding": "Code", "Reasoning": "Thinking"}


def canonical_capability(name: Any) -> str:
    text = str(name or "").strip()
    return CAPABILITY_ALIASES.get(text, text)


def normalize_enabled_capabilities(
    detected: list[str] | tuple[str, ...] | None = None,
    existing: dict[str, Any] | None = None,
) -> dict[str, bool]:
    """Default every detected capability to True, then apply any explicit toggles."""
    flags: dict[str, bool] = {}
    for raw_name in detected or []:
        name = canonical_capability(raw_name)
        if name in KNOWN_CAPABILITIES:
            flags[name] = True
    if existing:
        for raw_key, value in existing.items():
            key = canonical_capability(raw_key)
            if key not in KNOWN_CAPABILITIES:
                continue
            flags[key] = bool(value)
    return flags


def capability_enabled(runtime: "ServerRuntime", name: str, default: bool = True) -> bool:
    flags = runtime.enabled_capabilities or {}
    name = canonical_capability(name)
    if name in flags:
        return bool(flags[name])
    return default


@dataclass
class ServerRuntime:
    id: str
    name: str = ""
    port: int = 1234
    model: str = ""
    model_name: str = ""
    standby_model: str = ""
    standby_model_name: str = ""
    context: int = 4096
    layers: int = 33
    temperature: float = 0.7
    gpu_assignment: str = "auto"
    extra_flags: str = ""
    status: str = "stopped"
    progress: int = 0
    status_text: str = ""
    error: str = ""
    endpoint: str = ""
    emulated: bool = False
    detected_capabilities: list[str] = field(default_factory=list)
    enabled_capabilities: dict[str, bool] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    lan_bind: bool = False
    restart_count: int = 0
    # v1.5.1: vision projector + thinking toggle
    mmproj: str = "auto"
    mmproj_path: str = ""
    thinking: bool = True
    # v1.8.0c: -1 omits --reasoning-budget (unlimited). A positive value is passed when thinking is on.
    thinking_budget: int = -1
    # v1.5.5: "llama" (llama-server) or "diffusion" (stable-diffusion.cpp image server).
    kind: str = "llama"
    # Stage 4c-5 (Pro: cluster_control): cluster workers this server is split across.
    rpc_workers: list[str] = field(default_factory=list)
    rpc_endpoints: list[str] = field(default_factory=list)
    rpc_skipped: list[str] = field(default_factory=list)
    rpc_skipped_names: list[str] = field(default_factory=list)
    rpc_rejoin_available: list[dict] = field(default_factory=list)
    # v1.8.0a: place the model only on cluster workers, not this machine's GPUs.
    rpc_worker_only: bool = False
    # v1.5.10e: live load stage / upload progress while status is "loading" (see runner/loadprogress.py).
    load: dict | None = None
    # v1.9.3: reserved second slot, set at llama.cpp launch.
    second_slot_active: bool = False
    second_slot_id: int = -1
    second_slot_tokens: int = 0
    second_slot_main: int = 1
    second_slot_note: str = ""

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "port": self.port,
            "model": self.model,
            "model_name": self.model_name,
            "standby_model": self.standby_model,
            "standby_model_name": self.standby_model_name,
            "status": self.status,
            "progress": int(self.progress),
            "status_text": self.status_text,
            "error": self.error,
            "endpoint": self.endpoint,
            "emulated": self.emulated,
            "detected_capabilities": list(self.detected_capabilities or []),
            "enabled_capabilities": dict(self.enabled_capabilities or {}),
            "lan_bind": bool(self.lan_bind),
            "restart_count": int(self.restart_count or 0),
            "mmproj": self.mmproj or "auto",
            "mmproj_path": self.mmproj_path or "",
            "thinking": bool(self.thinking),
            "thinking_budget": int(self.thinking_budget if self.thinking_budget is not None else -1),
            "kind": self.kind or "llama",
            "rpc_workers": list(self.rpc_workers or []),
            "rpc_endpoints": list(self.rpc_endpoints or []),
            "rpc_skipped": list(self.rpc_skipped or []),
            "rpc_skipped_names": list(self.rpc_skipped_names or []),
            "rpc_rejoin_available": list(self.rpc_rejoin_available or []),
            "rpc_worker_only": bool(self.rpc_worker_only or (self.config or {}).get("rpc_worker_only")),
            "load": dict(self.load) if self.load and self.status in ("loading", "error") else None,
        }


class Runner(ABC):
    """Lifecycle hooks used by /api/servers. Swap this out for real llama-server."""

    name = "none"

    @abstractmethod
    async def start(self, runtime: ServerRuntime) -> ServerRuntime:
        raise NotImplementedError

    @abstractmethod
    async def stop(self, runtime: ServerRuntime) -> ServerRuntime:
        raise NotImplementedError

    def openai_models(self, runtime: ServerRuntime) -> dict[str, Any]:
        model = runtime.model_name or runtime.model or "unknown"
        return {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "anvilllm"}]}

    def openai_chat(self, runtime: ServerRuntime, body: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def apply_capabilities(self, runtime: ServerRuntime) -> None:
        """Live capability hook for a real llama-server runner.

        Thinking off maps to ``--reasoning-budget 0`` / per-request
        ``enable_thinking: false``. A thinking budget of ``-1`` leaves the
        flag off (unlimited); a positive budget passes ``--reasoning-budget N``.
        Vision and Tools off should gate
        multimodal and tool-calling parameters. The default is a no-op
        so flags can change immediately and be read on the next request.
        """
        return None
