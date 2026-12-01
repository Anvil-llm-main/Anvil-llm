"""Pluggable inference-server runner interface.

Real llama.cpp / llama-server can drop in by implementing Runner and
registering it with the manager. The dev emulator is an optional stand-in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


STATUSES = ("stopped", "loading", "running", "error")


@dataclass
class ServerRuntime:
    id: str
    name: str = ""
    port: int = 1234
    model: str = ""
    model_name: str = ""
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
    config: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "port": self.port,
            "model": self.model,
            "model_name": self.model_name,
            "status": self.status,
            "progress": int(self.progress),
            "status_text": self.status_text,
            "error": self.error,
            "endpoint": self.endpoint,
            "emulated": self.emulated,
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
        return {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "llm-dash"}]}

    def openai_chat(self, runtime: ServerRuntime, body: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError
