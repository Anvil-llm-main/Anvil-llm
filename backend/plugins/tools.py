"""Plugin tools offered to models (v1.6.0). See the plugin spec, section 5.7.

A tool's full name is ``<plugin_id>.<name>``. OpenAI-style function names can't contain dots,
so models see ``<plugin_id>__<name>``. Tools are offered on Anvil's /v1/chat/completions when
Settings -> Plugins -> "Plugin tools on /v1" allows it (default: only when the request asks with
``"anvil_tools": true`` or the ``X-Anvil-Tools: on`` header). Anvil then runs the tool calls
itself and returns the model's final answer. Tools marked read_only=False only run when
"Allow tools that change things" is on; otherwise the model is told the tool needs approval.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable

NAME_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,48}$")
MAX_ROUNDS = 8
RESULT_LIMIT = 20000


@dataclass
class Tool:
    plugin_id: str
    name: str
    description: str
    parameters: dict
    read_only: bool
    fn: Callable

    @property
    def full_name(self) -> str:
        return f"{self.plugin_id}.{self.name}"

    @property
    def function_name(self) -> str:
        return f"{self.plugin_id}__{self.name}"[:64]

    def openai(self) -> dict:
        return {"type": "function", "function": {
            "name": self.function_name,
            "description": (self.description or self.name)[:1024],
            "parameters": self.parameters or {"type": "object", "properties": {}},
        }}

    def public(self) -> dict:
        return {"name": self.full_name, "function": self.function_name, "plugin": self.plugin_id,
                "description": self.description, "read_only": self.read_only, "parameters": self.parameters}


_LOCK = threading.Lock()
_TOOLS: dict[str, Tool] = {}


def _clean_name(name: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(name or "").strip())[:48]
    if not NAME_RE.match(text):
        raise ValueError(f"invalid tool name {name!r}")
    return text


def register(plugin_id: str, name: str, fn: Callable, *, description: str = "", parameters: dict | None = None,
             read_only: bool = True) -> str:
    clean = _clean_name(name)
    params = parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}}
    tool = Tool(plugin_id, clean, str(description or ""), params, bool(read_only), fn)
    with _LOCK:
        _TOOLS[tool.full_name] = tool
    return tool.full_name


def remove(plugin_id: str, name: str) -> None:
    with _LOCK:
        _TOOLS.pop(f"{plugin_id}.{_clean_name(name)}", None)


def clear(plugin_id: str) -> None:
    with _LOCK:
        for key in [k for k, t in _TOOLS.items() if t.plugin_id == plugin_id]:
            _TOOLS.pop(key, None)


def all_tools() -> list[Tool]:
    with _LOCK:
        return sorted(_TOOLS.values(), key=lambda t: t.full_name)


def find(name: str) -> Tool | None:
    with _LOCK:
        if name in _TOOLS:
            return _TOOLS[name]
        for tool in _TOOLS.values():
            if tool.function_name == name:
                return tool
    return None


def _settings() -> dict:
    from backend.config import get_setting

    mode = (get_setting("plugin_tools_v1", "request") or "request").strip().lower()
    write = (get_setting("plugin_tools_write", "false") or "false").strip().lower() in {"1", "true", "yes", "on"}
    return {"mode": mode if mode in {"off", "request", "always"} else "request", "allow_write": write}


def tool_settings() -> dict:
    return _settings()


def save_tool_settings(mode: str | None = None, allow_write: bool | None = None) -> dict:
    from backend.config import set_setting

    if mode is not None:
        if mode not in {"off", "request", "always"}:
            raise ValueError("mode must be off, request or always")
        set_setting("plugin_tools_v1", mode)
    if allow_write is not None:
        set_setting("plugin_tools_write", "true" if allow_write else "false")
    return _settings()


def wants_tools(body: dict, headers: Any) -> bool:
    """Decide (and strip the Anvil-only flag) whether plugin tools join this /v1 chat request."""
    asked = body.pop("anvil_tools", None)
    if not all_tools():
        return False
    mode = _settings()["mode"]
    if mode == "off":
        return False
    header = str((headers or {}).get("x-anvil-tools") or "").strip().lower()
    if asked is True or header in {"1", "on", "true", "yes"}:
        return True
    if asked is False or header in {"0", "off", "false", "no"}:
        return False
    return mode == "always" and not body.get("tools")


async def call(tool: Tool, arguments: dict) -> Any:
    if not tool.read_only and not _settings()["allow_write"]:
        return {"error": "This tool changes things, so it needs approval. The Anvil-LLM owner can allow it in Settings > Plugins > Plugin tools."}
    try:
        sig = inspect.signature(tool.fn)
        accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
        if accepts_kwargs:
            args = dict(arguments)
        else:
            args = {k: v for k, v in arguments.items() if k in sig.parameters}
        result = tool.fn(**args)
        if inspect.isawaitable(result):
            result = await asyncio.wait_for(result, timeout=300)
        return result
    except Exception as exc:  # noqa: BLE001  # a failing tool must never break the request
        try:
            from backend.plugins.manager import get_manager

            get_manager().log_for(tool.plugin_id, "ERROR", f"tool {tool.name} failed: {exc}")
        except Exception:  # noqa: BLE001
            pass
        return {"error": f"Tool {tool.full_name} failed: {type(exc).__name__}: {exc}"[:500]}


def _result_text(result: Any) -> str:
    if isinstance(result, str):
        text = result
    else:
        try:
            text = json.dumps(result, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(result)
    return text[:RESULT_LIMIT]


async def run_chat_with_tools(body: dict, send: Callable[[dict], Any]) -> dict:
    """Tool loop: ask the model (non-stream), run plugin tool calls, repeat; return the final reply.

    ``send(body)`` performs one non-streamed chat completion and returns the OpenAI dict.
    Calls to tools the client supplied itself are returned to the client untouched.
    """
    ours = {t.function_name: t for t in all_tools()}
    base_tools = [t for t in (body.get("tools") or []) if isinstance(t, dict)]
    client_names = {((t.get("function") or {}).get("name")) for t in base_tools}
    tools_list = base_tools + [t.openai() for name, t in ours.items() if name not in client_names]
    messages = list(body.get("messages") or [])
    reply: dict = {}
    for _ in range(MAX_ROUNDS):
        request = {**body, "messages": messages, "tools": tools_list, "stream": False}
        reply = await send(request)
        choice = ((reply.get("choices") or [{}])[0]) if isinstance(reply, dict) else {}
        message = choice.get("message") or {}
        calls = [c for c in (message.get("tool_calls") or []) if isinstance(c, dict)]
        if not calls:
            return reply
        if any(((c.get("function") or {}).get("name")) not in ours for c in calls):
            return reply  # the client's own tools: hand back to the client
        messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        for c in calls:
            fn = c.get("function") or {}
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw if isinstance(raw, dict) else {})
            except ValueError:
                args = {}
            result = await call(ours[fn.get("name")], args if isinstance(args, dict) else {})
            messages.append({"role": "tool", "tool_call_id": c.get("id") or "", "name": fn.get("name"), "content": _result_text(result)})
    return reply
