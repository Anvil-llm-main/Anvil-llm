"""Plugin tools offered to models (v1.6.0). See the plugin spec, section 5.7.

A tool's full name is ``<plugin_id>.<name>``. OpenAI-style function names can't contain dots,
so models see ``<plugin_id>__<name>``. Tools are offered on Anvil's /v1/chat/completions when
Settings -> Plugins -> "Plugin tools on /v1" allows it (default: only when the request asks with
``"anvil_tools": true`` or the ``X-Anvil-Tools: on`` header). Anvil then runs the tool calls
itself and returns the model's final answer. Tools marked read_only=False only run when
"Allow tools that change things" is on; otherwise the model is told the tool needs approval.

v1.6.2m: plugins can list and call every registered tool through the same dispatcher
(``ctx.tools`` / ``ctx.call_tool``). Registering a name that already exists replaces it.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable  # noqa: F401  (Any is used by catalog)

NAME_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,48}$")
MAX_ROUNDS = 8
RESULT_LIMIT = 20000


class ToolNotFound(LookupError):
    """No registered tool has this name (namespaced or the ``plugin__name`` form models see)."""


class ToolValidation(ValueError):
    """Arguments do not match the tool's current parameter schema."""


class ToolFailed(RuntimeError):
    """The tool refused to run (approval) or its handler raised."""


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


def _signature(tool: Tool) -> tuple:
    try:
        params = json.dumps(tool.parameters or {}, sort_keys=True, default=str)
    except (TypeError, ValueError):
        params = str(tool.parameters)
    return (tool.description, params, bool(tool.read_only))


def snapshot() -> dict[str, tuple]:
    """Name -> signature, for a tools_changed diff. Sorted callers can hash ``catalog()``."""
    with _LOCK:
        return {tool.full_name: _signature(tool) for tool in _TOOLS.values()}


def diff_snapshots(before: dict[str, tuple], after: dict[str, tuple]) -> dict[str, list[str]]:
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(name for name in set(before) & set(after) if before[name] != after[name])
    return {"added": added, "removed": removed, "changed": changed}


_BATCH = 0
_BATCH_BEFORE: dict[str, tuple] | None = None


def begin_batch() -> None:
    """Coalesce registrations during plugin setup into one tools_changed event."""
    global _BATCH, _BATCH_BEFORE
    if _BATCH == 0:
        _BATCH_BEFORE = snapshot()
    _BATCH += 1


def end_batch() -> dict[str, list[str]] | None:
    global _BATCH, _BATCH_BEFORE
    if _BATCH <= 0:
        _BATCH = 0
        return None
    _BATCH -= 1
    if _BATCH > 0:
        return None
    before = _BATCH_BEFORE or {}
    _BATCH_BEFORE = None
    change = diff_snapshots(before, snapshot())
    if change["added"] or change["removed"] or change["changed"]:
        _emit_tools_changed(change)
    return change


def _emit_tools_changed(change: dict[str, list[str]]) -> None:
    if _BATCH:
        return
    try:
        from backend.plugins.manager import emit

        emit("tools_changed", change)
    except Exception:  # noqa: BLE001
        pass


def register(plugin_id: str, name: str, fn: Callable, *, description: str = "", parameters: dict | None = None,
             read_only: bool = True) -> str:
    clean = _clean_name(name)
    params = parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}}
    tool = Tool(plugin_id, clean, str(description or ""), params, bool(read_only), fn)
    with _LOCK:
        previous = _TOOLS.get(tool.full_name)
        _TOOLS[tool.full_name] = tool
    if previous is None:
        _emit_tools_changed({"added": [tool.full_name], "removed": [], "changed": []})
    elif _signature(previous) != _signature(tool):
        _emit_tools_changed({"added": [], "removed": [], "changed": [tool.full_name]})
    return tool.full_name


def update(plugin_id: str, name: str, *, description: str | None = None, parameters: dict | None = None,
           read_only: bool | None = None, fn: Callable | None = None) -> str:
    """Replace an already-registered tool in place (description, schema, handler). Emits tools_changed."""
    clean = _clean_name(name)
    full = f"{plugin_id}.{clean}"
    with _LOCK:
        current = _TOOLS.get(full)
        if current is None or current.plugin_id != plugin_id:
            raise ToolNotFound(full)
        tool = Tool(
            plugin_id,
            clean,
            current.description if description is None else str(description),
            current.parameters if parameters is None else (parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}}),
            current.read_only if read_only is None else bool(read_only),
            current.fn if fn is None else fn,
        )
        _TOOLS[full] = tool
        changed = _signature(current) != _signature(tool)
    if changed:
        _emit_tools_changed({"added": [], "removed": [], "changed": [full]})
    return full


def remove(plugin_id: str, name: str) -> None:
    full = f"{plugin_id}.{_clean_name(name)}"
    with _LOCK:
        existed = _TOOLS.pop(full, None)
    if existed is not None:
        _emit_tools_changed({"added": [], "removed": [full], "changed": []})


def clear(plugin_id: str) -> None:
    with _LOCK:
        gone = [k for k, t in _TOOLS.items() if t.plugin_id == plugin_id]
        for key in gone:
            _TOOLS.pop(key, None)
    if gone:
        _emit_tools_changed({"added": [], "removed": sorted(gone), "changed": []})


def all_tools() -> list[Tool]:
    with _LOCK:
        return sorted(_TOOLS.values(), key=lambda t: t.full_name)


def find(name: str) -> Tool | None:
    with _LOCK:
        if name in _TOOLS:
            return _TOOLS[name]
        for tool in _TOOLS.values():
            if tool.function_name == name or tool.full_name == name:
                return tool
    return None


def _plugin_version(plugin_id: str) -> str:
    try:
        from backend.plugins.manager import get_manager

        rec = get_manager().records.get(plugin_id)
        return str((rec.manifest or {}).get("version") or "") if rec is not None else ""
    except Exception:  # noqa: BLE001
        return ""


def catalog() -> list[dict[str, Any]]:
    """Every registered tool, namespaced, sorted by name (stable for hashing)."""
    rows = []
    for tool in all_tools():
        rows.append({
            "name": tool.full_name,
            "plugin": tool.plugin_id,
            "description": tool.description,
            "parameters": tool.parameters or {"type": "object", "properties": {}},
            "read_only": bool(tool.read_only),
            "version": _plugin_version(tool.plugin_id),
        })
    return rows


def _param_summary(schema: dict) -> str:
    props = schema.get("properties") if isinstance(schema, dict) else None
    props = props if isinstance(props, dict) else {}
    required = set(schema.get("required") or []) if isinstance(schema, dict) else set()
    if not props and not required:
        return "(no parameters)"
    parts = []
    names = list(props.keys())
    for extra in required:
        if extra not in props:
            names.append(extra)
    for name in names:
        spec = props.get(name) if isinstance(props.get(name), dict) else {}
        typ = spec.get("type") or "any"
        bit = f"{name}: {typ}"
        if "default" in spec:
            bit += f" = {spec.get('default')!r}"
        if name in required:
            bit += " (required)"
        parts.append(bit)
    return ", ".join(parts)


_TYPE_OK = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def validate_arguments(tool: Tool, arguments: Any) -> dict:
    """Check ``arguments`` against the tool schema. The error lists current names, types and defaults."""
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ToolValidation(f"{tool.full_name} arguments must be an object. Parameters: {_param_summary(tool.parameters or {})}")
    schema = tool.parameters or {}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = [name for name in (schema.get("required") or []) if isinstance(name, str)]
    missing = [name for name in required if name not in arguments or arguments.get(name) is None]
    problems: list[str] = []
    if missing:
        problems.append("missing " + ", ".join(missing))
    additional = schema.get("additionalProperties", True)
    for key, value in arguments.items():
        spec = props.get(key)
        if spec is None:
            if additional is False:
                problems.append(f"unknown {key}")
            continue
        if not isinstance(spec, dict):
            continue
        typ = spec.get("type")
        if typ in _TYPE_OK and not _TYPE_OK[typ](value):
            problems.append(f"{key} must be {typ}")
    if problems:
        raise ToolValidation(
            f"{tool.full_name}: {'; '.join(problems)}. Parameters: {_param_summary(schema)}"
        )
    return arguments


def _filter_args(tool: Tool, arguments: dict) -> dict:
    sig = inspect.signature(tool.fn)
    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_kwargs:
        return dict(arguments)
    return {k: v for k, v in arguments.items() if k in sig.parameters}


async def dispatch(name: str, arguments: Any = None, *, caller_plugin: str | None = None) -> Any:
    """Run a tool the same way /v1 does: lookup, schema check, approval gate, handler.

    ``caller_plugin`` is logged (the id only) so a cross-plugin call can be audited.
    """
    tool = find(str(name or ""))
    if tool is None:
        raise ToolNotFound(str(name or ""))
    args = validate_arguments(tool, arguments if isinstance(arguments, dict) else ({} if arguments is None else arguments))
    if caller_plugin:
        try:
            from backend.plugins.manager import get_manager

            get_manager().log_for(tool.plugin_id, "INFO", f"tool {tool.full_name} called by plugin {caller_plugin}")
        except Exception:  # noqa: BLE001
            pass
    if not tool.read_only and not _settings()["allow_write"]:
        raise ToolFailed(
            "This tool changes things, so it needs approval. The Anvil-LLM owner can allow it in Settings > Plugins > Plugin tools."
        )
    try:
        result = tool.fn(**_filter_args(tool, args))
        if inspect.isawaitable(result):
            result = await asyncio.wait_for(result, timeout=300)
        return result
    except (ToolNotFound, ToolValidation, ToolFailed):
        raise
    except Exception as exc:  # noqa: BLE001
        try:
            from backend.plugins.manager import get_manager

            get_manager().log_for(tool.plugin_id, "ERROR", f"tool {tool.name} failed: {exc}")
        except Exception:  # noqa: BLE001
            pass
        raise ToolFailed(f"Tool {tool.full_name} failed: {type(exc).__name__}: {exc}"[:500]) from exc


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
    """/v1 tool loop: same dispatcher as ``ctx.call_tool``, but errors become a tool result instead of raising."""
    try:
        return await dispatch(tool.full_name, arguments if isinstance(arguments, dict) else {})
    except (ToolValidation, ToolFailed, ToolNotFound) as exc:
        return {"error": str(exc)[:500]}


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
    used: list[str] = []
    try:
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
                tool = ours[fn.get("name")]
                result = await call(tool, args if isinstance(args, dict) else {})
                if tool.full_name not in used:
                    used.append(tool.full_name)
                messages.append({"role": "tool", "tool_call_id": c.get("id") or "", "name": fn.get("name"), "content": _result_text(result)})
        final_request = {k: v for k, v in body.items() if k not in ("tools", "tool_choice")}
        final_request["messages"] = messages + [{"role": "user", "content": FINAL_ANSWER_NOTE}]
        final_request["stream"] = False
        reply = await send(final_request)
        _strip_tool_call_text(reply)
    finally:
        if used:
            _note_tools_used(used, body)
    return reply


FINAL_ANSWER_NOTE = (
    "The tool-call limit for this request has been reached, so no more tools can be called. "
    "Answer the original request now, directly in plain text, using the tool results above. "
    "Do not output any <tool_call> tags or attempt any further tool calls."
)

_TOOL_CALL_TEXT = re.compile(r"<tool_call>.*?(</tool_call>|$)", re.S)


def _strip_tool_call_text(reply: Any) -> None:
    """Remove raw <tool_call> markup the model may still print in its tools-free final answer."""
    try:
        message = (reply.get("choices") or [{}])[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and "<tool_call>" in content:
            cleaned = _TOOL_CALL_TEXT.sub("", content).strip()
            message["content"] = cleaned or "I reached the tool-call limit before finishing. Please ask again or narrow the request."
        message.pop("tool_calls", None)
    except Exception:  # noqa: BLE001
        pass


def _note_tools_used(names: list[str], body: dict) -> None:
    """Optional request_finished extra. Skipped when nothing ran, so idle chats stay quiet."""
    try:
        from backend.plugins.manager import emit

        emit("request_finished", {
            "model": str((body or {}).get("model") or ""),
            "tools_used": list(names),
        })
    except Exception:  # noqa: BLE001
        pass
