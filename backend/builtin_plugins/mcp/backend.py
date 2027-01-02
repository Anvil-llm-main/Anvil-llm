"""MCP tools: Anvil-LLM as an MCP client (built-in plugin, Free).

Add MCP servers by URL (Streamable HTTP, or the older HTTP+SSE transport) or as a local program
on the Anvil host (stdio). Their tools are registered with ``ctx.register_tool`` so models can use
them in /v1 chat (see Settings > Plugins > Plugin tools). Uses only the ``ctx`` API.

Server definitions live in ``ctx.kv["servers"]``. Header values and environment values are treated
as secrets: they are stored on the Anvil host and never sent back to the browser.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shlex
import uuid
from typing import Any
from urllib.parse import urljoin

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "Anvil-LLM", "version": "2.0.1p"}
TRANSPORTS = ("auto", "http", "sse", "stdio")
SLUG_RE = re.compile(r"[^a-z0-9]+")


class McpError(RuntimeError):
    pass


def _slug(text: str, fallback: str = "server") -> str:
    out = SLUG_RE.sub("_", str(text or "").lower()).strip("_")[:16]
    return out or fallback


def _disabled_tool_names(cfg: dict) -> set[str]:
    raw = cfg.get("disabled_tools") or []
    if not isinstance(raw, list):
        return set()
    return {str(name).strip() for name in raw if str(name).strip()}


def _clean_disabled_tools(names: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    if not isinstance(names, list):
        return out
    for name in names:
        text = str(name or "").strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


# ---------------------------------------------------------------------------- transports
class _Rpc:
    """JSON-RPC bookkeeping shared by every transport."""

    def __init__(self, conn: "Connection") -> None:
        self.conn = conn
        self.pending: dict[Any, asyncio.Future] = {}
        self.next_id = 1

    def new_id(self) -> int:
        self.next_id += 1
        return self.next_id

    def feed(self, message: Any) -> None:
        items = message if isinstance(message, list) else [message]
        for item in items:
            if not isinstance(item, dict):
                continue
            if "id" in item and ("result" in item or "error" in item):
                fut = self.pending.pop(item["id"], None)
                if fut is not None and not fut.done():
                    fut.set_result(item)
            elif item.get("method"):
                self.conn.on_server_message(item)

    def fail_all(self, exc: Exception) -> None:
        for fut in self.pending.values():
            if not fut.done():
                fut.set_exception(exc)
        self.pending.clear()


class Connection:
    def __init__(self, plugin: "McpPlugin", cfg: dict) -> None:
        self.plugin = plugin
        self.ctx = plugin.ctx
        self.cfg = cfg
        self.rpc = _Rpc(self)
        self.status = "connecting"
        self.error = ""
        self.server_info: dict = {}
        self.tools: list[dict] = []
        self.registered: list[str] = []
        self.transport = cfg.get("transport") or "auto"
        self._closing = False
        self._tasks: list[asyncio.Task] = []
        # http
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self.sse_post_url: str | None = None
        self._sse_ready: asyncio.Event | None = None
        # stdio
        self.proc = None

    # -- helpers
    @property
    def timeout(self) -> float:
        return float(self.ctx.settings.get("call_timeout") or 60)

    @property
    def connect_timeout(self) -> float:
        return float(self.ctx.settings.get("connect_timeout") or 20)

    def _headers(self) -> dict[str, str]:
        headers = {str(k): str(v) for k, v in (self.cfg.get("headers") or {}).items() if k}
        token = self.plugin.access_token(self.cfg)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        return headers

    async def _prepare_auth(self) -> None:
        if (self.cfg.get("auth_type") or "none") != "oauth":
            return
        await self.plugin.ensure_fresh_token(self.cfg)

    def _spawn(self, coro) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.append(task)

    def on_server_message(self, msg: dict) -> None:
        method = msg.get("method")
        if method == "notifications/tools/list_changed":
            self._spawn(self.refresh_tools())
        elif method == "ping" and "id" in msg:
            self._spawn(self._send_raw({"jsonrpc": "2.0", "id": msg["id"], "result": {}}))
        elif "id" in msg:  # requests we don't support (sampling, roots...): answer politely
            self._spawn(self._send_raw({"jsonrpc": "2.0", "id": msg["id"],
                                        "error": {"code": -32601, "message": "Not supported by Anvil-LLM"}}))

    # -- request / notify
    async def request(self, method: str, params: dict | None = None, timeout: float | None = None) -> dict:
        rid = self.rpc.new_id()
        fut = asyncio.get_running_loop().create_future()
        self.rpc.pending[rid] = fut
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            await self._send_raw(msg)
            reply = await asyncio.wait_for(fut, timeout=timeout or self.timeout)
        except asyncio.TimeoutError:
            raise McpError(f"{method} timed out") from None
        finally:
            self.rpc.pending.pop(rid, None)
        if "error" in reply:
            err = reply.get("error") or {}
            raise McpError(f"{err.get('message') or 'error'} (code {err.get('code')})")
        return reply.get("result") or {}

    async def notify(self, method: str, params: dict | None = None) -> None:
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        await self._send_raw(msg)

    async def _send_raw(self, msg: dict) -> None:
        if self.transport == "stdio":
            await self._stdio_send(msg)
        elif self.transport == "sse":
            await self._sse_send(msg)
        else:
            await self._http_send(msg)

    # -- Streamable HTTP
    async def _http_send(self, msg: dict) -> None:
        await self._prepare_auth()
        headers = {**self._headers(), "Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        is_request = "id" in msg and "method" in msg
        async with self.ctx.http.stream("POST", self.cfg["url"], json=msg, headers=headers,
                                        timeout=None if is_request else self.connect_timeout) as resp:
            sid = resp.headers.get("mcp-session-id")
            if sid:
                self.session_id = sid
            if resp.status_code == 404 and self.session_id and msg.get("method") != "initialize":
                self.session_id = None
                raise McpError("the MCP server ended the session")
            if resp.status_code == 401 and (self.cfg.get("auth_type") or "") == "oauth" and not getattr(self, "_auth_retried", False):
                await resp.aread()
                self._auth_retried = True
                if await self.plugin.refresh_after_unauthorized(self.cfg):
                    await self._http_send(msg)
                    self._auth_retried = False
                    return
                raise McpError("needs sign-in")
            if resp.status_code >= 400:
                body = (await resp.aread())[:300].decode("utf-8", "replace")
                raise McpError(f"HTTP {resp.status_code}: {body}")
            ctype = resp.headers.get("content-type", "")
            if resp.status_code == 202 or not is_request:
                await resp.aread()
                return
            if "text/event-stream" in ctype:
                async for data in _sse_data(resp):
                    with contextlib.suppress(ValueError):
                        self.rpc.feed(json.loads(data))
                    if msg["id"] not in self.rpc.pending:
                        break
            else:
                raw = await resp.aread()
                if raw.strip():
                    self.rpc.feed(json.loads(raw))

    # -- legacy HTTP+SSE
    async def _sse_open(self) -> None:
        self._sse_ready = asyncio.Event()
        self._spawn(self._sse_reader())
        try:
            await asyncio.wait_for(self._sse_ready.wait(), timeout=self.connect_timeout)
        except asyncio.TimeoutError:
            raise McpError("the SSE server did not send its message endpoint") from None
        if not self.sse_post_url:
            raise McpError(self.error or "the SSE connection failed")

    async def _sse_reader(self) -> None:
        try:
            await self._prepare_auth()
            headers = {**self._headers(), "Accept": "text/event-stream"}
            async with self.ctx.http.stream("GET", self.cfg["url"], headers=headers, timeout=None) as resp:
                if resp.status_code == 401 and (self.cfg.get("auth_type") or "") == "oauth":
                    if await self.plugin.refresh_after_unauthorized(self.cfg):
                        self._sse_retry = True
                        return
                    raise McpError("needs sign-in")
                if resp.status_code >= 400:
                    raise McpError(f"HTTP {resp.status_code} opening the SSE stream")
                async for event, data in _sse_events(resp):
                    if event == "endpoint":
                        self.sse_post_url = urljoin(self.cfg["url"], data.strip())
                        self._sse_ready.set()
                    else:
                        with contextlib.suppress(ValueError):
                            self.rpc.feed(json.loads(data))
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
        finally:
            if self._sse_ready is not None:
                self._sse_ready.set()
            if getattr(self, "_sse_retry", False):
                self._sse_retry = False
                self._spawn(self._sse_reader())
            elif not self._closing:
                self._lost("the SSE stream closed")

    async def _sse_send(self, msg: dict) -> None:
        if not self.sse_post_url:
            raise McpError("not connected")
        resp = await self.ctx.http.post(self.sse_post_url, json=msg, headers={**self._headers(), "Content-Type": "application/json"},
                                        timeout=self.connect_timeout)
        if resp.status_code >= 400:
            raise McpError(f"HTTP {resp.status_code}: {resp.text[:300]}")

    # -- stdio
    async def _stdio_open(self) -> None:
        command = str(self.cfg.get("command") or "").strip()
        if not command:
            raise McpError("no command set")
        args = [str(a) for a in (self.cfg.get("args") or [])]
        self.proc = await self.ctx.run_process(command, *args, env=self.cfg.get("env") or {}, cwd=self.cfg.get("cwd") or None)
        self._spawn(self._stdio_reader())
        self._spawn(self._stdio_stderr())

    async def _stdio_reader(self) -> None:
        try:
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if not text:
                    continue
                with contextlib.suppress(ValueError):
                    self.rpc.feed(json.loads(text))
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
        finally:
            if not self._closing:
                self._lost("the MCP program exited")

    async def _stdio_stderr(self) -> None:
        count = 0
        with contextlib.suppress(Exception):
            while True:
                line = await self.proc.stderr.readline()
                if not line:
                    break
                count += 1
                if count <= 200:
                    self.ctx.log.debug("[%s] %s", self.cfg.get("name"), line.decode("utf-8", "replace").rstrip()[:500])

    async def _stdio_send(self, msg: dict) -> None:
        if self.proc is None or self.proc.returncode is not None or self.proc.stdin is None:
            raise McpError("the MCP program is not running")
        self.proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        await self.proc.stdin.drain()

    # -- lifecycle
    def _lost(self, why: str) -> None:
        if self.status == "connected":
            self.status = "disconnected"
            self.error = self.error or why
            self.rpc.fail_all(McpError(why))
            self.plugin.unregister(self)
            self.plugin.on_lost(self)

    async def connect(self) -> None:
        transport = self.cfg.get("transport") or "auto"
        if transport == "stdio":
            self.transport = "stdio"
            await self._stdio_open()
            await self._initialize()
            return
        if transport == "sse":
            self.transport = "sse"
            await self._sse_open()
            await self._initialize()
            return
        self.transport = "http"
        try:
            await self._initialize()
        except McpError as exc:
            if transport != "auto" or not re.search(r"HTTP (404|405|400)", str(exc)):
                raise
            self.ctx.log.info("%s: Streamable HTTP refused (%s); trying the older SSE transport", self.cfg.get("name"), exc)
            self.transport = "sse"
            self.session_id = None
            await self._sse_open()
            await self._initialize()

    async def _initialize(self) -> None:
        result = await self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": CLIENT_INFO,
        }, timeout=self.connect_timeout)
        self.protocol_version = str(result.get("protocolVersion") or PROTOCOL_VERSION)
        self.server_info = result.get("serverInfo") or {}
        await self.notify("notifications/initialized")
        self.status = "connected"
        self.error = ""
        await self.refresh_tools()

    async def refresh_tools(self) -> None:
        tools: list[dict] = []
        cursor = None
        for _ in range(20):
            result = await self.request("tools/list", {"cursor": cursor} if cursor else {}, timeout=self.connect_timeout)
            tools.extend(t for t in (result.get("tools") or []) if isinstance(t, dict) and t.get("name"))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        self.tools = tools
        self.plugin.register(self)

    async def call_tool(self, name: str, arguments: dict) -> Any:
        if name in _disabled_tool_names(self.cfg):
            return {"error": f"MCP tool {name} is disabled"}
        if self.status != "connected":
            return {"error": f"MCP server {self.cfg.get('name')} is not connected"}
        try:
            result = await self.request("tools/call", {"name": name, "arguments": arguments or {}})
        except McpError as exc:
            return {"error": str(exc)}
        parts = []
        for item in result.get("content") or []:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif item.get("type") == "resource":
                res = item.get("resource") or {}
                parts.append(str(res.get("text") or f"[resource {res.get('uri')}]"))
            else:
                parts.append(f"[{item.get('type')} content omitted]")
        out: dict[str, Any] = {"content": "\n".join(parts)}
        if result.get("structuredContent") is not None:
            out["structured"] = result["structuredContent"]
        if result.get("isError"):
            out["is_error"] = True
        return out

    async def close(self) -> None:
        self._closing = True
        self.plugin.unregister(self)
        self.rpc.fail_all(McpError("closed"))
        if self.transport == "http" and self.session_id:
            with contextlib.suppress(Exception):
                await self.ctx.http.request("DELETE", self.cfg["url"], headers=self._headers(), timeout=5)
        if self.proc is not None and self.proc.returncode is None:
            with contextlib.suppress(Exception):
                self.proc.terminate()
                await asyncio.wait_for(self.proc.wait(), timeout=3)
            if self.proc.returncode is None:
                with contextlib.suppress(Exception):
                    self.proc.kill()
        for task in self._tasks:
            task.cancel()
        self.status = "off"

    def public(self) -> dict:
        cfg = self.cfg
        disabled = _disabled_tool_names(cfg)
        tools = [{"name": t.get("name"), "description": (t.get("description") or "")[:300],
                  "read_only": bool((t.get("annotations") or {}).get("readOnlyHint")) or bool(cfg.get("trusted")),
                  "enabled": str(t.get("name") or "") not in disabled}
                 for t in self.tools]
        enabled = sum(1 for t in tools if t["enabled"])
        return {
            "status": self.status, "error": self.error, "transport_in_use": self.transport,
            "server_info": {"name": self.server_info.get("name"), "version": self.server_info.get("version")},
            "tools": tools,
            "tools_enabled": enabled,
            "tools_total": len(tools),
            "registered": list(self.registered),
        }


async def _sse_events(resp):
    event, data = "message", []
    async for line in resp.aiter_lines():
        if line == "":
            if data:
                yield event, "\n".join(data)
            event, data = "message", []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


async def _sse_data(resp):
    async for event, data in _sse_events(resp):
        if event in ("message", ""):
            yield data


# ---------------------------------------------------------------------------- plugin
class ServerBody(BaseModel):
    id: str | None = Field(default=None, max_length=40)
    name: str = Field(..., min_length=1, max_length=60)
    transport: str = "auto"
    url: str = Field(default="", max_length=2000)
    headers: dict[str, str] | None = None  # None = keep the saved values
    command: str = Field(default="", max_length=1000)
    args: list[str] = Field(default_factory=list, max_length=100)
    env: dict[str, str] | None = None  # None = keep the saved values
    cwd: str = Field(default="", max_length=1000)
    enabled: bool = True
    trusted: bool = False
    auth_type: str = "none"
    oauth_client_id: str = Field(default="", max_length=400)
    oauth_client_secret: str | None = None  # None = keep the saved value
    oauth_scopes: str = Field(default="", max_length=500)


class ToolsBody(BaseModel):
    disabled_tools: list[str] = Field(default_factory=list, max_length=4000)


class McpPlugin:
    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.conns: dict[str, Connection] = {}
        self.retry: dict[str, tuple[int, float]] = {}  # id -> (failed tries, next attempt time)
        from .oauth import TokenStore

        self.tokens = TokenStore(self.ctx.data_dir / "oauth.json")
        self.pending_oauth: dict[str, dict] = {}

    # -- storage
    def servers(self) -> list[dict]:
        items = self.ctx.kv.get("servers", [])
        return [s for s in items if isinstance(s, dict) and s.get("id")] if isinstance(items, list) else []

    def save_servers(self, items: list[dict]) -> None:
        self.ctx.kv.set("servers", items)

    def masked(self, cfg: dict) -> dict:
        out = {k: v for k, v in cfg.items() if k not in {"headers", "env", "oauth_client_secret"}}
        out["header_names"] = sorted((cfg.get("headers") or {}).keys())
        out["env_names"] = sorted((cfg.get("env") or {}).keys())
        out["oauth_client_secret_set"] = bool(cfg.get("oauth_client_secret"))
        if (cfg.get("auth_type") or "none") == "oauth":
            from .oauth import public_status

            out.update(public_status(self.tokens.get(str(cfg.get("id") or ""))))
        return out

    def access_token(self, cfg: dict) -> str:
        if (cfg.get("auth_type") or "none") != "oauth":
            return ""
        return str(self.tokens.get(str(cfg.get("id") or "")).get("access_token") or "")

    async def ensure_fresh_token(self, cfg: dict) -> None:
        from . import oauth

        record = self.tokens.get(str(cfg.get("id") or ""))
        if not record.get("access_token"):
            raise McpError("needs sign-in")
        if not oauth.needs_refresh(record):
            return
        await self._refresh_record(cfg, record)

    async def refresh_after_unauthorized(self, cfg: dict, challenge: str = "") -> bool:
        record = self.tokens.get(str(cfg.get("id") or ""))
        if not record.get("refresh_token"):
            return False
        try:
            await self._refresh_record(cfg, record)
            return True
        except Exception:  # noqa: BLE001
            self.ctx.log.warning("%s: OAuth refresh failed", cfg.get("name"))
            return False

    async def _refresh_record(self, cfg: dict, record: dict) -> None:
        from . import oauth

        payload = await oauth.refresh_token(
            self.ctx.http,
            str(record.get("token_endpoint") or ""),
            refresh=str(record.get("refresh_token") or ""),
            client_id=str(record.get("client_id") or cfg.get("oauth_client_id") or ""),
            client_secret=str(record.get("client_secret") or cfg.get("oauth_client_secret") or ""),
            resource=str(record.get("resource") or cfg.get("url") or ""),
        )
        saved = oauth.token_record(payload, record)
        self.tokens.put(str(cfg.get("id") or ""), saved)

    # -- tools
    def register(self, conn: Connection) -> None:
        self.unregister(conn)
        slug = _slug(conn.cfg.get("slug") or conn.cfg.get("name"))
        trusted = bool(conn.cfg.get("trusted"))
        disabled = _disabled_tool_names(conn.cfg)
        used: set[str] = set()
        for tool in conn.tools:
            if str(tool.get("name") or "") in disabled:
                continue
            base = f"{slug}__{re.sub(r'[^a-zA-Z0-9_-]', '_', str(tool['name']))}"[:46]
            name, n = base, 1
            while name in used:
                n += 1
                name = f"{base[:43]}_{n}"
            used.add(name)
            read_only = trusted or bool((tool.get("annotations") or {}).get("readOnlyHint"))
            tool_name = str(tool["name"])

            async def run(_conn=conn, _tool=tool_name, **arguments):
                return await _conn.call_tool(_tool, arguments)

            desc = str(tool.get("description") or tool.get("title") or tool_name)
            try:
                self.ctx.register_tool(name, run, description=f"[{conn.cfg.get('name')}] {desc}"[:1000],
                                       parameters=tool.get("inputSchema") or {"type": "object", "properties": {}},
                                       read_only=read_only)
                conn.registered.append(name)
            except Exception as exc:  # noqa: BLE001
                self.ctx.log.warning("could not register tool %s: %s", tool_name, exc)
        self.ctx.log.info("%s: %d tool(s) available", conn.cfg.get("name"), len(conn.registered))

    def unregister(self, conn: Connection) -> None:
        for name in conn.registered:
            with contextlib.suppress(Exception):
                self.ctx.remove_tool(name)
        conn.registered = []

    # -- connections
    async def start(self, cfg: dict) -> None:
        await self.stop(cfg["id"])
        if not cfg.get("enabled", True):
            return
        conn = Connection(self, cfg)
        self.conns[cfg["id"]] = conn
        try:
            await asyncio.wait_for(conn.connect(), timeout=conn.connect_timeout + 10)
            self.retry.pop(cfg["id"], None)
        except Exception as exc:  # noqa: BLE001
            conn.status = "needs_sign_in" if "needs sign-in" in str(exc) else "error"
            conn.error = "needs sign-in" if conn.status == "needs_sign_in" else (str(exc) or type(exc).__name__)
            self.ctx.log.warning("%s: could not connect: %s", cfg.get("name"), conn.error)
            with contextlib.suppress(Exception):
                await conn.close()
            conn.status = "error"

    async def stop(self, server_id: str) -> None:
        conn = self.conns.pop(server_id, None)
        if conn is not None:
            await conn.close()

    def on_lost(self, conn: Connection) -> None:
        self.ctx.log.warning("%s: disconnected (%s)", conn.cfg.get("name"), conn.error)
        if self.ctx.settings.get("notify_on_failure", True):
            with contextlib.suppress(Exception):
                asyncio.get_running_loop().create_task(self.ctx.notify(f"{conn.cfg.get('name')} disconnected", level="warning"))

    async def supervise(self, ctx) -> None:
        """Reconnect dropped servers with backoff."""
        while not ctx.stopping.is_set():
            for cfg in self.servers():
                if not cfg.get("enabled", True):
                    continue
                conn = self.conns.get(cfg["id"])
                if conn is not None and conn.status in {"connected", "connecting"}:
                    continue
                now = asyncio.get_running_loop().time()
                tries, next_at = self.retry.get(cfg["id"], (0, 0.0))
                if now < next_at:
                    continue
                self.retry[cfg["id"]] = (tries + 1, now + min(30 * (2 ** tries), 600))
                await self.start(cfg)
            if await ctx.sleep(30):
                return

    def status(self) -> list[dict]:
        out = []
        for cfg in self.servers():
            conn = self.conns.get(cfg["id"])
            item = self.masked(cfg)
            item.update(conn.public() if conn else {
                "status": "off" if not cfg.get("enabled", True) else "waiting",
                "error": "", "tools": [], "tools_enabled": 0, "tools_total": 0,
            })
            item["disabled_tools"] = _clean_disabled_tools(cfg.get("disabled_tools"))
            out.append(item)
        return out

    # -- routes
    def routes(self) -> None:
        router = self.ctx.router

        @router.get("/servers")
        async def list_servers():
            return {"servers": self.status()}

        @router.post("/servers")
        async def save_server(body: ServerBody):
            if body.transport not in TRANSPORTS:
                raise HTTPException(status_code=400, detail="transport must be auto, http, sse or stdio")
            if body.transport == "stdio":
                if not body.command.strip():
                    raise HTTPException(status_code=400, detail="A local (stdio) server needs a command.")
            elif not re.match(r"^https?://", body.url.strip(), re.I):
                raise HTTPException(status_code=400, detail="The URL must start with http:// or https://")
            items = self.servers()
            existing = next((s for s in items if s["id"] == body.id), None) if body.id else None
            cfg = dict(existing or {})
            cfg.update({
                "id": existing["id"] if existing else uuid.uuid4().hex[:10],
                "name": body.name.strip(),
                "slug": (existing or {}).get("slug") or _slug(body.name),
                "transport": body.transport,
                "url": body.url.strip(),
                "command": body.command.strip(),
                "args": [a for a in body.args if str(a).strip()],
                "cwd": body.cwd.strip(),
                "enabled": body.enabled,
                "trusted": body.trusted,
                "auth_type": body.auth_type if body.auth_type in {"none", "bearer", "oauth"} else "none",
                "oauth_client_id": body.oauth_client_id.strip(),
                "oauth_scopes": body.oauth_scopes.strip(),
            })
            if body.oauth_client_secret is not None:
                cfg["oauth_client_secret"] = body.oauth_client_secret
            cfg.setdefault("oauth_client_secret", "")
            if body.headers is not None:
                cfg["headers"] = {k.strip(): v for k, v in body.headers.items() if k.strip()}
            cfg.setdefault("headers", {})
            if body.env is not None:
                cfg["env"] = {k.strip(): v for k, v in body.env.items() if k.strip()}
            cfg.setdefault("env", {})
            cfg["disabled_tools"] = _clean_disabled_tools(cfg.get("disabled_tools"))
            slugs = {s.get("slug") for s in items if s["id"] != cfg["id"]}
            base, n = cfg["slug"], 1
            while cfg["slug"] in slugs:
                n += 1
                cfg["slug"] = f"{base[:13]}_{n}"
            items = [s for s in items if s["id"] != cfg["id"]] + [cfg]
            self.save_servers(items)
            self.retry.pop(cfg["id"], None)
            await self.start(cfg)
            return {"server": next(s for s in self.status() if s["id"] == cfg["id"])}

        @router.delete("/servers/{server_id}")
        async def delete_server(server_id: str):
            await self.stop(server_id)
            self.tokens.drop(server_id)
            self.save_servers([s for s in self.servers() if s["id"] != server_id])
            return {"ok": True}

        @router.get("/oauth/redirect")
        async def oauth_redirect(request: Request):
            from .oauth import redirect_uri

            return {"redirect_uri": redirect_uri(request, str(self.ctx.settings.get("oauth_public_url") or ""))}

        @router.post("/servers/{server_id}/oauth/start")
        async def oauth_start(server_id: str, request: Request):
            from . import oauth

            cfg = next((s for s in self.servers() if s["id"] == server_id), None)
            if cfg is None or (cfg.get("auth_type") or "") != "oauth":
                raise HTTPException(status_code=400, detail="This server is not set to OAuth.")
            callback = oauth.redirect_uri(request, str(self.ctx.settings.get("oauth_public_url") or ""))
            discovered = await oauth.discover(self.ctx.http, str(cfg.get("url") or ""))
            client = await oauth.ensure_client(self.ctx.http, discovered, cfg, callback)
            verifier, challenge = oauth.pkce_pair()
            state = uuid.uuid4().hex
            scope = str(cfg.get("oauth_scopes") or "").strip() or " ".join(discovered.get("scopes") or [])
            self.pending_oauth[state] = {
                "server_id": server_id,
                "verifier": verifier,
                "redirect_uri": callback,
                "client_id": client["client_id"],
                "client_secret": client["client_secret"],
                "token_endpoint": discovered["metadata"]["token_endpoint"],
                "resource": discovered["resource_id"],
            }
            url = oauth.authorization_url(
                discovered,
                client_id=client["client_id"],
                callback=callback,
                state=state,
                challenge=challenge,
                scope=scope,
                resource=str(discovered["resource_id"]),
            )
            return {"authorization_url": url, "redirect_uri": callback}

        @router.post("/servers/{server_id}/oauth/disconnect")
        async def oauth_disconnect(server_id: str):
            self.tokens.drop(server_id)
            await self.stop(server_id)
            return {"ok": True}

        @router.post("/servers/{server_id}/tools")
        async def set_disabled_tools(server_id: str, body: ToolsBody):
            items = self.servers()
            cfg = next((s for s in items if s["id"] == server_id), None)
            if cfg is None:
                raise HTTPException(status_code=404, detail="Unknown server")
            cfg["disabled_tools"] = _clean_disabled_tools(body.disabled_tools)
            self.save_servers(items)
            conn = self.conns.get(server_id)
            if conn is not None:
                conn.cfg = cfg
                if conn.status == "connected":
                    self.register(conn)
            return {"server": next(s for s in self.status() if s["id"] == server_id)}

        @router.post("/servers/{server_id}/reconnect")
        async def reconnect(server_id: str):
            cfg = next((s for s in self.servers() if s["id"] == server_id), None)
            if cfg is None:
                raise HTTPException(status_code=404, detail="Unknown server")
            self.retry.pop(server_id, None)
            await self.start(cfg)
            return {"server": next(s for s in self.status() if s["id"] == server_id)}

        @router.post("/parse-command")
        async def parse_command(body: dict):
            """Helper for the panel: split a pasted command line into command + args."""
            try:
                parts = shlex.split(str(body.get("line") or ""), posix=not bool(body.get("windows")))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            return {"command": parts[0] if parts else "", "args": parts[1:]}


_PLUGIN: McpPlugin | None = None


async def setup(ctx):
    global _PLUGIN
    _PLUGIN = McpPlugin(ctx)
    _PLUGIN.routes()
    ctx.background(_PLUGIN.supervise)
    ctx.log.info("MCP tools ready (%d server(s) configured)", len(_PLUGIN.servers()))


async def teardown(ctx):
    global _PLUGIN
    plugin = _PLUGIN
    _PLUGIN = None
    if plugin is None:
        return
    for sid in list(plugin.conns):
        with contextlib.suppress(Exception):
            await asyncio.wait_for(plugin.stop(sid), timeout=4)
