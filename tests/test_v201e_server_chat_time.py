"""Per-server chat completions get the same local-time line as /v1."""

from __future__ import annotations

import asyncio
import json

from starlette.requests import Request

from backend import config
from backend.runner import manager
from backend.runner.base import ServerRuntime


def _store(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_PATH", data / "llm_dash.db")
    config.ensure_layout()


def _runtime(server_id: str, *, chat: bool) -> ServerRuntime:
    runtime = ServerRuntime(id=server_id, name=server_id, status="running", model="/m/chat.gguf", layers=99)
    runtime.kind = "llama"
    runtime.extra_flags = "" if chat else "--embedding"
    runtime.detected_capabilities = ["Chat"] if chat else ["Embedding"]
    return runtime


def _post(server_id: str, body: dict) -> dict:
    payload = json.dumps(body).encode()

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    request = Request(
        {"type": "http", "method": "POST", "path": f"/api/servers/{server_id}/v1/chat/completions", "headers": []},
        receive,
    )
    return asyncio.run(manager.proxy_chat(server_id, request))


def test_server_chat_route_adds_time_line(tmp_path, monkeypatch):
    _store(tmp_path, monkeypatch)
    seen: list[dict] = []

    class Runner:
        def openai_chat(self, runtime, body):
            seen.append(body)
            return {"ok": True}

    monkeypatch.setattr(manager, "runner_for", lambda _runtime: Runner())
    chat = _runtime("chat", chat=True)
    embed = _runtime("embed", chat=False)
    monkeypatch.setitem(manager._RUNTIMES, "chat", chat)
    monkeypatch.setitem(manager._RUNTIMES, "embed", embed)

    _post("chat", {"messages": [{"role": "user", "content": "Hi"}], "anvil_timezone": "UTC"})
    assert seen[-1]["messages"][0]["role"] == "system"
    assert seen[-1]["messages"][0]["content"].startswith("Current local time:")
    assert "(UTC)." in seen[-1]["messages"][0]["content"]
    assert "anvil_timezone" not in seen[-1]
    assert "anvil_time_context" not in seen[-1]

    _post("chat", {"messages": [{"role": "user", "content": "Hi"}], "anvil_time_context": False})
    assert seen[-1]["messages"] == [{"role": "user", "content": "Hi"}]

    _post("chat", {"messages": [{"role": "system", "content": "Current local time: already set."}, {"role": "user", "content": "Hi"}]})
    assert seen[-1]["messages"][0]["content"] == "Current local time: already set."

    _post("embed", {"messages": [{"role": "user", "content": "Hi"}]})
    assert seen[-1]["messages"] == [{"role": "user", "content": "Hi"}]

    config.set_setting("chat_time_context_enabled", "false")
    _post("chat", {"messages": [{"role": "user", "content": "Hi"}]})
    assert seen[-1]["messages"] == [{"role": "user", "content": "Hi"}]
