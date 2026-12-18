"""v1.6.2i: adjustable non-streamed /v1 request timeout (Settings > Servers & API)."""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException

import backend
from backend import config, __version__

v1 = importlib.import_module("backend.runner.router")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_PATH", data / "llm_dash.db")
    yield data


class Runtime:
    id = "srv"
    kind = "llama"
    status = "running"
    emulated = False
    host = "127.0.0.1"
    port = 18080
    model_name = "Qwen"
    model = "/models/Qwen.gguf"
    name = "Server 1"
    config: dict = {}
    endpoint = ""


class FakeResponse:
    status_code = 200
    text = ""

    def json(self):
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


class FakeClient:
    """Stands in for httpx.AsyncClient and records the timeouts it was given."""

    calls: list = []
    error: Exception | None = None
    client_timeouts: list = []

    def __init__(self, *args, timeout=None, **kwargs):
        FakeClient.client_timeouts.append(timeout)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, headers=None, timeout=None):
        FakeClient.calls.append({"url": url, "timeout": timeout, "body": json})
        if FakeClient.error is not None:
            raise FakeClient.error
        return FakeResponse()


@pytest.fixture
def fake_http(monkeypatch):
    FakeClient.calls = []
    FakeClient.client_timeouts = []
    FakeClient.error = None
    monkeypatch.setattr(v1.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(v1.throughput, "record_from_response", lambda *a, **k: 0.0)
    return FakeClient


def _proxy(stream=False):
    return asyncio.run(v1._proxy(Runtime(), "/chat/completions", {"messages": []}, stream=stream))


# ------------------------------------------------------------------------------------- version
def test_version_162i():
    assert backend.__version__.startswith(f"{__version__}")
    assert f'version = "{__version__}' in (ROOT / "pyproject.toml").read_text()
    changelog = (ROOT / "CHANGELOG.md").read_text()
    entry = changelog.split("## v1.6.2i")[1].split("## v1.6.2h")[0]
    assert "Non-streamed request timeout" in entry and "Usage" not in entry
    html = (ROOT / "frontend" / "index.html").read_text()
    assert f"app.js?v={__version__}" in html and f"styles.css?v={__version__}" in html
    assert '"version":' in (ROOT / "README.md").read_text()


# ------------------------------------------------------------------------------------- setting
def test_default_is_600(env):
    assert config.nonstream_timeout_seconds() == 600
    assert config.get_app_settings()["nonstream_timeout_seconds"] == 600


@pytest.mark.parametrize("value", [30, 600, 1200, 86400, "900"])
def test_valid_values_are_saved(env, value):
    result = config.update_app_settings({"nonstream_timeout_seconds": int(value)})
    assert result["nonstream_timeout_seconds"] == int(value)
    assert config.nonstream_timeout_seconds() == int(value)


@pytest.mark.parametrize("value", [0, 29, -5, 86401, "abc", 12.5])
def test_invalid_values_are_rejected(env, value):
    config.update_app_settings({"nonstream_timeout_seconds": 900})
    with pytest.raises(ValueError, match="nonstream_timeout_seconds"):
        config.update_app_settings({"nonstream_timeout_seconds": value})
    assert config.nonstream_timeout_seconds() == 900


def test_bad_stored_value_falls_back_to_default(env):
    config.set_setting("nonstream_timeout_seconds", "lots")
    assert config.nonstream_timeout_seconds() == 600
    config.set_setting("nonstream_timeout_seconds", "5")
    assert config.nonstream_timeout_seconds() == 600


def test_setting_persists_and_applies_without_restart(env):
    config.update_app_settings({"nonstream_timeout_seconds": 1800})
    assert config.get_setting("nonstream_timeout_seconds") == "1800"
    # read fresh from the database each time (no cached copy)
    assert config.nonstream_timeout_seconds() == 1800
    config.update_app_settings({"nonstream_timeout_seconds": 45})
    assert config.nonstream_timeout_seconds() == 45
    assert config.get_app_settings()["unified_router_enabled"] is False  # other settings untouched


def test_settings_api_round_trip(env, monkeypatch):
    from fastapi.testclient import TestClient

    main = importlib.import_module("backend.main")
    client = TestClient(main.app)
    assert client.get("/api/settings").json()["nonstream_timeout_seconds"] == 600
    saved = client.post("/api/settings", json={"nonstream_timeout_seconds": 1500})
    assert saved.status_code == 200 and saved.json()["nonstream_timeout_seconds"] == 1500
    assert client.post("/api/settings", json={"nonstream_timeout_seconds": 10}).status_code == 400
    assert client.post("/api/settings", json={"nonstream_timeout_seconds": 90000}).status_code == 400
    assert client.get("/api/settings").json()["nonstream_timeout_seconds"] == 1500


def test_setting_is_in_servers_and_api_ui():
    html = (ROOT / "frontend" / "index.html").read_text()
    panel = html[html.index('id="settings-panel-servers"'):html.index('id="settings-panel-engines"')]
    assert 'id="nonstream-timeout"' in panel and "Non-streamed request timeout (seconds)" in panel
    assert "Streamed requests (stream: true) have no overall time limit" in panel
    app = (ROOT / "frontend" / "js" / "app.js").read_text()
    assert "nonstream_timeout_seconds: value" in app


# ------------------------------------------------------------------------------------- proxy
def test_proxy_uses_default_timeout(env, fake_http):
    response = _proxy()
    assert response.status_code == 200
    assert fake_http.client_timeouts == [600.0]
    assert fake_http.calls[0]["timeout"] == 600.0


def test_proxy_uses_configured_timeout(env, fake_http):
    config.update_app_settings({"nonstream_timeout_seconds": 2400})
    _proxy()
    assert fake_http.client_timeouts == [2400.0]
    assert fake_http.calls[0]["timeout"] == 2400.0
    config.update_app_settings({"nonstream_timeout_seconds": 90})  # no restart needed
    _proxy()
    assert fake_http.calls[1]["timeout"] == 90.0


def test_proxy_keeps_short_connect_timeout_for_cluster_workers(env, fake_http):
    config.update_app_settings({"nonstream_timeout_seconds": 1200})
    runtime = Runtime()
    runtime.config = {"_cluster_worker": True}
    try:
        asyncio.run(v1._proxy(runtime, "/chat/completions", {}, stream=False))
    finally:
        runtime.config = {}
    timeout = fake_http.calls[0]["timeout"]
    assert isinstance(timeout, httpx.Timeout) and timeout.read == 1200.0
    assert timeout.connect == v1.CONNECT_TIMEOUT


def test_plugin_tool_loop_uses_the_same_timeout(env, fake_http, monkeypatch):
    config.update_app_settings({"nonstream_timeout_seconds": 3000})
    body = {"messages": [{"role": "user", "content": "hi"}], "anvil_tools": True}
    rounds = []

    async def fake_run_chat_with_tools(request_body, send):
        rounds.append(await send({"messages": request_body["messages"], "stream": False}))
        return {"choices": [{"message": {"content": "done"}}]}

    from backend.plugins import tools as plugin_tools

    monkeypatch.setattr(plugin_tools, "run_chat_with_tools", fake_run_chat_with_tools)
    monkeypatch.setattr(plugin_tools, "wants_tools", lambda body, headers: True)
    monkeypatch.setattr(v1, "resolve_runtime", lambda model: Runtime())
    monkeypatch.setattr(v1, "unified_router_enabled", lambda: True)

    async def fake_json_body(request):
        return dict(body)


    class Request:
        headers: dict = {}
        client = None
        json = staticmethod(lambda: fake_json_body(None))
    monkeypatch.setattr(v1.switching, "needs_swap", lambda model, overrides: False)
    monkeypatch.setattr(v1.switching, "touch", lambda sid: None)

    reply = asyncio.run(v1._route(Request(), "chat"))
    assert rounds and fake_http.calls
    assert all(call["timeout"] == 3000.0 for call in fake_http.calls)


# ------------------------------------------------------------------------------------- errors
def test_timeout_error_text_is_clear(env, fake_http):
    config.update_app_settings({"nonstream_timeout_seconds": 750})
    fake_http.error = httpx.ReadTimeout("")
    with pytest.raises(HTTPException) as info:
        _proxy()
    assert info.value.status_code == 502
    assert info.value.detail == (
        "Timed out after 750 s waiting for the running instance "
        "(non-streamed request; raise the limit in Settings > Servers & API or use stream: true)"
    )


@pytest.mark.parametrize("exc", [httpx.ConnectTimeout(""), httpx.WriteTimeout(""), httpx.PoolTimeout("")])
def test_other_timeouts_also_get_the_clear_text(env, fake_http, exc):
    fake_http.error = exc
    with pytest.raises(HTTPException) as info:
        _proxy()
    assert info.value.detail.startswith("Timed out after 600 s waiting for the running instance")


def test_connection_errors_keep_their_message(env, fake_http):
    fake_http.error = httpx.ConnectError("All connection attempts failed")
    with pytest.raises(HTTPException) as info:
        _proxy()
    assert info.value.status_code == 502
    assert info.value.detail == "Could not reach the running instance: All connection attempts failed"


def test_empty_connection_error_shows_the_exception_type(env, fake_http):
    fake_http.error = httpx.RemoteProtocolError("")
    with pytest.raises(HTTPException) as info:
        _proxy()
    assert info.value.detail == "Could not reach the running instance: RemoteProtocolError"
