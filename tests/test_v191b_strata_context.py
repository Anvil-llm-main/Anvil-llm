"""v1.9.1b: Strata context-limit 400s are reworded like llama.cpp; other errors pass through."""

from __future__ import annotations

import asyncio
import importlib
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from backend.runner import llama

v1 = importlib.import_module("backend.runner.router")

STRATA_MSG = (
    "request exceeds the context window: the prompt (97556 tokens) leaves 740 of the "
    "98304-token context, fewer than the 1024 an answer needs; Strata never truncates requests."
)
STRATA_JSON = json.dumps({"error": {"type": "invalid_request_error", "message": STRATA_MSG}})
LLAMA_JSON = json.dumps({
    "error": {
        "code": 400,
        "message": "request (518 tokens) exceeds the available context size (512 tokens), try increasing it",
        "type": "exceed_context_size_error",
        "n_prompt_tokens": 518,
        "n_ctx": 512,
    }
})


def _runtime(engine: str):
    return SimpleNamespace(
        id="srv",
        kind="llama",
        status="running",
        emulated=False,
        host="127.0.0.1",
        port=18080,
        model_name="Qwen",
        model="/models/Qwen.gguf",
        name="Server 1",
        config={"engine": engine},
        endpoint="",
    )


def test_reword_strata_context_limit_and_pass_through():
    rewritten = json.loads(llama.forwarded_upstream_detail(_runtime("strata"), 400, STRATA_JSON))
    error = rewritten["error"]
    assert error["code"] == 400
    assert error["type"] == "exceed_context_size_error"
    assert error["n_prompt_tokens"] == 97556
    assert error["n_ctx"] == 98304
    assert "exceeds the available context size" in error["message"]
    assert error["message"].endswith(STRATA_MSG)

    bare = json.loads(llama.forwarded_upstream_detail(_runtime("strata"), 400, "request exceeds the context window"))
    assert "exceeds the available context size" in bare["error"]["message"]
    assert bare["error"]["message"].endswith("request exceeds the context window")
    assert "n_prompt_tokens" not in bare["error"]
    assert "n_ctx" not in bare["error"]

    other = '{"error":{"type":"invalid_request_error","message":"messages is required"}}'
    assert llama.forwarded_upstream_detail(_runtime("strata"), 400, other) == other
    assert llama.forwarded_upstream_detail(_runtime("llama.cpp"), 400, LLAMA_JSON) == LLAMA_JSON
    assert llama.forwarded_upstream_detail(_runtime("qengine"), 400, STRATA_JSON) == STRATA_JSON
    assert llama.forwarded_upstream_detail(_runtime("basalt"), 400, STRATA_JSON) == STRATA_JSON
    assert llama.forwarded_upstream_detail(_runtime("strata"), 503, STRATA_JSON) == STRATA_JSON


class _Resp:
    def __init__(self, status, text):
        self.status_code = status
        self.text = text
        self.headers = {"content-type": "application/json"}

    def json(self):
        return json.loads(self.text)

    async def aread(self):
        return self.text.encode()

    async def aclose(self):
        return None


class _Client:
    body = STRATA_JSON
    status = 400

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, headers=None, timeout=None):
        return _Resp(self.status, self.body)

    def build_request(self, *args, **kwargs):
        return object()

    async def send(self, request, stream=False):
        return _Resp(self.status, self.body)

    async def aclose(self):
        return None


def test_proxy_stream_and_nonstream_keep_http_400(monkeypatch):
    monkeypatch.setattr(v1.httpx, "AsyncClient", _Client)
    runtime = _runtime("strata")
    for stream in (False, True):
        with pytest.raises(HTTPException) as caught:
            asyncio.run(v1._proxy(runtime, "/chat/completions", {"messages": []}, stream=stream))
        assert caught.value.status_code == 400
        payload = json.loads(caught.value.detail)
        assert payload["error"]["type"] == "exceed_context_size_error"
        assert "exceeds the available context size" in payload["error"]["message"]

    llama_runtime = _runtime("llama.cpp")
    _Client.body = LLAMA_JSON
    try:
        with pytest.raises(HTTPException) as caught:
            asyncio.run(v1._proxy(llama_runtime, "/chat/completions", {"messages": []}, stream=True))
        assert caught.value.status_code == 400
        assert caught.value.detail == LLAMA_JSON
    finally:
        _Client.body = STRATA_JSON


def test_per_server_openai_chat_rewords_strata(monkeypatch):
    runtime = _runtime("strata")
    runtime.endpoint = "http://127.0.0.1:18080/v1"

    def fake_post(*args, **kwargs):
        return _Resp(400, STRATA_JSON)

    monkeypatch.setattr(llama.httpx, "post", fake_post)
    with pytest.raises(HTTPException) as caught:
        llama.get_runner().openai_chat(runtime, {"messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert caught.value.status_code == 400
    payload = json.loads(caught.value.detail)
    assert payload["error"]["n_prompt_tokens"] == 97556
    assert payload["error"]["n_ctx"] == 98304
