"""Plugin response metadata and inference-route auth."""

import asyncio
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.plugins import chat_meta


def test_response_metadata_json_and_sse():
    state = chat_meta.ChatRequestState()
    token = chat_meta._state.set(state)
    try:
        chat_meta.set_response_metadata("compactor", {"used": 1})
        chat_meta.set_response_metadata("compactor", {"used": 12, "limit": 100})

        async def run():
            payload = await chat_meta.finish_json(
                {"id": "chatcmpl-1", "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}},
                SimpleNamespace(id="srv", model_name="m"),
            )
            assert payload["anvil_metadata"]["compactor"] == {"used": 12, "limit": 100}

            async def upstream():
                yield b'data: {"id":"chatcmpl-1","choices":[{"delta":{"content":"hi"}}]}\n\n'
                yield b"data: [DONE]\n\n"

            pieces = []
            async for piece in chat_meta.finish_sse(upstream()):
                pieces.append(piece.decode() if isinstance(piece, bytes) else piece)
            text = "".join(pieces)
            assert text.index("anvil_metadata") < text.index("data: [DONE]")
            assert '"choices": []' in text or '"choices":[]' in text
            meta_line = [line for line in text.splitlines() if "anvil_metadata" in line][0]
            chunk = json.loads(meta_line[5:].strip())
            assert chunk["object"] == "chat.completion.chunk"
            assert chunk["anvil_metadata"]["compactor"]["used"] == 12
            assert '"content":"hi"' in text or '"content": "hi"' in text

        asyncio.run(run())
    finally:
        chat_meta._state.reset(token)


def test_inference_route_requires_key(monkeypatch):
    from backend import inference_key
    from backend.main import app
    from backend.runner import router as v1

    monkeypatch.setattr(v1, "unified_router_enabled", lambda: True)
    monkeypatch.setattr(inference_key, "is_enabled", lambda: True)
    monkeypatch.setattr(inference_key, "active_key", lambda: "secret-key")
    client = TestClient(app)
    denied = client.get("/v1/plugins/compactor/context")
    assert denied.status_code == 401
    missing = client.get("/v1/plugins/compactor/context", headers={"Authorization": "Bearer secret-key"})
    assert missing.status_code == 404

    from backend.plugins.context import PluginContext

    ctx = PluginContext.__new__(PluginContext)
    key = ctx.conversation_key("local", "chat-1")
    assert key == ctx.conversation_key("local", "chat-1")
    assert key != ctx.conversation_key("other", "chat-1")
