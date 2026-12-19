"""v1.8.0l: dashboard Chat routes use the session gate and the unified chat handlers."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from backend import config
from backend.auth import COOKIE_NAME, AuthGuardMiddleware, create_admin, create_session, set_login_required
from backend.main import app as main_app
from backend.runner import router as v1


def test_dashboard_chat_routes_auth_and_delegation(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_PATH", data / "llm_dash.db")

    paths = {getattr(route, "path", "") for route in main_app.routes}
    for route in main_app.routes:
        original = getattr(route, "original_router", None)
        if original is None:
            continue
        paths.update(getattr(child, "path", "") for child in original.routes)
    assert "/api/chat/models" in paths
    assert "/api/chat/completions" in paths

    app = FastAPI()
    app.add_middleware(AuthGuardMiddleware)
    app.include_router(v1.dashboard_chat_router)
    set_login_required(True)

    client = TestClient(app)
    denied_models = client.get("/api/chat/models")
    denied_chat = client.post("/api/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert denied_models.status_code == 401
    assert denied_chat.status_code == 401
    assert denied_models.json()["detail"] == "Authentication required."

    user, _recovery = create_admin("ben", "hunter2xx")
    client.cookies.set(COOKIE_NAME, create_session(user["id"]))

    # The public /v1 router stays off; the dashboard list still comes from the same handler.
    listed = client.get("/api/chat/models")
    assert listed.status_code == 200, listed.text
    assert listed.json()["object"] == "list"
    assert listed.json()["data"] == []

    seen: dict = {}

    def fake_models():
        seen["models"] = True
        return {"object": "list", "data": [{"id": "tiny-chat", "object": "model"}]}

    async def fake_chat(request: Request):
        body = await request.json()
        seen["chat"] = body
        seen["authorization"] = request.headers.get("authorization")
        if body.get("stream"):

            async def gen():
                yield 'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                yield "data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")
        return {"id": "chatcmpl-dash", "choices": [{"message": {"role": "assistant", "content": "Hi"}}]}

    monkeypatch.setattr(v1, "list_unified_models", fake_models)
    monkeypatch.setattr(v1, "unified_chat", fake_chat)

    delegated = client.get("/api/chat/models")
    assert delegated.status_code == 200, delegated.text
    assert delegated.json()["data"][0]["id"] == "tiny-chat"
    assert seen.get("models") is True

    reply = client.post(
        "/api/chat/completions",
        json={"model": "tiny-chat", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert reply.status_code == 200, reply.text
    assert reply.json()["choices"][0]["message"]["content"] == "Hi"
    assert seen["chat"]["messages"][0]["content"] == "hi"
    assert seen["authorization"] is None

    streamed = client.post(
        "/api/chat/completions",
        json={"model": "tiny-chat", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert streamed.status_code == 200, streamed.text
    assert "text/event-stream" in (streamed.headers.get("content-type") or "")
    assert "Hi" in streamed.text
    assert "[DONE]" in streamed.text
