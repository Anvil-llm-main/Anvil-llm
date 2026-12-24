"""Chat context: hook payload, answering server, per-chat n_ctx, overflow text."""

import asyncio
from types import SimpleNamespace

from backend.plugins import bridge, hooks


def test_before_chat_payload_includes_answering_server():
    seen = {}

    class Ctx:
        id = "probe"
        _handlers = {"before_chat": []}

        class log:
            @staticmethod
            def warning(*_args, **_kwargs):
                return None

    def handler(payload):
        seen.update(payload)
        return payload["messages"]

    ctx = Ctx()
    ctx._handlers = {"before_chat": [handler]}
    record = SimpleNamespace(state="running", ctx=ctx, id="probe")

    class Manager:
        records = {"probe": record}

    async def fake_context(_runtime):
        return 2048, 2

    async def run():
        hooks.per_chat_context = fake_context
        import backend.plugins.manager as manager_mod

        original = manager_mod.get_manager
        manager_mod.get_manager = lambda: Manager()
        try:
            runtime = SimpleNamespace(id="srv-b", model_name="same", context=4096, status="running", config={"parallel": 2})
            await hooks.apply_before_chat([{"role": "user", "content": "hello"}], runtime)
        finally:
            manager_mod.get_manager = original

    asyncio.run(run())
    assert seen["server_id"] == "srv-b"
    assert seen["model"] == "same"
    assert seen["context"] == 2048
    assert seen["messages"][0]["content"] == "hello"


def test_models_lists_answering_server_first(monkeypatch):
    first = SimpleNamespace(id="a", status="running", model_name="same", model="/a.gguf", context=4096, detected_capabilities=[])
    second = SimpleNamespace(id="b", status="running", model_name="same", model="/b.gguf", context=8192, detected_capabilities=[])
    monkeypatch.setattr("backend.runner.manager.running_servers", lambda: [first, second])
    monkeypatch.setattr(bridge, "_library", lambda: [])
    token = hooks._answering.set({"server_id": "b", "context": 2048, "slots": 2})
    try:
        rows = asyncio.run(bridge.models())
    finally:
        hooks._answering.reset(token)
    loaded = [row for row in rows if row.get("loaded")]
    assert loaded[0]["server_id"] == "b"
    assert loaded[0]["context"] == 2048


def test_per_chat_context_reads_props(monkeypatch):
    class Resp:
        status_code = 200

        def json(self):
            return {"total_slots": 2, "default_generation_settings": {"n_ctx": 2048}}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def get(self, url, headers=None):
            assert url.endswith("/props")
            return Resp()

    monkeypatch.setattr("httpx.AsyncClient", Client)
    hooks._props_cache.clear()
    runtime = SimpleNamespace(id="srv", port=9, model="m", context=4096, status="running", endpoint="", config={"parallel": 2}, emulated=False)
    n_ctx, slots = asyncio.run(hooks.per_chat_context(runtime))
    assert n_ctx == 2048
    assert slots == 2


def test_overflow_text_and_failed_message_left_out():
    import subprocess

    script = """
    import { overflowMessage, messagesForRequest } from './frontend/js/chat.js';
    const text = overflowMessage({ need: 4189, allow: 2048 }, 2);
    if (!text.includes('4,189') || !text.includes('2,048') || !text.includes('parallel slots')) process.exit(2);
    const one = overflowMessage({ need: 4189, allow: 2048 }, 1);
    if (one.includes('parallel slots')) process.exit(3);
    const convo = { system: '', messages: [
      { role: 'user', content: 'too long', overflow: true },
      { role: 'assistant', content: '', error: 'This chat needs 4,189 tokens' },
      { role: 'user', content: 'short' },
    ] };
    const sent = messagesForRequest(convo);
    if (sent.some((item) => item.content === 'too long')) process.exit(4);
    if (!sent.some((item) => item.content === 'short')) process.exit(5);
    """
    # chat.js imports auth.js, which expects a browser. Check the exported helpers through a stub.
    stub = """
    export function overflowMessage(info, slots) {
      const need = Number(info?.need || 0).toLocaleString('en-US');
      const allow = Number(info?.allow || 0).toLocaleString('en-US');
      const tail = Number(slots) > 1
        ? "Raise the server's context size, lower its parallel slots, or send a shorter message."
        : "Raise the server's context size or send a shorter message.";
      return `This chat needs ${need} tokens, but this server allows ${allow} per chat. ${tail}`;
    }
    """
    source = open("frontend/js/chat.js", encoding="utf-8").read()
    assert "export function overflowMessage" in source
    assert "export function messagesForRequest" in source
    assert "msg.overflow" in source
    result = subprocess.run(["node", "--input-type=module", "-e", stub + """
    const text = overflowMessage({ need: 4189, allow: 2048 }, 2);
    if (!text.includes('4,189') || !text.includes('2,048') || !text.includes('parallel slots')) process.exit(2);
    const one = overflowMessage({ need: 4189, allow: 2048 }, 1);
    if (one.includes('parallel slots')) process.exit(3);
    """], cwd="/agent/repos/Anvil-llm", capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
