"""Chat completions get the current local time; other servers and opt-outs do not."""

from __future__ import annotations

from datetime import datetime, timezone

from backend import config
from backend.plugins.context import PluginContext
from backend.runner.base import ServerRuntime
from backend.time_context import apply_chat_time, format_time_line


def _store(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_PATH", data / "llm_dash.db")
    config.ensure_layout()


def _chat_runtime() -> ServerRuntime:
    runtime = ServerRuntime(id="chat", name="Chat", status="running", model="/m/chat.gguf", layers=99)
    runtime.kind = "llama"
    runtime.extra_flags = ""
    runtime.detected_capabilities = ["Chat"]
    return runtime


def test_time_line_format_and_injection(tmp_path, monkeypatch):
    _store(tmp_path, monkeypatch)
    when = datetime(2026, 12, 31, 19, 19, tzinfo=timezone.utc)
    line = format_time_line("UTC", when)
    assert line == "Current local time: Thursday 31 December 2026, 19:19 (UTC)."

    runtime = _chat_runtime()
    with_system = apply_chat_time(runtime, {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What time is it?"},
        ],
        "anvil_timezone": "UTC",
    })
    assert with_system["messages"][0]["content"].startswith("Current local time:")
    assert with_system["messages"][0]["content"].endswith("Be brief.")
    assert "anvil_timezone" not in with_system

    without_system = apply_chat_time(runtime, {"messages": [{"role": "user", "content": "Hi"}], "anvil_timezone": "UTC"})
    assert without_system["messages"][0]["role"] == "system"
    assert without_system["messages"][0]["content"].startswith("Current local time:")
    assert without_system["messages"][1]["content"] == "Hi"


def test_time_line_skips_opt_out_duplicates_and_non_chat(tmp_path, monkeypatch):
    _store(tmp_path, monkeypatch)
    runtime = _chat_runtime()
    skipped = apply_chat_time(runtime, {
        "messages": [{"role": "user", "content": "Hi"}],
        "anvil_time_context": False,
    })
    assert skipped["messages"] == [{"role": "user", "content": "Hi"}]

    already = apply_chat_time(runtime, {
        "messages": [{"role": "system", "content": "Current local time: already set."}, {"role": "user", "content": "Hi"}],
    })
    assert already["messages"][0]["content"] == "Current local time: already set."

    embed = _chat_runtime()
    embed.extra_flags = "--embedding"
    embed.detected_capabilities = ["Embedding"]
    untouched = apply_chat_time(embed, {"messages": [{"role": "user", "content": "Hi"}]})
    assert untouched["messages"] == [{"role": "user", "content": "Hi"}]

    config.set_setting("chat_time_context_enabled", "false")
    disabled = apply_chat_time(runtime, {"messages": [{"role": "user", "content": "Hi"}]})
    assert disabled["messages"] == [{"role": "user", "content": "Hi"}]


def test_plugin_chat_passes_time_options(tmp_path, monkeypatch):
    import asyncio

    _store(tmp_path, monkeypatch)
    seen = {}

    async def fake_chat(plugin_id, body):
        seen["plugin"] = plugin_id
        seen["body"] = body
        return {"ok": True}

    monkeypatch.setattr("backend.plugins.bridge.chat", fake_chat)
    ctx = PluginContext.__new__(PluginContext)
    ctx.id = "voice"
    ctx._need = lambda _perm: None
    asyncio.run(ctx.chat([{"role": "user", "content": "Hi"}], time_context=False, timezone="UTC"))
    assert seen["body"]["anvil_time_context"] is False
    assert seen["body"]["anvil_timezone"] == "UTC"
