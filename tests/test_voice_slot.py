"""Voice slot split: launch flags, pinning, prompt fit, settings."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from unittest import mock

import pytest
from fastapi import HTTPException

from backend.runner.base import ServerRuntime
from backend.runner import llama
from backend import voice_slot


ROOT = Path(__file__).resolve().parents[1]
HELP = {"--kv-unified", "-kvu", "--kv-unified-per-slot", "--parallel", "-np", "--no-cache-idle-slots", "--cache-idle-slots"}


def _runtime(**cfg) -> ServerRuntime:
    runtime = ServerRuntime(id="voice-srv", name="Voice", port=18080, model="/tmp/m.gguf", context=int(cfg.pop("context", 32768)))
    runtime.extra_flags = str(cfg.pop("extra_flags", "") or "")
    runtime.config = {"engine": "llama.cpp", "kind": "llama", **cfg}
    runtime.kind = "llama"
    runtime.status = "running"
    runtime.endpoint = "http://127.0.0.1:18080/v1"
    return runtime


def test_args_unchanged_when_off(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    runtime = _runtime(parallel=1, voice_slot=False)
    runtime.model = str(model)
    with mock.patch("backend.runner.moe.help_flags", return_value=HELP):
        command = llama.build_command(Path("/bin/true"), runtime)
    assert "--kv-unified" not in command
    assert "--kv-unified-per-slot" not in command
    assert "--no-cache-idle-slots" not in command
    assert command[command.index("--parallel") + 1] == "1"


def test_args_when_on_one_and_two_main_slots(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    one = _runtime(parallel=1, voice_slot=True, voice_slot_tokens=2048, context=32768)
    one.model = str(model)
    two = _runtime(parallel=2, voice_slot=True, voice_slot_tokens=2048, context=32768)
    two.model = str(model)
    with mock.patch("backend.runner.moe.help_flags", return_value=HELP):
        cmd1 = llama.build_command(Path("/bin/true"), one)
        cmd2 = llama.build_command(Path("/bin/true"), two)
    assert cmd1[cmd1.index("--parallel") + 1] == "2"
    assert "--kv-unified" in cmd1
    assert cmd1[cmd1.index("--kv-unified-per-slot") + 1] == "30720"
    assert cmd1.count("--parallel") == 1
    assert cmd2[cmd2.index("--parallel") + 1] == "3"
    assert cmd2[cmd2.index("--kv-unified-per-slot") + 1] == "15360"


def test_extra_flags_do_not_duplicate_or_crash(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    runtime = _runtime(
        parallel=1,
        voice_slot=True,
        voice_slot_tokens=2048,
        extra_flags="--parallel 2 --kv-unified --kv-unified-per-slot 20000",
    )
    runtime.model = str(model)
    with mock.patch("backend.runner.moe.help_flags", return_value=HELP):
        command = llama.build_command(Path("/bin/true"), runtime)
    assert command.count("--parallel") == 1
    assert command.count("--kv-unified") == 1
    assert command.count("--kv-unified-per-slot") == 1


def test_unsupported_build_starts_without_voice_flags(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    runtime = _runtime(parallel=1, voice_slot=True, voice_slot_tokens=2048)
    runtime.model = str(model)
    with mock.patch("backend.runner.moe.help_flags", return_value={"--parallel", "-np"}):
        command = llama.build_command(Path("/bin/true"), runtime)
    assert "--kv-unified" not in command
    assert "--kv-unified-per-slot" not in command
    assert voice_slot.UNSUPPORTED_NOTE in str(runtime.config.get("_voice_note") or "")


def test_context_too_small_refuses_start(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    runtime = _runtime(parallel=1, voice_slot=True, voice_slot_tokens=2048, context=2048)
    runtime.model = str(model)
    with mock.patch("backend.runner.moe.help_flags", return_value=HELP):
        with pytest.raises(HTTPException) as caught:
            llama.build_command(Path("/bin/true"), runtime)
    assert "too small" in str(caught.value.detail)


def test_pinning_both_ways_and_client_id_slot():
    runtime = _runtime(voice_slot=True, voice_slot_tokens=2048, parallel=1)
    runtime.config["_voice_slot_id"] = 1
    runtime.config["_voice_tokens"] = 2048
    slots = [{"id": 0, "is_processing": False}, {"id": 1, "is_processing": False}]

    async def fake_slots(_runtime):
        return slots

    async def fake_count(_runtime, _body):
        return 20

    async def run():
        with mock.patch.object(voice_slot, "_slots", fake_slots), mock.patch.object(voice_slot, "count_prompt_tokens", fake_count):
            token = voice_slot.bind_voice(True)
            try:
                voiced = await voice_slot.prepare(runtime, "/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "id_slot": 0})
            finally:
                voice_slot.reset_voice(token)
                voice_slot.release(runtime)
            chat = await voice_slot.prepare(runtime, "/chat/completions", {"messages": [{"role": "user", "content": "hello"}], "id_slot": 1})
            return voiced, chat

    voiced, chat = asyncio.run(run())
    assert voiced["id_slot"] == 1
    assert chat["id_slot"] == 0


def test_oversize_voice_prompt():
    runtime = _runtime(voice_slot=True)
    runtime.config["_voice_slot_id"] = 1
    runtime.config["_voice_tokens"] = 2048

    async def fake_count(_runtime, _body):
        return 2048

    async def run():
        token = voice_slot.bind_voice(True)
        try:
            with mock.patch.object(voice_slot, "count_prompt_tokens", fake_count):
                await voice_slot.prepare(runtime, "/chat/completions", {"messages": [{"role": "user", "content": "x" * 100}], "max_tokens": 16})
        finally:
            voice_slot.reset_voice(token)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(run())
    detail = caught.value.detail
    assert caught.value.status_code == 400
    assert detail["type"] == "voice_slot_prompt_too_long"
    assert "voice_slot_prompt_too_long" in detail["message"]


def test_voice_falls_back_when_no_slot():
    runtime = _runtime(voice_slot=False)
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "id_slot": 0}

    async def run():
        token = voice_slot.bind_voice(True)
        try:
            return await voice_slot.prepare(runtime, "/chat/completions", body)
        finally:
            voice_slot.reset_voice(token)

    out = asyncio.run(run())
    assert out["id_slot"] == 0
    assert out["max_tokens"] == 32
    assert "_anvil_voice" not in out


def test_fit_lowers_max_tokens():
    out = voice_slot.fit_voice_body({"max_tokens": 512}, 2000, 2048)
    assert out["max_tokens"] == 48


def test_settings_and_preset_round_trip(tmp_path, monkeypatch):
    from backend import config, presets, servers_store
    from backend.runner.manager import ServerStartBody

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "llm_dash.db")
    body = ServerStartBody(voice_slot=True, voice_slot_tokens=2048, context=32768, parallel=1)
    assert body.voice_slot is True
    assert body.voice_slot_tokens == 2048
    cleaned = presets.clean_values({"voice_slot": True, "voice_slot_tokens": 2048, "context": 32768})
    assert cleaned["voice_slot"] is True
    assert cleaned["voice_slot_tokens"] == 2048

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute(
        """CREATE TABLE server_configs (
            id TEXT PRIMARY KEY, position INTEGER NOT NULL DEFAULT 0, name TEXT NOT NULL DEFAULT '',
            port INTEGER NOT NULL DEFAULT 1234, model TEXT NOT NULL DEFAULT '', standby_model TEXT NOT NULL DEFAULT '',
            ctx_size INTEGER NOT NULL DEFAULT 0, gpu_layers INTEGER NOT NULL DEFAULT 0, threads INTEGER NOT NULL DEFAULT 0,
            temp REAL NOT NULL DEFAULT 0.7, extra_flags TEXT NOT NULL DEFAULT '', lan_bind INTEGER NOT NULL DEFAULT 0,
            enabled_capabilities TEXT NOT NULL DEFAULT '{}', desired_running INTEGER NOT NULL DEFAULT 0,
            card TEXT NOT NULL DEFAULT '{}', start_payload TEXT NOT NULL DEFAULT '{}', updated_at REAL NOT NULL DEFAULT 0
        )"""
    )
    conn.execute(
        "INSERT INTO server_configs (id, name, card, start_payload) VALUES (?, ?, ?, ?)",
        ("srv-1", "Main", json.dumps({"id": "srv-1", "name": "Main", "context": 32768, "parallelSlots": 1}), "{}"),
    )
    conn.commit()
    servers_store.init_schema(conn)
    card = json.loads(conn.execute("SELECT card FROM server_configs WHERE id = 'srv-1'").fetchone()[0])
    card["voiceSlot"] = True
    card["voiceSlotTokens"] = 3072
    conn.execute("UPDATE server_configs SET card = ? WHERE id = 'srv-1'", (json.dumps(card),))
    conn.commit()
    loaded = json.loads(conn.execute("SELECT card FROM server_configs WHERE id = 'srv-1'").fetchone()[0])
    conn.close()
    assert loaded["voiceSlot"] is True
    assert loaded["voiceSlotTokens"] == 3072
    assert loaded["context"] == 32768


def test_plugin_chat_accepts_voice_kwarg():
    import inspect
    from backend.plugins.context import PluginContext

    params = inspect.signature(PluginContext.chat).parameters
    assert "voice" in params
    source = (ROOT / "docs/PLUGIN_TOOLS.md").read_text()
    assert "voice=True" in source
    assert "voice_slot_prompt_too_long" in source
