"""v1.9.3 reserved second slot."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.runner.base import ServerRuntime  # noqa: E402
from backend.runner import llama  # noqa: E402
from backend import second_slot  # noqa: E402


HELP = {"--kv-unified", "-kvu", "--kv-unified-per-slot", "--parallel", "-np", "--no-cache-idle-slots"}


def _runtime(**cfg) -> ServerRuntime:
    runtime = ServerRuntime(id="s1", name="Chat", port=1235, model="/tmp/m.gguf", context=int(cfg.pop("context", 32768)))
    runtime.config = {"engine": "llama.cpp", "kind": "llama", **cfg}
    runtime.extra_flags = str(cfg.get("extra_flags") or "")
    runtime.status = "running"
    runtime.endpoint = "http://127.0.0.1:1235/v1"
    return runtime


def test_args_unchanged_when_second_slot_off(monkeypatch):
    monkeypatch.setattr("backend.runner.moe.help_flags", lambda binary: HELP)
    runtime = _runtime(parallel=1, second_slot=False)
    command = llama.build_command(Path("/bin/true"), runtime)
    assert "--kv-unified" not in command
    assert "--kv-unified-per-slot" not in command
    assert "--no-cache-idle-slots" not in command
    assert command[command.index("--parallel") + 1] == "1"
    assert runtime.second_slot_active is False


def test_args_when_on_including_two_main_slots(monkeypatch):
    monkeypatch.setattr("backend.runner.moe.help_flags", lambda binary: HELP)
    one = _runtime(parallel=1, second_slot=True, second_slot_size=2048, context=32768)
    command = llama.build_command(Path("/bin/true"), one)
    assert command[command.index("--parallel") + 1] == "2"
    assert "--kv-unified" in command
    assert command[command.index("--kv-unified-per-slot") + 1] == "30720"
    assert "--no-cache-idle-slots" in command
    assert one.second_slot_active is True
    assert one.second_slot_id == 1

    two = _runtime(parallel=2, second_slot=True, second_slot_size=2048, context=32768)
    command = llama.build_command(Path("/bin/true"), two)
    assert command[command.index("--parallel") + 1] == "3"
    assert command[command.index("--kv-unified-per-slot") + 1] == "15360"
    assert two.second_slot_id == 2

    extra = _runtime(
        parallel=1, second_slot=True, second_slot_size=2048, context=32768,
        extra_flags="--parallel 4 --kv-unified --kv-unified-per-slot 100",
    )
    extra.extra_flags = "--parallel 4 --kv-unified --kv-unified-per-slot 100"
    command = llama.build_command(Path("/bin/true"), extra)
    assert command.count("--parallel") == 1
    assert command.count("--kv-unified") == 1
    assert command.count("--kv-unified-per-slot") == 1


def test_unsupported_build_starts_without_second_slot(monkeypatch):
    monkeypatch.setattr("backend.runner.moe.help_flags", lambda binary: {"--parallel"})
    runtime = _runtime(parallel=1, second_slot=True, second_slot_size=2048)
    command = llama.build_command(Path("/bin/true"), runtime)
    assert "--kv-unified" not in command
    assert runtime.second_slot_active is False
    assert "without a second slot" in runtime.second_slot_note


def test_context_too_small_refuses_start(monkeypatch):
    monkeypatch.setattr("backend.runner.moe.help_flags", lambda binary: HELP)
    runtime = _runtime(parallel=1, second_slot=True, second_slot_size=2048, context=2048)
    with pytest.raises(HTTPException) as caught:
        llama.build_command(Path("/bin/true"), runtime)
    assert "too small" in str(caught.value.detail)


def test_pinning_both_ways_and_client_id_slot():
    runtime = _runtime(parallel=1, second_slot=True, second_slot_size=2048)
    runtime.second_slot_active = True
    runtime.second_slot_id = 1
    runtime.second_slot_tokens = 2048
    runtime.second_slot_main = 1

    async def fake_slots(_runtime):
        return [{"id": 0, "is_processing": False}, {"id": 1, "is_processing": False}]

    async def run():
        with mock.patch.object(second_slot, "_slots", fake_slots):
            main = await second_slot.prepare_request(runtime, {"messages": [], "id_slot": 1}, "/chat/completions")
            assert main["id_slot"] == 0
            token = second_slot.bind_request(True)
            try:
                with mock.patch.object(second_slot, "count_prompt_tokens", mock.AsyncMock(return_value=20)):
                    pinned = await second_slot.prepare_request(
                        runtime, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 512}, "/chat/completions",
                    )
                assert pinned["id_slot"] == 1
                assert pinned["max_tokens"] == 512
            finally:
                second_slot.release(runtime)
                second_slot.reset_request(token)

    asyncio.run(run())


def test_oversize_second_slot_prompt():
    runtime = _runtime(second_slot=True, second_slot_size=2048)
    runtime.second_slot_active = True
    runtime.second_slot_id = 1
    runtime.second_slot_tokens = 2048
    runtime.second_slot_main = 1

    async def run():
        token = second_slot.bind_request(True)
        try:
            with mock.patch.object(second_slot, "count_prompt_tokens", mock.AsyncMock(return_value=2048)):
                with pytest.raises(HTTPException) as caught:
                    await second_slot.prepare_request(runtime, {"messages": [{"role": "user", "content": "x"}]}, "/chat/completions")
            detail = caught.value.detail
            assert detail["error"]["type"] == "second_slot_prompt_too_large"
        finally:
            second_slot.reset_request(token)
            second_slot.release(runtime)

    asyncio.run(run())


def test_fallback_without_second_slot_and_plugin_status():
    runtime = _runtime(second_slot=False)
    status = second_slot.public_status(runtime)
    assert status == {"available": False, "size": 0, "server_id": "s1", "reason": "no second slot"}

    runtime.second_slot_active = True
    runtime.second_slot_id = 1
    runtime.second_slot_tokens = 2048
    ready = second_slot.public_status(runtime)
    assert ready["available"] is True and ready["size"] == 2048

    other = _runtime(engine="strata", second_slot=True)
    assert second_slot.public_status(other)["reason"] == "no second slot"

    async def run():
        token = second_slot.bind_request(True)
        try:
            body = await second_slot.prepare_request(runtime=_runtime(second_slot=False), body={"messages": [], "id_slot": 3}, path="/chat/completions")
            assert body.get("id_slot") == 3
        finally:
            second_slot.reset_request(token)

    asyncio.run(run())


def test_second_slot_request_waits_for_the_first():
    runtime = _runtime(second_slot=True)
    runtime.second_slot_active = True
    runtime.second_slot_id = 1
    runtime.second_slot_tokens = 2048
    order: list[str] = []

    async def run():
        async def one(name: str):
            token = second_slot.bind_request(True)
            try:
                with mock.patch.object(second_slot, "count_prompt_tokens", mock.AsyncMock(return_value=8)):
                    await second_slot.prepare_request(runtime, {"messages": []}, "/chat/completions")
                order.append(name + "-in")
                await asyncio.sleep(0.05)
                order.append(name + "-out")
            finally:
                second_slot.release(runtime)
                second_slot.reset_request(token)

        first = asyncio.create_task(one("a"))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(one("b"))
        await asyncio.gather(first, second)

    asyncio.run(run())
    assert order == ["a-in", "a-out", "b-in", "b-out"]


def test_settings_and_preset_round_trip_including_old_database():
    from backend import config, presets, servers_store
    from backend.runner.manager import ServerStartBody

    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        db = data / "llm_dash.db"
        with mock.patch.object(config, "DATA_DIR", data), mock.patch.object(config, "DB_PATH", db):
            conn = sqlite3.connect(str(db))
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
                "INSERT INTO server_configs (id, name, card, start_payload) VALUES ('old', 'Old', ?, '{}')",
                ('{"id":"old","name":"Old","context":32768}',),
            )
            conn.commit()
            conn.close()
            servers_store.init_schema(sqlite3.connect(str(db)))
            loaded = servers_store.get_config("old")
            assert loaded is not None
            assert "secondSlot" not in (loaded["card"] or {})
            body = ServerStartBody(second_slot=True, second_slot_size=2048, context=32768)
            assert body.second_slot is True and body.second_slot_size == 2048
            servers_store.upsert_card({"id": "old", "name": "Old", "secondSlot": True, "secondSlotSize": 3072, "context": 32768})
            again = servers_store.get_config("old")
            assert again["card"]["secondSlot"] is True
            assert again["card"]["secondSlotSize"] == 3072
            saved = presets.clean_values({"second_slot": True, "second_slot_size": 2048, "context": 32768})
            assert saved["second_slot"] is True
            assert saved["second_slot_size"] == 2048


def test_client_key_cannot_take_second_slot_and_fingerprint_off_matches_beta():
    import hashlib
    import json

    from backend import inflight, kv_cache

    runtime = _runtime(parallel=2, second_slot=True, second_slot_size=2048)
    runtime.second_slot_active = True
    runtime.second_slot_id = 2
    runtime.second_slot_tokens = 2048
    runtime.second_slot_main = 2

    async def fake_slots(_runtime):
        return [{"id": 0, "is_processing": False}, {"id": 1, "is_processing": False}, {"id": 2, "is_processing": False}]

    async def run():
        with mock.patch.object(second_slot, "_slots", fake_slots), mock.patch.object(
            second_slot, "count_prompt_tokens", mock.AsyncMock(return_value=5)
        ):
            second_slot._RECENT_MAIN.clear()
            first = await second_slot.prepare_request(
                runtime, {"messages": [], "_anvil_second_slot": True, "second_slot": True}, "/chat/completions"
            )
            second = await second_slot.prepare_request(runtime, {"messages": []}, "/chat/completions")
            assert first["id_slot"] in (0, 1) and second["id_slot"] in (0, 1)
            assert first["id_slot"] != second["id_slot"]
            assert "_anvil_second_slot" not in first and "second_slot" not in first
            assert not second_slot._lock_for("s1").locked()

    asyncio.run(run())

    off = _runtime(parallel=1, second_slot=False, second_slot_size=2048)
    cfg = off.config
    model = Path(str(off.model))
    beta_payload = {
        "model": str(model), "build": "", "context": 32768,
        "cache_k": cfg.get("cache_type_k_q8"), "cache_v": cfg.get("cache_type_v_q8"), "parallel": 1,
    }
    beta = hashlib.sha256(json.dumps(beta_payload, sort_keys=True, default=str).encode()).hexdigest()
    assert kv_cache.fingerprint(off) == beta
    runtime.config["second_slot_size"] = 2048
    assert kv_cache.fingerprint(runtime) != beta

    inflight.reset()
    inflight.begin("/v1/chat/completions", runtime=runtime, second_slot=True)
    assert "s1" in inflight.busy_instances()
    inflight.reset()


def test_cancelled_second_slot_request_frees_the_lock():
    runtime = _runtime(second_slot=True)
    runtime.second_slot_active = True
    runtime.second_slot_id = 1
    runtime.second_slot_tokens = 2048

    async def run():
        started = asyncio.Event()

        async def slow_count(*_args, **_kwargs):
            started.set()
            await asyncio.sleep(10)
            return 5

        async def call():
            token = second_slot.bind_request(True)
            try:
                await second_slot.prepare_request(runtime, {"messages": []}, "/chat/completions")
            finally:
                second_slot.reset_request(token)

        with mock.patch.object(second_slot, "count_prompt_tokens", slow_count):
            task = asyncio.create_task(call())
            await started.wait()
            assert second_slot._lock_for("s1").locked()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        assert not second_slot._lock_for("s1").locked()

    asyncio.run(run())
