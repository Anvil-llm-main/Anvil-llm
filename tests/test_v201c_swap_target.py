"""A chat model request starts the stopped server configured for it, not the embedding server."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import HTTPException

from backend import config, inflight, servers_store, switching
from backend.runner import manager
from backend.runner.base import ServerRuntime
import licence_testing


def test_stopped_chat_server_starts_and_embedding_stays(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_PATH", data / "llm_dash.db")
    config.ensure_layout()
    licence_testing.grant_pro(type("T", (), {"addCleanup": staticmethod(lambda fn: None)})())

    muse = tmp_path / "Muse-Glimmer-1.5-30B.gguf"
    embed_model = tmp_path / "bge-m3-Q8_0.gguf"
    muse.write_bytes(b"GGUF")
    embed_model.write_bytes(b"GGUF")

    servers_store.upsert_card({
        "id": "muse",
        "name": "Muse",
        "port": 1234,
        "model": str(muse),
        "modelName": muse.name,
        "layers": 99,
        "engine": "llama.cpp",
    })
    servers_store.record_start("muse", {
        "id": "muse", "name": "Muse", "port": 1234, "model": str(muse), "model_name": muse.stem,
        "layers": 99, "context": 4096, "engine": "llama.cpp",
    })
    servers_store.upsert_card({
        "id": "embed",
        "name": "Embeddings",
        "port": 1237,
        "model": str(embed_model),
        "modelName": embed_model.name,
        "layers": 0,
        "extraFlags": "--embedding --device none",
        "engine": "llama.cpp",
    })
    servers_store.record_start("embed", {
        "id": "embed", "name": "Embeddings", "port": 1237, "model": str(embed_model),
        "model_name": embed_model.stem, "layers": 0, "context": 2048, "engine": "llama.cpp",
        "extra_flags": "--embedding --device none",
    })

    stopped = ServerRuntime(id="muse", name="Muse", status="stopped", model=str(muse), model_name=muse.stem, layers=99)
    stopped.config = {"model": str(muse), "layers": 99, "engine": "llama.cpp", "context": 4096, "port": 1234, "name": "Muse"}
    embed = ServerRuntime(
        id="embed", name="Embeddings", status="running", model=str(embed_model), model_name=embed_model.stem,
        layers=0, extra_flags="--embedding --device none",
    )
    embed.config = {
        "model": str(embed_model), "layers": 0, "engine": "llama.cpp", "extra_flags": "--embedding --device none",
        "context": 2048, "port": 1237, "name": "Embeddings",
    }
    embed.detected_capabilities = ["Embedding"]
    with manager._LOCK:
        manager._RUNTIMES["muse"] = stopped
        manager._RUNTIMES["embed"] = embed

    started: list[str] = []

    async def fake_start(server_id, body):
        started.append(server_id)
        runtime = manager.get_runtime(server_id)
        runtime.status = "running"
        runtime.model = body.model
        runtime.model_name = body.model_name or Path(body.model).stem
        runtime.context = body.context
        return {"ok": True, "server": runtime.public()}

    monkeypatch.setattr(switching, "find_library_model", lambda name, rescan=True: {
        "name": "Muse-Glimmer-1.5-30B",
        "path": str(muse),
        "id": "Muse-Glimmer-1.5-30B",
        "size_bytes": 4,
    })
    monkeypatch.setattr(switching, "_check_memory", lambda *a, **k: {"need": 1, "have": 10**12, "evict": []})
    monkeypatch.setattr(manager, "start_server", fake_start)
    monkeypatch.setattr("backend.runner.manager.start_server", fake_start)

    try:
        result = asyncio.run(switching.switch_model("Muse-Glimmer-1.5-30B", reason="test"))
        assert started == ["muse"]
        assert result["server"]["id"] == "muse"
        live = manager.get_runtime("embed")
        assert live.status == "running"
        assert live.model == str(embed_model)
        assert live.model_name == embed_model.stem
    finally:
        with manager._LOCK:
            manager._RUNTIMES.pop("muse", None)
            manager._RUNTIMES.pop("embed", None)
        inflight.reset()


def test_no_chat_target_returns_clear_error(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_PATH", data / "llm_dash.db")
    config.ensure_layout()
    embed = ServerRuntime(
        id="embed-only", name="Embeddings", status="running", model="/m/bge.gguf", model_name="bge",
        layers=0, extra_flags="--embedding --device none",
    )
    embed.detected_capabilities = ["Embedding"]
    embed.config = {"model": "/m/bge.gguf", "layers": 0, "extra_flags": "--embedding --device none"}
    with manager._LOCK:
        manager._RUNTIMES["embed-only"] = embed
    try:
        try:
            switching.pick_instance("", {"name": "Muse", "path": "/m/muse.gguf"})
            raise AssertionError("expected no suitable server")
        except HTTPException as exc:
            assert exc.status_code == 503
            assert "No suitable server" in str(exc.detail)
    finally:
        with manager._LOCK:
            manager._RUNTIMES.pop("embed-only", None)
