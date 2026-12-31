"""v2.0 batch 3: reorder, paused downloads, worker setup and removal."""

import asyncio
import json
from pathlib import Path

from backend import servers_store
from backend.cluster import agent
from backend.marketplace import downloads


def test_reorder_changes_position_only(tmp_path, monkeypatch):
    from backend import config

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "servers.db")
    servers_store.upsert_card({"id": "a", "name": "A", "port": 1234, "model": "a.gguf"}, position=0)
    servers_store.upsert_card({"id": "b", "name": "B", "port": 1235, "model": "b.gguf"}, position=1)
    servers_store.set_order(["b", "a"])
    ordered = [row["id"] for row in servers_store.list_configs()]
    assert ordered == ["b", "a"]
    assert servers_store.get_config("a")["model"] == "a.gguf"


def test_pause_keeps_partial_file(tmp_path, monkeypatch):
    part = tmp_path / "model.part"
    part.write_bytes(b"abc")
    monkeypatch.setattr(downloads, "_paused_store", lambda: tmp_path / "paused.json")
    downloads._JOBS.clear()
    downloads._JOBS["job1"] = {
        "id": "job1",
        "status": "downloading",
        "part_path": str(part),
        "cancel": asyncio.Event(),
        "downloaded_bytes": 3,
        "repo_id": "r",
        "filename": "m.gguf",
        "basename": "m.gguf",
        "target_folder": str(tmp_path),
        "dest_path": str(tmp_path / "m.gguf"),
        "url": "http://example.invalid/m.gguf",
        "total_bytes": 9,
        "source": "huggingface",
        "format": "gguf",
        "key": ("huggingface", "r", "m.gguf"),
    }
    result = asyncio.run(downloads.pause_download("job1"))
    assert result["download"]["status"] == "paused"
    assert part.read_bytes() == b"abc"
    saved = json.loads((tmp_path / "paused.json").read_text())
    assert saved[0]["id"] == "job1"
    downloads._JOBS.clear()


def test_setup_warns_when_ports_are_foreign(monkeypatch):
    monkeypatch.setattr(agent, "worker_process_pids", lambda: [])
    monkeypatch.setattr(agent, "port_open", lambda *a, **k: True)
    monkeypatch.setattr(agent, "_probe_status_page", lambda port: "")
    monkeypatch.setattr(agent, "listening_pids", lambda port: [])
    monkeypatch.setattr(agent, "_proc_cmdline", lambda pid: "nginx")
    monkeypatch.setattr(agent, "stop_rpc_listeners", lambda port: None)
    blocked = agent.stop_stale_workers({"agent_port": 50070, "rpc_port": 50052}, say=lambda *_: None)
    assert blocked and blocked[1] == 1
    assert "50070" in blocked[0] and "50052" in blocked[0]


def test_removed_worker_message():
    page = agent.render_status_page({
        "name": "box",
        "master": "master",
        "master_state": "removed",
        "master_error": "Removed, run setup again.",
        "telemetry": {},
        "rpc": {},
        "local_server": {},
        "agent_version": "1.3.2",
    })
    assert "Removed, run setup again." in page
