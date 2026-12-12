"""v1.6.2f: wildcard "default" / "auto" model routing, and no local rpc-server probe while a peer is connected."""

from __future__ import annotations

import time

import pytest
from fastapi import HTTPException

from backend import switching
from backend.cluster import agent, master, store
from backend.runner import manager
import importlib

v1 = importlib.import_module("backend.runner.router")  # backend.runner.router the module (package attr is the APIRouter)
from backend.runner.base import ServerRuntime

WILDCARDS = ["default", "auto", "Default", "AUTO", " Auto ", "DEFAULT"]


@pytest.fixture
def instances():
    saved = {}
    with manager._LOCK:
        saved.update(manager._RUNTIMES)
        manager._RUNTIMES.clear()
    try:
        yield manager._RUNTIMES
    finally:
        with manager._LOCK:
            manager._RUNTIMES.clear()
            manager._RUNTIMES.update(saved)


def _add(runtimes, sid, model, status="running"):
    rt = ServerRuntime(id=sid, kind="llama", status=status, model=f"/models/{model}.gguf", model_name=model)
    runtimes[sid] = rt
    return rt


# --------------------------------------------------------------------------------------------
# 1. wildcard routing
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", WILDCARDS)
def test_wildcard_routes_to_first_active_instance(instances, name):
    first = _add(instances, "srv-cpu", "Qwen3.5-9B")
    _add(instances, "srv-other", "Qwen4-35B-A3B")
    assert v1.resolve_runtime(name) is first
    assert v1.resolve_runtime("") is first
    assert v1.resolve_runtime(None) is first


@pytest.mark.parametrize("name", ["default", "auto"])
def test_wildcard_routes_to_remote_when_nothing_local(instances, monkeypatch, name):
    remote = ServerRuntime(id="remote-1", kind="llama", status="running", model="worker-model")
    monkeypatch.setattr(v1, "_remote_instances", lambda: [remote])
    assert v1.resolve_runtime(name) is remote


@pytest.mark.parametrize("name", ["default", "auto"])
def test_wildcard_with_nothing_running_is_503(instances, monkeypatch, name):
    monkeypatch.setattr(v1, "_remote_instances", lambda: [])
    with pytest.raises(HTTPException) as exc:
        v1.resolve_runtime(name)
    assert exc.value.status_code == 503


def test_named_models_still_route_and_unknown_still_404(instances, monkeypatch):
    monkeypatch.setattr(v1, "_remote_instances", lambda: [])
    _add(instances, "srv-cpu", "Qwen3.5-9B")
    other = _add(instances, "srv-other", "Qwen4-35B-A3B")
    assert v1.resolve_runtime("Qwen4-35B-A3B") is other
    assert v1.resolve_runtime("srv-other") is other
    with pytest.raises(HTTPException) as exc:
        v1.resolve_runtime("defaults")  # only the exact wildcard words are special
    assert exc.value.status_code == 404


# --------------------------------------------------------------------------------------------
# 2. wildcard never swaps
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", WILDCARDS)
def test_wildcard_never_triggers_swap(monkeypatch, name):
    monkeypatch.setattr(switching, "active", lambda: True)
    # Even if the library lookup would match (e.g. a model whose name contains "default").
    monkeypatch.setattr(switching, "serving_runtime", lambda *a, **k: None)
    monkeypatch.setattr(switching, "find_library_model", lambda *a, **k: {"id": "Some-Default-Model"})
    assert switching.needs_swap(name, {}) is False


def test_named_library_model_still_swaps(monkeypatch):
    monkeypatch.setattr(switching, "active", lambda: True)
    monkeypatch.setattr(switching, "serving_runtime", lambda *a, **k: None)
    monkeypatch.setattr(switching, "find_library_model", lambda *a, **k: {"id": "Qwen4-35B-A3B"})
    assert switching.needs_swap("Qwen4-35B-A3B", {}) is True
    monkeypatch.setattr(switching, "active", lambda: False)
    assert switching.needs_swap("Qwen4-35B-A3B", {}) is False


# --------------------------------------------------------------------------------------------
# 3. rpc-server probe skipped while a peer is connected
# --------------------------------------------------------------------------------------------
class _Proc:
    pid = 4242

    def poll(self):
        return None


def _supervisor(monkeypatch, peers, connect="open", started_ago=60.0):
    sup = agent.RpcSupervisor({"rpc_port": 50052})
    sup.proc = _Proc()
    sup.started_at = time.time() - started_ago
    calls = []

    def fake_connect(host, port, timeout=1.0):
        calls.append((host, port))
        return connect

    monkeypatch.setattr(agent, "port_connect_state", fake_connect)
    monkeypatch.setattr(agent, "rpc_established_peers", lambda pid, port: list(peers))
    return sup, calls


def test_probe_skipped_when_peer_connected(monkeypatch):
    sup, calls = _supervisor(monkeypatch, ["192.168.1.143"], connect="refused")
    state = sup.state()
    assert calls == []
    assert state["running"] is True and state["process"] is True
    assert state["in_use"] is True and state["state"] == "in_use"
    assert state["peer"] == "192.168.1.143" and state["peers"] == ["192.168.1.143"]
    assert state["error"] == ""
    assert master.rpc_reports_ready(state) is True


def test_probe_runs_when_no_peer(monkeypatch):
    sup, calls = _supervisor(monkeypatch, [], connect="open")
    state = sup.state()
    assert calls == [("127.0.0.1", 50052)]
    assert state["running"] is True and state["listening"] is True and state["in_use"] is False
    assert state["state"] == "running"


def test_no_probe_when_not_running(monkeypatch):
    sup, calls = _supervisor(monkeypatch, ["192.168.1.143"])
    sup.proc = None
    state = sup.state()
    assert calls == []
    assert state["running"] is False and state["state"] == "down"


def test_worker_with_in_use_report_stays_online():
    now = time.time()
    item = {"id": "w1", "enabled": True, "last_seen": now, "rpc": {"running": True, "in_use": True, "process": True},
            "probe": {"ok": False, "error": "refused"}}
    assert store.status_of(item, now) == "online"


def test_agent_version_bumped():
    assert agent.AGENT_VERSION == "1.3.2"
