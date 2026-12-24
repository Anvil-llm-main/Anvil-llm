"""v1.5.9 / Stage 4c-5: Cluster Control — worker join/leave, health + telemetry, llama.cpp RPC
launch, /v1 routing to worker endpoints, failure handling, and the Pro gate. Workers are mocked
(fake rpc-server sockets, fake master / OpenAI servers). Pro is granted the way a customer gets
it: a signed licence key (throwaway test key pair, tests/licence_testing.py)."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from tests.test_v155 import APP, INDEX, ROOT, _Isolated

CLUSTER_JS = (ROOT / "frontend" / "js" / "cluster.js").read_text()


# ---------------------------------------------------------------------------------------
# helpers: mock workers
# ---------------------------------------------------------------------------------------
class FakeRpcServer:
    """Accepts and drops TCP connections, like an idle rpc-server."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.accepted = 0
        self._stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.accepted += 1
            conn.close()

    def close(self):
        self._stop = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)  # wakes the blocked accept()
        except OSError:
            pass
        self.sock.close()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _Cleanups:
    """unittest-style addCleanup for licence_testing.grant_pro inside pytest fixtures."""

    def __init__(self):
        self.calls = []

    def addCleanup(self, fn, *args):  # noqa: N802
        self.calls.append((fn, args))

    def run(self):
        for fn, args in reversed(self.calls):
            fn(*args)


def _cluster_fixture(monkeypatch, *, pro: bool):
    monkeypatch.setenv("ANVIL_CLUSTER_PROBE_TIMEOUT", "0.5")
    cleanups = _Cleanups()
    with _Isolated() as iso:
        from backend.cluster import master, store
        from backend.main import app
        from backend.runner import manager

        store.reset_cache()
        master._LAST_STATUS.clear()
        master._EVENTS.clear()
        master._FAILOVER_TRIES.clear()
        master._HEALTH_FAILS.clear()
        master._SEEN_LOG_TS.clear()
        master._REJOIN_NOTIFIED.clear()
        master._RECOVERING.clear()
        monkeypatch.setattr(master, "master_llama_build", lambda: "b6123")
        if pro:
            from tests.licence_testing import grant_pro

            grant_pro(cleanups)
        iso.client = TestClient(app)
        iso.store = store
        iso.master = master
        try:
            assert iso.client.get("/api/license").json()["features"]["cluster_control"] is pro
            yield iso
        finally:
            for key in [k for k in manager._RUNTIMES if k.startswith("clu-")]:
                manager._RUNTIMES.pop(key, None)
            store.reset_cache()
            cleanups.run()


@pytest.fixture
def cluster(monkeypatch):
    yield from _cluster_fixture(monkeypatch, pro=True)


@pytest.fixture
def free_cluster(monkeypatch):
    yield from _cluster_fixture(monkeypatch, pro=False)


def _join(client, store, *, name="gpu-box", host="127.0.0.1", rpc_port=50052, token=None):
    res = client.post("/api/cluster/join", json={
        "token": token or store.join_token(), "name": name, "host": host, "rpc_port": rpc_port,
        "agent_port": 50070, "machine_id": name, "info": {"cpu_count": 16, "ram_total": 64 * 1024 ** 3, "gpus": [{"name": "RTX 3090", "vram_total": 24 * 1024 ** 3}]},
    })
    assert res.status_code == 200, res.text
    return res.json()


def _hb(client, joined, **payload):
    return client.post("/api/cluster/heartbeat", json=payload, headers={
        "X-Anvil-Worker": joined["worker_id"], "Authorization": f"Bearer {joined['secret']}",
    })


# ---------------------------------------------------------------------------------------
# 1. join / heartbeat / leave
# ---------------------------------------------------------------------------------------
def test_join_heartbeat_leave_flow(cluster):
    client, store = cluster.client, cluster.store
    assert client.post("/api/cluster/join", json={"token": "anvj_wrong-token-123", "name": "x"}).status_code == 403
    joined = _join(client, store)
    assert joined["worker_id"].startswith("w-") and joined["secret"].startswith("anvw_")
    assert joined["llama_build"] == "b6123" and joined["heartbeat_interval"] > 0
    # The secret is never stored in plain text.
    raw = (Path(cluster.data) / "cluster" / "workers.json").read_text()
    assert joined["secret"] not in raw
    assert (Path(cluster.data) / "cluster" / "workers.json").stat().st_mode & 0o077 == 0

    res = _hb(client, joined, telemetry={"cpu_percent": 12.5, "ram_used": 8 * 1024 ** 3, "ram_total": 64 * 1024 ** 3, "gpus": [{"name": "RTX 3090", "util": 40, "vram_used": 1, "vram_total": 2}]},
              rpc={"running": True, "port": 50052, "build": "b6123"})
    assert res.status_code == 200 and res.json()["enabled"] is True
    state = client.get("/api/cluster").json()
    assert state["pro"] is True and state["feature"] == "cluster_control"
    (worker,) = state["workers"]
    assert worker["name"] == "gpu-box" and worker["status"] == "online"
    assert worker["telemetry"]["cpu_percent"] == 12.5 and worker["rpc_endpoint"] == "127.0.0.1:50052"
    assert worker["build_mismatch"] is False and "secret_hash" not in worker

    # Wrong secret → 401; re-join from the same machine replaces the secret, keeps the id.
    bad = client.post("/api/cluster/heartbeat", json={}, headers={"X-Anvil-Worker": joined["worker_id"], "Authorization": "Bearer nope"})
    assert bad.status_code == 401
    again = _join(client, store)
    assert again["worker_id"] == joined["worker_id"] and again["secret"] != joined["secret"]
    assert _hb(client, joined).status_code == 401
    assert len(client.get("/api/cluster").json()["workers"]) == 1

    # Leave: worker removed; a further heartbeat is told it was removed (404).
    res = client.post("/api/cluster/leave", headers={"X-Anvil-Worker": again["worker_id"], "Authorization": f"Bearer {again['secret']}"})
    assert res.status_code == 200
    assert client.get("/api/cluster").json()["workers"] == []
    gone = _hb(client, again)
    assert gone.status_code == 404 and gone.json()["detail"]["removed"] is True


def test_token_rotation_and_join_command(cluster):
    client, store = cluster.client, cluster.store
    old = client.get("/api/cluster/token").json()["token"]
    assert old.startswith("anvj_") and client.get("/api/cluster").json()["join_token_masked"] != old
    new = client.post("/api/cluster/token/rotate").json()["token"]
    assert new != old
    assert client.post("/api/cluster/join", json={"token": old, "name": "x"}).status_code == 403
    _join(client, store, token=new)
    data = client.get("/api/cluster/join-command", params={"master": "https://192.168.1.143"}).json()
    cmd = data["command"]
    assert "https://192.168.1.143/cluster/anvil-worker.sh" in cmd and f"--token {new}" in cmd
    assert "sha256sum -c" in cmd and "| sudo bash" not in cmd
    win = data["windows_command"]
    assert "Set-ExecutionPolicy -Scope Process Bypass" in win
    assert win.strip().startswith("Set-ExecutionPolicy")
    assert "powershell -NoProfile -ExecutionPolicy Bypass -Command" not in win
    assert "$m=" in win and "$d=Join-Path $env:USERPROFILE 'Anvil-Worker'" in win and "$env:TEMP" not in win
    assert "'anvil-worker.bat','anvil-worker.ps1'" in win and "Set-Location -LiteralPath $d" in win
    assert "anvil-worker.ps1" in win and f"-Token '{new}'" in win and "Get-FileHash" in win and "192.168.1.143" in win
    cmd = data["windows_cmd_command"]
    assert cmd.startswith("powershell -NoProfile -ExecutionPolicy Bypass -Command")
    assert "anvil-worker.ps1" in cmd and f"-Token '{new}'" in cmd and "Get-FileHash" in cmd
    assert client.get("/api/cluster/join-command", params={"master": "javascript:alert(1)"}).status_code == 400


def test_worker_endpoints_are_public_but_admin_api_is_not():
    from backend.auth import is_public_path

    for path in ("/api/cluster/join", "/api/cluster/heartbeat", "/api/cluster/leave", "/cluster/anvil-worker.sh", "/cluster/anvil_worker.py", "/cluster/anvil-worker.ps1", "/cluster/anvil-worker.bat"):
        assert is_public_path(path), path
    for path in ("/api/cluster", "/api/cluster/token", "/api/cluster/token/rotate", "/api/cluster/workers/w-1"):
        assert not is_public_path(path), path


def test_agent_files_served(cluster):
    res = cluster.client.get("/cluster/anvil-worker.sh")
    assert res.status_code == 200 and "anvil_worker.py" in res.text and "set -euo pipefail" in res.text
    res = cluster.client.get("/cluster/anvil-worker.ps1")
    assert res.status_code == 200 and "Anvil-Worker" in res.text and "LOCALAPPDATA" in res.text
    res = cluster.client.get("/cluster/anvil-worker.bat")
    assert res.status_code == 200 and "anvil-worker.ps1" in res.text
    res = cluster.client.get("/cluster/anvil_worker.py")
    assert res.status_code == 200 and "AGENT_VERSION" in res.text
    # The agent is stdlib only (a worker needs nothing but Python 3).
    import ast

    tree = ast.parse(res.text)
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported - set(sys.stdlib_module_names)


# ---------------------------------------------------------------------------------------
# 2. health states
# ---------------------------------------------------------------------------------------
def test_status_transitions(cluster, monkeypatch):
    store = cluster.store
    monkeypatch.setenv("ANVIL_CLUSTER_STALE_AFTER", "30")
    monkeypatch.setenv("ANVIL_CLUSTER_OFFLINE_AFTER", "60")
    joined = _join(cluster.client, store)
    item = store.get_worker(joined["worker_id"])
    now = time.time()
    assert store.status_of(item, now) == "online"
    assert store.status_of({**item, "last_seen": now - 45}, now) == "stale"
    assert store.status_of({**item, "last_seen": now - 120}, now) == "offline"
    assert store.status_of({**item, "rpc": {"running": False}}, now) == "degraded"
    assert store.status_of({**item, "probe": {"ok": False}}, now) == "degraded"
    assert store.status_of({**item, "enabled": False}, now) == "disabled"
    res = cluster.client.patch(f"/api/cluster/workers/{joined['worker_id']}", json={"enabled": False, "name": "Big <GPU>"})
    assert res.json()["worker"]["status"] == "disabled" and res.json()["worker"]["name"] == "Big GPU"


def test_build_mismatch_flagged(cluster):
    joined = _join(cluster.client, cluster.store)
    _hb(cluster.client, joined, rpc={"running": True, "build": "b5000"})
    (worker,) = cluster.client.get("/api/cluster").json()["workers"]
    assert worker["build_mismatch"] is True
    assert worker["status"] == "mismatch"


def test_probe_endpoint(cluster):
    rpc = FakeRpcServer()
    try:
        joined = _join(cluster.client, cluster.store, rpc_port=rpc.port)
        res = cluster.client.post(f"/api/cluster/workers/{joined['worker_id']}/probe").json()
        assert res["ok"] is True and res["probe"]["latency_ms"] >= 0
    finally:
        rpc.close()
    res = cluster.client.post(f"/api/cluster/workers/{joined['worker_id']}/probe").json()
    assert res["ok"] is False and res["probe"]["error"]
    assert cluster.client.post("/api/cluster/workers/w-missing/probe").status_code == 404


# ---------------------------------------------------------------------------------------
# 3. RPC launch: endpoint selection + llama-server command
# ---------------------------------------------------------------------------------------
def _runtime(ids, policy="skip", **extra):
    from backend.runner.base import ServerRuntime

    return ServerRuntime(id="clu-srv", name="Big model", model="/nonexistent/model.gguf", layers=0,
                         config={"rpc_workers": ids, "rpc_policy": policy, **extra})


def test_resolve_rpc_endpoints_skip_and_fail(cluster):
    store, master = cluster.store, cluster.master
    up = FakeRpcServer()
    try:
        a = _join(cluster.client, store, name="a", rpc_port=up.port)
        _hb(cluster.client, a, rpc={"running": True})
        b = _join(cluster.client, store, name="b", rpc_port=free_port())  # nothing listening
        c = _join(cluster.client, store, name="c", rpc_port=50999, host="127.0.0.2")
        store.update(c["worker_id"], {"last_seen": time.time() - 3600})  # offline
        ids = [a["worker_id"], b["worker_id"], c["worker_id"], "w-gone"]

        runtime = _runtime(ids)
        endpoints = asyncio.run(master.resolve_rpc_endpoints(runtime))
        assert endpoints == [f"127.0.0.1:{up.port}"]
        assert runtime.rpc_workers == [a["worker_id"]]
        assert set(runtime.rpc_skipped) == {b["worker_id"], c["worker_id"], "w-gone"}
        assert runtime.public()["rpc_endpoints"] == endpoints

        with pytest.raises(HTTPException) as exc:
            asyncio.run(master.resolve_rpc_endpoints(_runtime(ids, "fail")))
        assert exc.value.status_code == 503 and "policy: fail" in exc.value.detail and "offline" in exc.value.detail
        # All good → "fail" policy starts normally.
        assert asyncio.run(master.resolve_rpc_endpoints(_runtime([a["worker_id"]], "fail"))) == [f"127.0.0.1:{up.port}"]
        # A worker reporting rpc-server down is skipped without a probe.
        _hb(cluster.client, a, rpc={"running": False, "error": "crashed"})
        runtime = _runtime([a["worker_id"]])
        assert asyncio.run(master.resolve_rpc_endpoints(runtime)) == [] and runtime.rpc_skipped == [a["worker_id"]]
    finally:
        up.close()


def test_build_command_adds_rpc(monkeypatch, tmp_path):
    from backend.runner import llama, moe

    monkeypatch.setattr(llama, "host_has_gpu", lambda: False)
    monkeypatch.setattr(moe, "help_flags", lambda binary: {"--model", "--rpc"})
    runtime = _runtime(["w-1"])
    plain = llama.build_command(Path("/bin/true"), runtime)
    assert "--rpc" not in plain and plain[plain.index("--n-gpu-layers") + 1] == "0"
    runtime.rpc_endpoints = ["192.168.1.50:50052", "192.168.1.51:50052"]
    cmd = llama.build_command(Path("/bin/true"), runtime)
    assert cmd[cmd.index("--rpc") + 1] == "192.168.1.50:50052,192.168.1.51:50052"
    # CPU-only master: layers must still be offloaded so they land on the RPC workers.
    assert cmd[cmd.index("--n-gpu-layers") + 1] == "999"
    runtime.layers = 20
    cmd = llama.build_command(Path("/bin/true"), runtime)
    assert cmd[cmd.index("--n-gpu-layers") + 1] == "20"
    # --rpc in Extra flags conflicts with the Cluster picker.
    runtime.extra_flags = "--rpc 10.0.0.1:50052"
    with pytest.raises(HTTPException):
        llama.build_command(Path("/bin/true"), runtime)
    # A core built without RPC is refused with a clear message.
    runtime.extra_flags = ""
    monkeypatch.setattr(moe, "help_flags", lambda binary: {"--model"})
    with pytest.raises(HTTPException) as exc:
        llama.build_command(Path("/bin/true"), runtime)
    assert "RPC" in exc.value.detail


def test_start_body_validates_cluster_fields():
    from backend.runner.manager import ServerStartBody

    body = ServerStartBody(rpc_workers=["w-1", "w-1", "w-2"], rpc_policy="FAIL")
    assert body.rpc_workers == ["w-1", "w-2"] and body.rpc_policy == "fail"
    assert ServerStartBody().rpc_workers == [] and ServerStartBody().rpc_policy == "skip"
    with pytest.raises(ValueError):
        ServerStartBody(rpc_workers=["../etc"])
    with pytest.raises(ValueError):
        ServerStartBody(rpc_policy="maybe")


def test_llama_start_launches_with_rpc(cluster, monkeypatch, tmp_path):
    """Full start through the real runner with a fake llama-server binary that records argv."""
    from backend.runner import llama, moe

    up = FakeRpcServer()
    joined = _join(cluster.client, cluster.store, rpc_port=up.port)
    _hb(cluster.client, joined, rpc={"running": True})
    model = cluster.models / "big.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 64)
    argv_file = tmp_path / "argv.json"
    port = free_port()
    fake = tmp_path / "llama-server"
    fake.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, sys
        from http.server import BaseHTTPRequestHandler, HTTPServer
        json.dump(sys.argv[1:], open({str(argv_file)!r}, "w"))
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                self.send_response(200); self.end_headers(); self.wfile.write(b'{{"status":"ok"}}')
        HTTPServer(("127.0.0.1", {port}), H).serve_forever()
    """))
    fake.chmod(0o755)
    monkeypatch.setattr(llama, "find_binary", lambda: fake)
    monkeypatch.setattr(llama, "host_has_gpu", lambda: False)
    monkeypatch.setattr(moe, "help_flags", lambda binary: {"--model", "--rpc"})
    runner = llama.LlamaServerRunner()
    runtime = _runtime([joined["worker_id"]])
    runtime.model = str(model)
    runtime.port = port

    async def go():
        await runner.start(runtime)
        try:
            return json.loads(argv_file.read_text())
        finally:
            await runner.stop(runtime)

    try:
        argv = asyncio.run(go())
    finally:
        up.close()
    assert argv[argv.index("--rpc") + 1] == f"127.0.0.1:{up.port}"
    assert runtime.rpc_endpoints == [f"127.0.0.1:{up.port}"]


# ---------------------------------------------------------------------------------------
# 4. failure handling: worker goes down while a server uses it
# ---------------------------------------------------------------------------------------
class _FakeRunner:
    name = "fake"

    def __init__(self):
        self.stopped = []
        self.started = []

    async def stop(self, runtime):
        self.stopped.append(runtime.id)
        runtime.status = "stopped"
        return runtime

    async def start(self, runtime):
        self.started.append(runtime.id)
        runtime.status = "running"
        skipped = list(getattr(runtime, "rpc_skipped_names", None) or [])
        runtime.status_text = ("degraded: running without " + ", ".join(skipped)) if skipped else "Running"
        return runtime


def _running_server(manager, wid, policy):
    rt = _runtime([wid], policy)
    rt.id = f"clu-{policy}"
    rt.status = "running"
    rt.rpc_workers = [wid]
    rt.rpc_endpoints = ["127.0.0.1:1"]
    manager._RUNTIMES[rt.id] = rt
    return rt


@pytest.mark.parametrize("policy", ["skip", "fail"])
def test_worker_offline_recovers_servers(cluster, monkeypatch, policy):
    from backend.runner import manager

    store, master = cluster.store, cluster.master
    joined = _join(cluster.client, store)
    wid = joined["worker_id"]
    fake = _FakeRunner()
    failed_over = []
    monkeypatch.setattr(manager, "runner_for", lambda rt: fake)
    monkeypatch.setattr(manager, "schedule_failover", lambda rt, reason: failed_over.append((rt.id, reason)) or True)
    rt = _running_server(manager, wid, policy)

    asyncio.run(master.check_workers_once())  # baseline: online, nothing happens
    assert fake.stopped == []
    store.update(wid, {"last_seen": time.time() - 3600})
    changes = asyncio.run(master.check_workers_once())
    assert changes == [{"id": wid, "from": "online", "to": "offline"}]
    assert fake.stopped == [rt.id]
    if policy == "skip":
        assert fake.started == [rt.id] and failed_over == [] and rt.status == "running"
    else:
        assert fake.started == [] and failed_over and failed_over[0][0] == rt.id
        assert rt.status == "error" and "went offline" in rt.error
    # No repeat on the next pass.
    asyncio.run(master.check_workers_once())
    assert len(fake.stopped) == 1
    events = cluster.client.get("/api/cluster").json()["events"]
    assert events and "offline" in events[0]["message"]


def test_rpc_down_and_remove_in_use(cluster, monkeypatch):
    from backend.runner import manager

    store, master = cluster.store, cluster.master
    joined = _join(cluster.client, store)
    wid = joined["worker_id"]
    fake = _FakeRunner()
    monkeypatch.setattr(manager, "runner_for", lambda rt: fake)
    rt = _running_server(manager, wid, "skip")
    asyncio.run(master.check_workers_once())
    # Worker reports its rpc-server crashed → degraded → server restarted without it.
    _hb(cluster.client, joined, rpc={"running": False, "error": "exited (code 134)"})
    asyncio.run(master.check_workers_once())
    assert fake.started == [rt.id]
    # Removing a worker in use needs confirmation (409), then force works.
    rt.status = "running"
    res = cluster.client.delete(f"/api/cluster/workers/{wid}")
    assert res.status_code == 409 and "Big model" in res.json()["detail"]
    assert cluster.client.delete(f"/api/cluster/workers/{wid}?force=1").status_code == 200
    assert fake.started == [rt.id, rt.id]
    assert cluster.client.get("/api/cluster").json()["workers"] == []


# ---------------------------------------------------------------------------------------
# 5. /v1 routing to endpoints hosted on workers
# ---------------------------------------------------------------------------------------
class _FakeOpenAI(BaseHTTPRequestHandler):
    seen_auth: list = []

    def log_message(self, *args):
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        _FakeOpenAI.seen_auth.append(self.headers.get("Authorization"))
        payload = json.dumps({"id": "x", "object": "chat.completion", "model": body.get("model"),
                              "choices": [{"index": 0, "message": {"role": "assistant", "content": "from worker"}, "finish_reason": "stop"}],
                              "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_v1_routes_to_worker_endpoint(cluster):
    client, store = cluster.client, cluster.store
    client.post("/api/settings", json={"unified_router_enabled": True})
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        joined = _join(client, store)
        _hb(client, joined, endpoints=[
            {"model": "qwen-coder-worker", "url": f"http://127.0.0.1:{server.server_port}", "api_key": "sk-worker"},
            {"model": "dead-model", "url": f"http://127.0.0.1:{free_port()}/v1"},
            {"model": "bad", "url": "file:///etc/passwd"},
        ])
        models = client.get("/v1/models").json()["data"]
        ids = {m["id"]: m for m in models}
        assert "qwen-coder-worker" in ids and ids["qwen-coder-worker"]["owned_by"] == "anvil-worker"
        assert "bad" not in ids
        res = client.post("/v1/chat/completions", json={"model": "qwen-coder-worker", "messages": [{"role": "user", "content": "hi"}]})
        assert res.status_code == 200 and res.json()["choices"][0]["message"]["content"] == "from worker"
        assert _FakeOpenAI.seen_auth[-1] == "Bearer sk-worker"
        # Unreachable worker endpoint: fast 502 and the failure is counted on the worker.
        res = client.post("/v1/chat/completions", json={"model": "dead-model", "messages": []})
        assert res.status_code == 502
        assert client.get("/api/cluster").json()["workers"][0]["failures"] == 1
        # Offline worker: its endpoints disappear from routing.
        store.update(joined["worker_id"], {"last_seen": time.time() - 3600})
        assert "qwen-coder-worker" not in {m["id"] for m in client.get("/v1/models").json()["data"]}
        assert client.post("/v1/chat/completions", json={"model": "qwen-coder-worker", "messages": []}).status_code in (404, 503)
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------------------
# 6. the anvil-worker agent (mock master + fake rpc-server binary)
# ---------------------------------------------------------------------------------------
def test_parse_llama_build_rejects_fake_b1():
    from backend.cluster.master import parse_llama_build

    assert parse_llama_build("version: 1") == ""
    assert parse_llama_build("version: 1.1.1") == ""
    assert parse_llama_build("b1") == ""
    assert parse_llama_build("version: 6123 (abcdef)") == "b6123"
    assert parse_llama_build("llama server version: 1.1.1 (b13032)") == "b13032"
    assert parse_llama_build("llama-b13032-bin-win-cuda-12.4-x64.zip") == "b13032"
    assert parse_llama_build("version: 1.1.0-dev (build 12774, commit 171527522)") == "b12774"


def test_master_llama_build_uses_installed_current(monkeypatch, tmp_path):
    """latest.json may name a newer nightly; the reported build must be the core in use."""
    from backend.cluster import master as cluster_master

    current = tmp_path / "current" / "llama-b12774"
    current.mkdir(parents=True)
    binary = current / "llama-server"
    binary.write_text("")
    latest = {
        "release": {
            "tag": "b12977",
            "name": "b12977",
            "asset": {"name": "llama-b12977-bin-ubuntu-x64.tar.gz", "url": "https://example/b12977"},
        }
    }

    monkeypatch.setattr("backend.updater.core._paths", lambda: {"current": tmp_path / "current", "cache": tmp_path / "latest.json"})
    monkeypatch.setattr("backend.updater.core._read_cache", lambda: latest)
    monkeypatch.setattr("backend.updater.core.find_llama_server", lambda: binary)
    monkeypatch.setattr(
        "backend.updater.core.llama_server_version",
        lambda path=None: "version: 1.1.0-dev (build 12774, commit 171527522)",
    )
    assert cluster_master.master_llama_build() == "b12774"

    # Even if --version is unhelpful, the current path name wins over the cache.
    monkeypatch.setattr("backend.updater.core.llama_server_version", lambda path=None: "version: 1.1.0-dev")
    assert cluster_master.master_llama_build() == "b12774"


def test_valid_build_tag_and_release_fallback(monkeypatch):
    from backend.cluster import agent
    import pytest

    assert agent._valid_build_tag("b1") == ""
    assert agent._valid_build_tag("b12") == ""
    assert agent._valid_build_tag("b6123") == "b6123"
    assert agent._valid_build_tag("13032") == "b13032"

    nightly = {
        "tag_name": "b13032",
        "assets": [
            {"name": "llama-b13032-bin-win-cuda-12.4-x64.zip", "browser_download_url": "http://example/cuda.zip"},
            {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "http://example/cudart.zip"},
            {"name": "llama-b13032-bin-win-cpu-x64.zip", "browser_download_url": "http://example/cpu.zip"},
            {"name": "llama-b13032-bin-win-vulkan-x64.zip", "browser_download_url": "http://example/vk.zip"},
        ],
    }
    vulkan_only = {
        "tag_name": "b12774",
        "assets": [
            {"name": "llama-b12774-bin-win-vulkan-x64.zip", "browser_download_url": "http://example/vk.zip"},
            {"name": "llama-b12774-bin-win-cpu-x64.zip", "browser_download_url": "http://example/cpu.zip"},
        ],
    }

    def fake_json(url: str):
        if url.endswith("/releases/tags/b12774"):
            return vulkan_only
        if url.endswith("/releases/tags/b13032"):
            return nightly
        if url.endswith("/releases/latest"):
            return {"tag_name": "v1.1.1", "assets": [{"name": "nightly-tag.txt"}]}
        if "releases?per_page" in url:
            return [{"tag_name": "v1.1.1", "assets": [{"name": "nightly-tag.txt"}]}, nightly]
        raise RuntimeError(url)

    notes: list[str] = []
    monkeypatch.setattr(agent, "_github_json", fake_json)
    monkeypatch.setattr(agent, "_release_from_html", lambda tag: None)
    monkeypatch.setattr(agent.platform, "system", lambda: "Windows")
    monkeypatch.setattr(agent, "_arch_token", lambda: "x64")

    with pytest.raises(RuntimeError, match="not a real nightly tag"):
        agent._select_release("b1", "cuda", say=notes.append)

    with pytest.raises(RuntimeError, match="no downloadable binaries"):
        agent._select_release("b99999", "cuda", say=notes.append)

    release, backend, asset = agent._select_release("b13032", "cuda", say=notes.append)
    assert release["tag_name"] == "b13032"
    assert backend == "cuda"
    assert asset["name"] == "llama-b13032-bin-win-cuda-12.4-x64.zip"

    notes.clear()
    release, backend, asset = agent._select_release("b12774", "cuda", say=notes.append)
    assert release["tag_name"] == "b12774"
    assert backend == "vulkan"
    assert asset["name"] == "llama-b12774-bin-win-vulkan-x64.zip"
    assert any("same tag" in line for line in notes)

    notes.clear()
    release, backend, asset = agent._select_release("", "cuda", say=notes.append)
    assert release["tag_name"] == "b13032"
    assert backend == "cuda"
    assert any("did not report a build" in line for line in notes)


def test_agent_pick_asset():
    from backend.cluster import agent

    assets = [{"name": n} for n in (
        "llama-b6123-bin-ubuntu-x64.zip", "llama-b6123-bin-ubuntu-vulkan-x64.zip", "llama-b6123-bin-ubuntu-arm64.zip",
        "llama-b6123-bin-win-cuda-12.4-x64.zip", "llama-b6123-bin-win-cuda-13.0-x64.zip", "llama-b6123-bin-win-cpu-x64.zip",
        "llama-b6123-bin-macos-arm64.zip", "llama-b6123-bin-ubuntu-x64-kleidiai.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-13.0-x64.zip",
    )]
    assert agent.pick_asset(assets, "cpu", "x64", "Linux")["name"] == "llama-b6123-bin-ubuntu-x64.zip"
    assert agent.pick_asset(assets, "vulkan", "x64", "Linux")["name"] == "llama-b6123-bin-ubuntu-vulkan-x64.zip"
    assert agent.pick_asset(assets, "cpu", "arm64", "Linux")["name"] == "llama-b6123-bin-ubuntu-arm64.zip"
    assert agent.pick_asset(assets, "cpu", "riscv64", "Linux") is None
    # Linux must not be given a Windows CUDA build.
    assert agent.pick_asset(assets, "cuda", "x64", "Linux") is None
    assert agent.pick_asset(assets, "cuda", "x64", "Windows")["name"] == "llama-b6123-bin-win-cuda-12.4-x64.zip"
    assert agent.pick_asset(assets, "cpu", "x64", "Windows")["name"] == "llama-b6123-bin-win-cpu-x64.zip"
    assert agent.pick_cudart_asset(assets, "x64")["name"] == "cudart-llama-bin-win-cuda-12.4-x64.zip"


def test_agent_join_run_heartbeat_leave(tmp_path, monkeypatch):
    """Drive the real agent against a fake master; rpc-server is a fake binary that listens."""
    from backend.cluster import agent

    calls: list[tuple[str, dict, dict]] = []

    class Master(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            calls.append((self.path, body, dict(self.headers)))
            if self.path == "/api/cluster/join":
                reply = {"worker_id": "w-abc", "secret": "anvw_s3cret", "name": body["name"], "host": body["host"], "heartbeat_interval": 0.2, "llama_build": "b6123"}
            else:
                reply = {"ok": True, "enabled": True, "heartbeat_interval": 0.2}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Master)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    held = []
    ports = []
    for _ in range(2):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        held.append(sock)
        ports.append(sock.getsockname()[1])
    for sock in held:
        sock.close()
    rpc_port, agent_port = ports
    fake_rpc = tmp_path / "rpc-server"
    fake_rpc.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import socket, sys
        a = sys.argv
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", int(a[a.index("-p") + 1]))); s.listen(4)
        while True:
            c, _ = s.accept(); c.close()
    """))
    fake_rpc.chmod(0o755)
    monkeypatch.setenv("ANVIL_WORKER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ANVIL_RPC_SERVER", str(fake_rpc))
    monkeypatch.setenv("ANVIL_WORKER_NO_SYSTEMD", "1")
    monkeypatch.setenv("ANVIL_WORKER_SKIP_DEPS", "1")
    lines: list[str] = []
    master = f"http://127.0.0.1:{srv.server_port}"
    try:
        args = agent.build_parser().parse_args(["setup", "--master", master, "--token", "anvj_tok", "--name", "box2", "--host", "127.0.0.1",
                                                "--rpc-port", str(rpc_port), "--agent-port", str(agent_port), "--skip-llama", "--no-service"])
        assert agent.cmd_join(args, say=lines.append) == 0
        cfg = agent.load_config()
        assert cfg["worker_id"] == "w-abc" and cfg["secret"] == "anvw_s3cret" and "token" not in cfg
        assert agent.config_path().stat().st_mode & 0o077 == 0
        path, body, _headers = calls[0]
        assert path == "/api/cluster/join" and body["token"] == "anvj_tok" and body["rpc_port"] == rpc_port and body["info"]["cpu_count"] >= 1

        worker = agent.Agent(cfg)
        worker.rpc.start()
        worker.serve_status()
        deadline = time.time() + 10
        while time.time() < deadline and not worker.rpc.state()["running"]:
            time.sleep(0.1)
        assert worker.rpc.state()["running"], worker.rpc.state()
        assert worker.heartbeat_once() is True
        hb_path, hb, hb_headers = calls[-1]
        assert hb_path == "/api/cluster/heartbeat" and hb_headers["Authorization"] == "Bearer anvw_s3cret" and hb_headers["X-Anvil-Worker"] == "w-abc"
        assert hb["rpc"]["running"] is True and hb["rpc"]["port"] == rpc_port and "ram_total" in hb["telemetry"]
        # Local status page (HTML + JSON).
        import urllib.request

        status = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{agent_port}/status", timeout=5).read())
        assert status["master_state"] == "connected" and status["rpc"]["running"] and "secret" not in json.dumps(status)
        html = urllib.request.urlopen(f"http://127.0.0.1:{agent_port}/", timeout=5).read().decode()
        assert "Anvil-LLM worker" in html and "box2" in html
        # rpc-server crash → supervisor restarts it.
        pid = worker.rpc.proc.pid
        worker.rpc.proc.kill()
        deadline = time.time() + 15
        while time.time() < deadline and not (worker.rpc.state()["running"] and worker.rpc.proc and worker.rpc.proc.pid != pid):
            time.sleep(0.1)
        assert worker.rpc.state()["running"] and worker.rpc.restarts >= 1
        worker.rpc.stop()
        worker.httpd.shutdown()
        # Master unreachable → heartbeat fails gracefully.
        worker.cfg["master"] = f"http://127.0.0.1:{free_port()}"
        assert worker.heartbeat_once() is False and worker.master_state == "unreachable"
        # Leave (menu option 2).
        assert agent.cmd_leave(agent.build_parser().parse_args(["leave"]), say=lines.append) == 0
        assert calls[-1][0] == "/api/cluster/leave"
        assert not agent.joined(agent.load_config())
    finally:
        srv.shutdown()


def test_agent_removed_by_master(tmp_path, monkeypatch):
    from backend.cluster import agent

    class Master(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):  # noqa: N802
            data = json.dumps({"detail": {"removed": True, "message": "gone"}}).encode()
            self.send_response(404)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Master)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANVIL_WORKER_HOME", str(tmp_path))
    try:
        worker = agent.Agent({"master": f"http://127.0.0.1:{srv.server_port}", "worker_id": "w-1", "secret": "s", "rpc_port": free_port()})
        assert worker.heartbeat_once() is False and worker.removed and worker.master_state == "removed"
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------------------
# 7. UI wiring
# ---------------------------------------------------------------------------------------
def test_cluster_ui_wiring():
    assert 'data-tab="cluster"' in INDEX and 'id="view-cluster"' in INDEX
    for element in ("cluster-command", "cluster-command-platform", "cluster-command-hint", "cluster-command-show", "cluster-command-copy", "cluster-token", "cluster-token-rotate", "cluster-workers-body"):
        assert f'id="{element}"' in INDEX
    assert 'id="cluster-command-windows"' not in INDEX
    assert 'id="cluster-command-windows-cmd"' not in INDEX
    assert 'value="linux"' in INDEX and 'value="windows-ps"' in INDEX and 'value="windows-cmd"' in INDEX
    assert "Windows PowerShell" in INDEX and "Windows Command Prompt" in INDEX
    assert 'download="anvil-worker.bat"' in INDEX
    assert 'from "./cluster.js"' in APP and "...clusterStartFields(server)" in APP
    assert "bindClusterControls(panel, server" in APP and "${clusterFieldset()}" in APP
    assert "rpcWorkers:" in APP and "rpcPolicy:" in APP and "setClusterVisible(name === \"cluster\")" in APP
    assert "rpc_workers" in CLUSTER_JS and "rpc_policy" in CLUSTER_JS and "/api/cluster/join-command" in CLUSTER_JS
    assert "anvil.cluster.joinPlatform" in CLUSTER_JS
    assert "windows-ps" in CLUSTER_JS and "windows-cmd" in CLUSTER_JS
    assert "looksLikeWindowsHost" in CLUSTER_JS and "localStorage" in CLUSTER_JS
    # CSP: no inline styles or handlers in the new UI.
    assert "style=" not in CLUSTER_JS and "onclick" not in CLUSTER_JS.lower()
    assert "innerHTML" not in CLUSTER_JS
    assert "<th>Hosted model</th>" in INDEX
    assert "hostedModelCells" in CLUSTER_JS and "worker.endpoints" in CLUSTER_JS


def test_cluster_is_in_the_feature_list():
    from backend.licensing.gate import FEATURES, features_map

    assert FEATURES["cluster_control"]["needs"] == "pro"
    assert features_map("free")["cluster_control"] is False and features_map("pro")["cluster_control"] is True
    master_src = (ROOT / "backend/cluster/master.py").read_text()
    assert 'FEATURE = "cluster_control"' in master_src and "feature_allowed(FEATURE)" in master_src


# ---------------------------------------------------------------------------------------
# 8. Pro gate (Free install)
# ---------------------------------------------------------------------------------------
def test_free_dashboard_cluster_api_is_refused(free_cluster):
    client = free_cluster.client
    calls = [
        ("get", "/api/cluster", None), ("get", "/api/cluster/token", None), ("post", "/api/cluster/token/rotate", None),
        ("get", "/api/cluster/join-command?master=https://192.168.1.143", None),
        ("patch", "/api/cluster/workers/w-1", {"enabled": False}), ("delete", "/api/cluster/workers/w-1", None),
        ("post", "/api/cluster/workers/w-1/probe", None),
    ]
    for method, url, body in calls:
        res = client.request(method.upper(), url, json=body)
        assert res.status_code == 403, (method, url, res.status_code)
        assert "Pro feature" in res.json()["detail"]
    # Free stays fully usable otherwise.
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/servers").status_code == 200
    # Agent files stay downloadable (no secrets in them).
    assert client.get("/cluster/anvil-worker.sh").status_code == 200
    assert client.get("/cluster/anvil-worker.ps1").status_code == 200
    assert client.get("/cluster/anvil-worker.bat").status_code == 200


def test_free_master_refuses_join_and_heartbeat_but_allows_leave(free_cluster, monkeypatch):
    from backend.cluster import master as master_mod

    client, store = free_cluster.client, free_cluster.store
    res = client.post("/api/cluster/join", json={"token": store.join_token(), "name": "x", "host": "127.0.0.1"})
    assert res.status_code == 403 and "Pro licence" in res.json()["detail"]
    assert store.all_workers() == []
    # A worker that joined while the master was Pro (licence later expired): paused, can leave.
    monkeypatch.setattr(master_mod, "cluster_allowed", lambda: True)
    joined = _join(client, store)
    monkeypatch.setattr(master_mod, "cluster_allowed", lambda: False)
    res = _hb(client, joined, rpc={"running": True})
    assert res.status_code == 403 and "paused" in res.json()["detail"]
    res = client.post("/api/cluster/leave", headers={"X-Anvil-Worker": joined["worker_id"], "Authorization": f"Bearer {joined['secret']}"})
    assert res.status_code == 200 and store.all_workers() == []


def test_free_never_launches_with_rpc_or_routes_to_workers(free_cluster, monkeypatch):
    from backend.cluster import master as master_mod
    from backend.runner import manager

    client, store = free_cluster.client, free_cluster.store
    up = FakeRpcServer()
    try:
        monkeypatch.setattr(master_mod, "cluster_allowed", lambda: True)
        joined = _join(client, store, rpc_port=up.port)
        _hb(client, joined, rpc={"running": True}, endpoints=[{"model": "worker-model", "url": "http://127.0.0.1:9/v1"}])
        monkeypatch.undo()
        monkeypatch.setenv("ANVIL_CLUSTER_PROBE_TIMEOUT", "0.5")
        assert not master_mod.cluster_allowed()
        wid = joined["worker_id"]
        # skip policy: starts on this machine only, no --rpc.
        runtime = _runtime([wid])
        assert asyncio.run(master_mod.resolve_rpc_endpoints(runtime)) == []
        assert runtime.rpc_endpoints == [] and runtime.rpc_skipped == [wid]
        # fail policy: refused with the Pro message.
        with pytest.raises(HTTPException) as exc:
            asyncio.run(master_mod.resolve_rpc_endpoints(_runtime([wid], "fail")))
        assert exc.value.status_code == 403 and "Pro feature" in exc.value.detail
        # No routing to worker endpoints; the monitor does nothing.
        assert master_mod.remote_runtimes() == []
        client.post("/api/settings", json={"unified_router_enabled": True})
        assert "worker-model" not in {m["id"] for m in client.get("/v1/models").json()["data"]}
        rt = _running_server(manager, wid, "skip")
        store.update(wid, {"last_seen": time.time() - 3600})
        assert asyncio.run(master_mod.check_workers_once()) == [] and rt.status == "running"
    finally:
        up.close()


def test_frontend_gate_wiring():
    assert 'id="cluster-pro-notice"' in INDEX and "Cluster Control is a Pro feature" in INDEX
    assert 'id="cluster-root" class="cluster-root" hidden' in INDEX and 'id="cluster-tab-pro"' in INDEX
    notice = INDEX[INDEX.index('id="cluster-pro-notice"'):INDEX.index('id="cluster-root"')]
    assert "data-open-license" in notice
    assert 'featureAllowed("cluster_control")' in CLUSTER_JS and "export function applyClusterGate" in CLUSTER_JS
    assert "featureAllowed: (name) => featureAllowed(name)" in APP and "applyClusterGate();" in APP
    # Free: no API calls, no RPC fields in the start payload, the server-settings section hidden.
    assert "if (!ctx.api || !clusterAllowed()) return null;" in CLUSTER_JS
    assert '!== "llama" || !clusterAllowed()) return {};' in CLUSTER_JS
    assert "box.hidden = !clusterAllowed()" in CLUSTER_JS


# ---------------------------------------------------------------------------------------
# 1.5.9x: worker-hosted local llama-server
# ---------------------------------------------------------------------------------------
def test_local_server_path_validation_and_endpoints(tmp_path):
    from backend.cluster import agent as ag

    model = tmp_path / "Qwen2.5-7B-Instruct.gguf"
    model.write_bytes(b"GGUF")
    assert ag.normalize_model_path(f'"{model}"') == Path(str(model)).expanduser()
    assert ag.normalize_model_path(f"'{model}'") == Path(str(model)).expanduser()
    assert ag.validate_gguf(ag.normalize_model_path(f'"{model}"')) == model.resolve()
    with pytest.raises(ValueError, match="not found"):
        ag.validate_gguf(tmp_path / "missing.gguf")
    other = tmp_path / "model.bin"
    other.write_bytes(b"x")
    with pytest.raises(ValueError, match="gguf"):
        ag.validate_gguf(other)

    cfg = {
        "host": "192.168.1.131",
        "local_server": {
            "enabled": True,
            "model": str(model.resolve()),
            "name": "qwen-pc",
            "port": 8081,
            "ngl": 99,
            "ctx": 8192,
            "api_key": "anvl_secret",
        },
    }
    assert ag.local_endpoints(cfg, {"healthy": True}) == [
        {"model": "qwen-pc", "url": "http://192.168.1.131:8081", "api_key": "anvl_secret"},
    ]
    assert ag.local_endpoints(cfg, {"healthy": False}) == []
    cfg["local_server"]["enabled"] = False
    assert ag.local_endpoints(cfg, {"healthy": True}) == []


def test_apply_local_server_config_and_command(tmp_path, monkeypatch):
    from backend.cluster import agent as ag

    model = tmp_path / "phi.gguf"
    model.write_bytes(b"GGUF")
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{\"host\": \"192.168.1.131\", \"name\": \"pc\"}")
    monkeypatch.setenv("ANVIL_WORKER_CONFIG", str(cfg_path))
    monkeypatch.setattr(ag, "is_windows", lambda: False)
    cfg = ag.load_config()
    settings = ag.apply_local_server_config(cfg, model=f'"{model}"', name="", ngl=99, ctx=8192, port=8081, flash_attn=True, enabled=True)
    assert settings["model"] == str(model.resolve())
    assert settings["name"] == "phi"
    assert settings["ngl"] == 99 and settings["ctx"] == 8192 and settings["port"] == 8081
    assert settings["flash_attn"] is True and settings["enabled"] is True
    assert settings["api_key"].startswith("anvl_")
    saved = ag.load_config()
    assert saved["local_server"]["api_key"] == settings["api_key"]

    binary = tmp_path / "llama-server"
    binary.write_text("x")
    binary.chmod(0o755)
    supervisor = ag.LocalServerSupervisor(saved)
    monkeypatch.setattr(ag, "_binary_supports", lambda _binary, _token: True)
    cmd = supervisor.command(binary, saved["local_server"])
    assert cmd[0] == str(binary)
    assert cmd[cmd.index("-m") + 1] == str(model.resolve())
    assert cmd[cmd.index("--host") + 1] == "0.0.0.0"
    assert cmd[cmd.index("--port") + 1] == "8081"
    assert cmd[cmd.index("--gpu-layers") + 1] == "99"
    assert cmd[cmd.index("--ctx-size") + 1] == "8192"
    assert cmd[cmd.index("--api-key") + 1] == settings["api_key"]
    assert cmd[cmd.index("--flash-attn") + 1] == "auto"
    assert cmd[cmd.index("--alias") + 1] == "phi"


def test_find_llama_server_beside_rpc(tmp_path, monkeypatch):
    from backend.cluster import agent as ag

    monkeypatch.setattr(ag, "home_dir", lambda: tmp_path)
    monkeypatch.setattr(ag, "is_windows", lambda: False)
    monkeypatch.delenv("ANVIL_RPC_SERVER", raising=False)
    monkeypatch.delenv("ANVIL_LLAMA_SERVER", raising=False)
    build = tmp_path / "llama" / "b12977"
    build.mkdir(parents=True)
    rpc = build / "ggml-rpc-server"
    server = build / "llama-server"
    rpc.write_text("x")
    server.write_text("x")
    rpc.chmod(0o755)
    server.chmod(0o755)
    cfg = {"llama_build": "b12977"}
    assert ag.find_rpc_server(cfg) == rpc
    assert ag.find_llama_server(cfg) == server


def test_master_uses_remote_key_for_worker_endpoints():
    from backend.runner import router as router_mod
    from backend.cluster.master import remote_runtimes

    src = Path(router_mod.__file__).read_text()
    assert "_remote_key" in src
    assert 'Authorization' in src
    master_src = Path(remote_runtimes.__code__.co_filename).read_text()
    assert '"_remote_key": entry.get("api_key")' in master_src
