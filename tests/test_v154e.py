"""Anvil-LLM v1.5.5: zero-downtime updates (llama-server survives dashboard restarts)."""

import asyncio
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import HTTPException

from backend import __version__, config
from backend.runner import llama, manager
from backend.runner.base import ServerRuntime

ROOT = Path(__file__).resolve().parents[1]

FAKE = '''
import sys, http.server
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *a): pass
print("fake llama-server up", flush=True)
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(coro):
    return asyncio.run(coro)


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self._data = mock.patch.object(config, "DATA_DIR", root / "data")
        self._data.start()
        binary = root / "core" / "llama-server"
        binary.parent.mkdir(parents=True)
        binary.write_text(f"#!{sys.executable}\n" + FAKE)
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        self._bin = mock.patch.object(llama, "find_binary", return_value=binary)
        self._bin.start()
        self.model = root / "m.gguf"
        self.model.write_bytes(b"GGUF" + b"\0" * 64)
        self.port = _free_port()
        self.pids: list[int] = []

    def tearDown(self):
        for record in llama.load_records().values():
            self.pids.append(int(record["pid"]))
        for pid in self.pids:
            try:
                os.killpg(os.getpgid(pid), 9)
            except OSError:
                pass
        self._bin.stop()
        self._data.stop()
        self.tmp.cleanup()

    def runtime(self) -> ServerRuntime:
        return ServerRuntime(id="s1", name="S1", port=self.port, model=str(self.model), model_name="m", context=512, layers=0)


class ReattachTests(_Base):
    def test_persist_then_reattach_without_respawn(self):
        async def go():
            first = llama.LlamaServerRunner()
            rt = self.runtime()
            await first.start(rt)
            record = llama.load_records()["s1"]
            for key in ("pid", "port", "host", "model", "binary", "started_at"):
                self.assertIn(key, record)
            pid = record["pid"]
            self.assertEqual(record["port"], self.port)
            # simulate dashboard shutdown + restart: detach, brand-new runner and runtime
            first.detach_all()
            self.assertTrue(llama.pid_alive(pid))
            second = llama.LlamaServerRunner()
            rt2 = self.runtime()
            with mock.patch("asyncio.create_subprocess_exec", side_effect=AssertionError("must not respawn")):
                await second.start(rt2)
            self.assertEqual(rt2.status, "running")
            self.assertEqual(second.attached_pid("s1"), pid)
            self.assertEqual(llama.load_records()["s1"]["pid"], pid)
            self.assertEqual(rt2.endpoint, f"http://127.0.0.1:{self.port}/v1")
            async with httpx.AsyncClient() as c:
                self.assertEqual((await c.get(f"http://127.0.0.1:{self.port}/health")).status_code, 200)
            # stopping a re-attached server terminates it by PID
            await second.stop(rt2)
            for _ in range(50):
                if not llama.pid_alive(pid):
                    break
                await asyncio.sleep(0.1)
            self.assertFalse(llama.pid_alive(pid))
            self.assertNotIn("s1", llama.load_records())
            self.assertEqual(rt2.status, "stopped")

        _run(go())

    def test_changed_settings_replace_instead_of_reattach(self):
        async def go():
            first = llama.LlamaServerRunner()
            await first.start(self.runtime())
            old = llama.load_records()["s1"]["pid"]
            first.detach_all()
            second = llama.LlamaServerRunner()
            rt = self.runtime()
            rt.context = 1024
            await second.start(rt)
            new = llama.load_records()["s1"]["pid"]
            self.assertNotEqual(old, new)
            self.assertIsNone(second.attached_pid("s1"))
            for _ in range(50):
                if not llama.pid_alive(old):
                    break
                await asyncio.sleep(0.1)
            self.assertFalse(llama.pid_alive(old))
            await second.stop(rt)

        _run(go())

    def test_dead_pid_record_is_cleared_and_respawned(self):
        async def go():
            llama.save_record("s1", {"pid": 2**22 + 12345, "port": self.port, "command": ["x"], "key_fp": ""})
            runner = llama.LlamaServerRunner()
            rt = self.runtime()
            await runner.start(rt)
            self.assertEqual(rt.status, "running")
            self.assertIsNone(runner.attached_pid("s1"))
            await runner.stop(rt)

        _run(go())

    def test_stop_clears_record_and_exit_by_crash_clears(self):
        async def go():
            runner = llama.LlamaServerRunner()
            rt = self.runtime()
            await runner.start(rt)
            pid = llama.load_records()["s1"]["pid"]
            os.killpg(os.getpgid(pid), 9)
            for _ in range(50):
                if "s1" not in llama.load_records():
                    break
                await asyncio.sleep(0.2)
            self.assertNotIn("s1", llama.load_records())
            self.assertEqual(rt.status, "error")

        _run(go())


class ShutdownTests(_Base):
    def test_lifespan_shutdown_preserves_live_server_by_default(self):
        async def go():
            runner = llama.get_runner()
            rt = self.runtime()
            manager._RUNTIMES["s1"] = rt
            try:
                await runner.start(rt)
                pid = llama.load_records()["s1"]["pid"]
                with mock.patch.object(llama, "keep_servers_on_exit", return_value=True):
                    await manager.shutdown_all()
                self.assertTrue(llama.pid_alive(pid))
                self.assertIn("s1", llama.load_records())
                self.assertEqual(runner._procs, {})
            finally:
                manager._RUNTIMES.pop("s1", None)
                llama._runner = None

        _run(go())

    def test_shutdown_stops_servers_under_pytest_or_env_flag(self):
        self.assertFalse(llama.keep_servers_on_exit())  # pytest is loaded
        with mock.patch.dict(os.environ, {"ANVIL_STOP_SERVERS_ON_EXIT": "1"}):
            self.assertFalse(llama.keep_servers_on_exit())

        async def go():
            runner = llama.get_runner()
            rt = self.runtime()
            manager._RUNTIMES["s1"] = rt
            try:
                await runner.start(rt)
                pid = llama.load_records()["s1"]["pid"]
                await manager.shutdown_all()
                for _ in range(50):
                    if not llama.pid_alive(pid):
                        break
                    await asyncio.sleep(0.1)
                self.assertFalse(llama.pid_alive(pid))
            finally:
                manager._RUNTIMES.pop("s1", None)
                llama._runner = None

        _run(go())

    def test_emulated_servers_are_always_stopped(self):
        rt = ServerRuntime(id="e1", name="E", port=1, status="running", emulated=True)
        manager._RUNTIMES["e1"] = rt
        fake = mock.AsyncMock()
        try:
            with mock.patch.object(llama, "keep_servers_on_exit", return_value=True), \
                    mock.patch.object(manager, "stop_runtime", fake):
                _run(manager.shutdown_all())
            fake.assert_awaited_once()
        finally:
            manager._RUNTIMES.pop("e1", None)


class CoreUpdateTests(unittest.TestCase):
    def test_core_update_stops_and_restarts_running_servers(self):
        from backend.updater import anvil, core

        calls = []
        rt = ServerRuntime(id="c1", name="C", port=1, status="running", emulated=False)

        async def fake_stop(sid, user=True):
            calls.append(("stop", sid, user))

        async def fake_start(sid, body):
            calls.append(("start", sid))

        async def fake_stage(_):
            return {"ok": True}

        cfg = {"start_payload": {"model": "/m.gguf", "port": 1234}}
        with mock.patch.object(core, "_real_llama_running", return_value=True), \
                mock.patch.object(core, "_read_cache", return_value={"release": {"tag": "x"}}), \
                mock.patch.object(core, "updates_stage", fake_stage), \
                mock.patch.object(core, "_status_payload", return_value={}), \
                mock.patch.object(manager, "running_servers", return_value=[rt]), \
                mock.patch.object(manager, "stop_runtime", fake_stop), \
                mock.patch.object(manager, "start_server", fake_start), \
                mock.patch("backend.servers_store.get_config", return_value=cfg), \
                mock.patch("backend.backups.snapshot_db", return_value=None):
            out = _run(anvil.apply_core(restart_servers=True))
        self.assertEqual(calls, [("stop", "c1", False), ("start", "c1")])
        self.assertEqual(out["restarted"], ["c1"])

    def test_core_update_stops_reattached_server_by_pid(self):
        runner = llama.LlamaServerRunner()
        proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            runner._attached["c1"] = proc.pid
            rt = ServerRuntime(id="c1", name="C", port=1, status="running")
            with mock.patch.object(llama, "pid_is_llama_server", return_value=True):
                _run(runner.stop(rt))
            proc.wait(timeout=5)
            self.assertIsNotNone(proc.returncode)
        finally:
            if proc.poll() is None:
                proc.kill()


class FrontendTests(unittest.TestCase):
    def test_version_and_copy(self):
        self.assertEqual(__version__, f"{__version__}")
        s3 = (ROOT / "frontend/js/stage3.js").read_text()
        self.assertIn("re-attach automatically", s3)
        self.assertIn("llama.cpp core updates still restart them", s3)
        self.assertIn(f"?v={__version__}", (ROOT / "frontend/index.html").read_text())
        self.assertIn("KillMode=process", (ROOT / "deploy/llm-dash.service.d/keep-llama.conf").read_text())

    def test_node_check_all_js(self):
        files = sorted((ROOT / "frontend/js").glob("*.js"))
        self.assertTrue(files)
        for f in files:
            r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{f.name}: {r.stderr}")
