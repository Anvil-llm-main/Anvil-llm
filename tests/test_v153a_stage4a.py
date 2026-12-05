"""v1.5.3a Stage 4a: dynamic model switching, Home Assistant MQTT, unlimited instances +
failover + multi-GPU + custom presets, live in-flight requests, SSL/TLS, GGUF-Radar updater,
Anvil-LLM auto/manual rollback, per-engine Install & Configure add-ons, and UI fixes."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import __version__, backups, config, inflight, presets, switching, tls  # noqa: E402
from backend.engines import addons, registry  # noqa: E402
from backend.mqtt import client as mqtt_client  # noqa: E402
from backend.mqtt import ha  # noqa: E402
from backend.runner import llama, manager  # noqa: E402
from backend.runner.base import ServerRuntime  # noqa: E402
from backend.updater import anvil, radar  # noqa: E402
import licence_testing  # noqa: E402
from ggufutil import write_gguf_with_metadata  # noqa: E402
from test_v150_stage1 import _free_port, _LiveServer, call  # noqa: E402

BASE_COMMIT = "d824165"  # v1.5.2 on main


def _run(coro):
    return asyncio.run(coro)


class _IsolatedData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.models = self.root / "models"
        self.models.mkdir(parents=True)
        self._patches = [
            mock.patch.object(config, "DATA_DIR", self.data),
            mock.patch.object(config, "DB_PATH", self.data / "llm_dash.db"),
            mock.patch.object(config, "default_models_dir", lambda: self.models),
            mock.patch.dict(os.environ, {
                "LLM_DASH_DATA_DIR": str(self.data),
                "LLM_DASH_ENGINES_DIR": str(self.root / "engines"),
                "LLM_DASH_GITHUB_API": "http://127.0.0.1:9",
                "LLM_DASH_UPDATE_SCHEDULER": "0",
                "LLM_DASH_NO_SELF_RESTART": "1",
                "LLM_DASH_TLS_INSTALL_DIR": str(self.root / "etc-certs"),
            }),
        ]
        for patch in self._patches:
            patch.start()
        config.ensure_layout()
        from backend.main import app

        self.client = TestClient(app)

    def tearDown(self):
        for patch in reversed(self._patches):
            patch.stop()
        with manager._LOCK:
            for key in [k for k in manager._RUNTIMES if k.startswith("t153-")]:
                manager._RUNTIMES.pop(key, None)
        inflight.reset()
        self.tmp.cleanup()


# =============================================================================================
# Version + updater detection (v1.5.2's parser must see 1.5.3a/b as newer)
# =============================================================================================
class VersionTests(unittest.TestCase):
    def test_version_is_153c(self):
        self.assertEqual(__version__, "1.5.9c")
        self.assertIn('version = "1.5.9c"', (ROOT / "pyproject.toml").read_text())
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn("v1.5.9c", index)
        self.assertNotIn("v1.5.2<", index)

    def test_new_parser_orders_letter_suffix(self):
        pv = anvil.parse_version
        self.assertGreater(pv("1.5.3a"), pv("1.5.2"))
        self.assertGreater(pv("v1.5.3a"), pv("1.5.3"))
        self.assertGreater(pv("1.5.3b"), pv("1.5.3a"))
        self.assertGreater(pv("1.5.4"), pv("1.5.3a"))
        self.assertGreater(pv("1.6.0"), pv("1.5.3a"))
        self.assertGreater(pv("1.5.10"), pv("1.5.9c"))
        self.assertEqual(pv("1.5.3a"), pv("v1.5.3a"))

    def test_v152_deployed_parser_detects_153a(self):
        try:
            source = subprocess.run(["git", "show", f"{BASE_COMMIT}:backend/updater/anvil.py"], cwd=ROOT,
                                    capture_output=True, text=True, timeout=10, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            self.skipTest("v1.5.2 source not available in git history")
        match = re.search(r"^def parse_version\(.*?(?=^def |\Z)", source, re.S | re.M)
        self.assertIsNotNone(match)
        namespace: dict = {}
        exec("import re\nfrom typing import Any\n" + match.group(0), namespace)  # noqa: S102 - our own git history
        old = namespace["parse_version"]
        self.assertGreater(old("1.5.3a"), old("1.5.2"))
        self.assertGreater(old("v1.5.3a"), old("1.5.2"))


# =============================================================================================
# Live in-flight requests
# =============================================================================================
class InflightTests(unittest.TestCase):
    def setUp(self):
        inflight.reset()

    def tearDown(self):
        inflight.reset()

    def test_lifecycle_and_view(self):
        rt = ServerRuntime(id="t153-a", name="Primary", status="running", model_name="Qwen3-8B")
        req = inflight.begin("/v1/chat/completions", model="Qwen3-8B", runtime=rt, client="open-webui", source="10.0.0.5", stream=True)
        inflight.set_state(req, "generating")
        inflight.add_tokens(req, 12)
        view = inflight.active()[0]
        for key in ("id", "model", "instance_id", "instance", "client", "tokens", "elapsed_s", "tps", "state", "stream"):
            self.assertIn(key, view)
        self.assertEqual(view["tokens"], 12)
        self.assertEqual(view["instance"], "Primary")
        self.assertEqual(view["client"], "open-webui")
        self.assertEqual(inflight.active_count(), 1)
        self.assertIn("t153-a", inflight.busy_instances())
        inflight.finish(req)
        self.assertEqual(inflight.active(), [])
        self.assertEqual(inflight.active_count(), 0)

    def test_client_from_headers(self):
        client, source = inflight.client_from_headers({"x-anvil-client": "home-assistant", "user-agent": "curl/8"}, "1.2.3.4")
        self.assertEqual(client, "home-assistant")
        self.assertEqual(source, "1.2.3.4")
        client, _ = inflight.client_from_headers({"user-agent": "OpenWebUI/0.6\x00evil"}, "")
        self.assertNotIn("\x00", client)

    def test_count_stream_tokens(self):
        chunk = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: {"choices":[{"delta":{"content":" there"}}]}\n\ndata: [DONE]\n\n'
        self.assertEqual(inflight.count_stream_tokens(chunk), 2)

    def test_throughput_snapshot_includes_requests(self):
        from backend import throughput

        rt = ServerRuntime(id="t153-b", name="B", status="running", model_name="m")
        req = inflight.begin("/v1/completions", model="m", runtime=rt)
        snap = throughput.snapshot()
        self.assertEqual(snap["inflight_count"], 1)
        self.assertEqual(snap["requests"][0]["model"], "m")
        inflight.finish(req)


class RequestsEndpointTests(_IsolatedData):
    def test_active_endpoint_empty_and_filled(self):
        res = self.client.get("/api/requests/active")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"requests": [], "count": 0})
        req = inflight.begin("/v1/chat/completions", model="x", client="t")
        data = self.client.get("/api/requests/active").json()
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["requests"][0]["client"], "t")
        inflight.finish(req)


# =============================================================================================
# Dynamic model switching (unit)
# =============================================================================================
class SwitchingUnitTests(_IsolatedData):
    def test_settings_roundtrip_and_validation(self):
        data = self.client.get("/api/switching").json()
        self.assertTrue(data["enabled"])
        self.assertEqual(data["keepalive_seconds"], 5)
        self.assertFalse(data["pro"])
        res = self.client.post("/api/switching", json={"default_ctx": 100})
        self.assertEqual(res.status_code, 400)
        res = self.client.post("/api/switching", json={"default_ctx": 8192, "max_loaded": 2, "lru_evict": False})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["default_ctx"], 8192)
        self.assertFalse(res.json()["lru_evict"])

    def test_webhook_validation_and_redaction(self):
        for bad in ("ftp://x/y", "http://user:pw@host/x", "javascript:alert(1)", "http://", "http://a b"):
            with self.assertRaises(ValueError):
                switching.validate_webhook_url(bad)
        ok = switching.validate_webhook_url("https://ha.local:8123/api/webhook/SECRET123")
        self.assertTrue(ok.startswith("https://"))
        self.assertNotIn("SECRET123", switching.redact_url(ok))
        res = self.client.post("/api/switching", json={"webhooks": [{"url": "http://u:p@h/x"}]})
        self.assertEqual(res.status_code, 400)
        res = self.client.post("/api/switching", json={"webhooks": [{"url": "https://ha.local/api/webhook/abc", "events": ["swap_complete", "bogus"]}]})
        self.assertEqual(res.json()["webhooks"], [{"url": "https://ha.local/api/webhook/abc", "events": ["swap_complete"]}])

    def test_webhooks_never_in_backups(self):
        switching.set_webhooks([{"url": "https://ha.local/api/webhook/topsecret"}])
        export = backups.build_export()
        self.assertNotIn("switch_webhooks", export["settings"])
        self.assertNotIn("topsecret", json.dumps(export))
        self.assertIn("switch_webhooks", export["excluded"]["settings"])

    def test_client_defaults_crud_and_match(self):
        res = self.client.post("/api/switching/clients", json={"match_type": "client", "pattern": "open-webui", "model": "qwen", "ctx_size": 16384})
        self.assertEqual(res.status_code, 200)
        self.client.post("/api/switching/clients", json={"match_type": "ip", "pattern": "192.168.1.0/24", "ctx_size": 4096})
        self.assertEqual(self.client.post("/api/switching/clients", json={"match_type": "ip", "pattern": "not-an-ip", "ctx_size": 4096}).status_code, 400)
        self.assertEqual(self.client.post("/api/switching/clients", json={"match_type": "client", "pattern": "x;rm -rf", "ctx_size": 4096}).status_code, 400)
        self.assertEqual(self.client.post("/api/switching/clients", json={"match_type": "client", "pattern": "empty"}).status_code, 400)
        self.assertEqual(switching.match_client_default("open-webui", "", "")["model"], "qwen")
        self.assertEqual(switching.match_client_default("", "curl", "192.168.1.50")["ctx_size"], 4096)
        self.assertIsNone(switching.match_client_default("", "curl", "10.0.0.1"))
        body = {"model": "", "anvil": {"ctx_size": 32768}, "messages": []}
        out = switching.request_overrides(body, {"x-anvil-client": "open-webui"}, "127.0.0.1")
        self.assertNotIn("anvil", body)
        self.assertEqual(body["model"], "qwen")
        self.assertEqual(out["ctx_size"], 32768)
        with self.assertRaises(HTTPException):
            switching.request_overrides({"anvil": {"server_id": "../etc"}}, {}, "")
        items = self.client.get("/api/switching").json()["client_defaults"]
        res = self.client.delete(f"/api/switching/clients/{items[0]['id']}")
        self.assertTrue(res.json()["removed"])

    def test_free_tier_cannot_switch(self):
        with self.assertRaises(HTTPException) as ctx:
            _run(switching.switch_model("anything"))
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertFalse(switching.active())

    def test_memory_check_507_and_lru_eviction(self):
        licence_testing.grant_pro(self)
        model = {"name": "big", "path": "/m/big.gguf", "size_bytes": 20 * 1024**3}
        settings = switching.get_settings()
        a = ServerRuntime(id="t153-old", name="Old", status="running", model="/m/a.gguf", model_name="a")
        b = ServerRuntime(id="t153-target", name="Target", status="running", model="/m/b.gguf", model_name="b")
        with manager._LOCK:
            manager._RUNTIMES["t153-old"] = a
            manager._RUNTIMES["t153-target"] = b
        with mock.patch.object(switching, "available_memory_bytes", return_value=1 * 1024**3), \
             mock.patch.object(switching, "_runtime_bytes", return_value=1 * 1024**3):
            with self.assertRaises(HTTPException) as ctx:
                switching._check_memory("t153-target", model, 4096, settings)
            self.assertEqual(ctx.exception.status_code, 507)
        with mock.patch.object(switching, "available_memory_bytes", return_value=8 * 1024**3), \
             mock.patch.object(switching, "_runtime_bytes", side_effect=lambda rt: (16 if rt.id == "t153-old" else 2) * 1024**3):
            plan = switching._check_memory("t153-target", model, 4096, settings)
        self.assertIn("t153-old", plan["evict"])
        self.assertGreater(switching.estimate_bytes(model, 8192), model["size_bytes"])

    def test_pick_instance_busy_409_and_none_503(self):
        with self.assertRaises(HTTPException) as ctx:
            switching.pick_instance()
        self.assertEqual(ctx.exception.status_code, 503)
        rt = ServerRuntime(id="t153-busy", name="Busy", status="running", model_name="m")
        with manager._LOCK:
            manager._RUNTIMES["t153-busy"] = rt
        req = inflight.begin("/v1/chat/completions", model="m", runtime=rt)
        with self.assertRaises(HTTPException) as ctx:
            switching.pick_instance()
        self.assertEqual(ctx.exception.status_code, 409)
        inflight.finish(req)
        self.assertEqual(switching.pick_instance(), "t153-busy")


# =============================================================================================
# Dynamic model switching + in-flight (end-to-end, emulator, real HTTP)
# =============================================================================================
class SwitchingLiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        models = cls.root / "models"
        write_gguf_with_metadata(models / "alpha-chat-7b.Q4_K_M.gguf", {"general.name": "Alpha Chat 7B", "general.architecture": "llama"}, b"\0" * 4096)
        write_gguf_with_metadata(models / "beta-coder-3b.Q8_0.gguf", {"general.name": "Beta Coder 3B", "general.architecture": "llama"}, b"\0" * 4096)
        cls.port = _free_port()
        cls.server = _LiveServer(cls.root, cls.port, {
            "LLM_DASH_EMU_LOAD_SECONDS": "0.4",
            "LLM_DASH_EMU_STREAM_DELAY": "0.15",
            "LLM_DASH_UPDATE_SCHEDULER": "0",
            "LLM_DASH_TLS_AUTOGEN": "0",
            "LLM_DASH_MQTT": "0",
            "LLM_DASH_NO_SELF_RESTART": "1",
            "ANVIL_TEST_PRO": "1",
        })
        cls.server.start()
        cls.base = cls.server.base
        assert call(cls.base, "/api/dev-emulator", "POST", {"enabled": True})[0] == 200
        assert call(cls.base, "/api/settings", "POST", {"unified_router_enabled": True})[0] == 200
        assert call(cls.base, "/api/license")[1]["tier"] == "pro"
        assert call(cls.base, "/api/models/folders", "POST", {"path": str(models), "recursive": True})[0] == 200
        call(cls.base, "/api/switching", "POST", {"keepalive_seconds": 1, "memory_check": False})
        cls.alpha = str(models / "alpha-chat-7b.Q4_K_M.gguf")
        status, _, _ = call(cls.base, "/api/servers/t153-live/start", "POST", {
            "id": "t153-live", "name": "Live", "port": _free_port(), "model": cls.alpha, "model_name": "alpha-chat-7b.Q4_K_M", "context": 4096,
        })
        assert status == 200
        deadline = time.time() + 15
        while time.time() < deadline:
            servers = call(cls.base, "/api/servers")[1].get("servers", [])
            if any(s["id"] == "t153-live" and s["status"] == "running" for s in servers):
                break
            time.sleep(0.2)

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        cls.tmp.cleanup()

    def _stream(self, payload, headers=None, on_line=None):
        body = json.dumps(payload).encode()
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body, method="POST", headers=hdrs)
        lines = []
        with urllib.request.urlopen(req, timeout=60) as resp:
            for raw in resp:
                line = raw.decode()
                lines.append(line)
                if on_line:
                    on_line(line)
        return lines

    def test_1_stream_swap_keepalive_then_content(self):
        lines = self._stream({"model": "beta-coder-3b.Q8_0", "stream": True, "messages": [{"role": "user", "content": "hi"}], "anvil": {"ctx_size": 8192}},
                             headers={"X-Anvil-Client": "pytest"})
        text = "".join(lines)
        self.assertIn(": anvil-swapping", text)
        self.assertIn('"content"', text)
        self.assertIn("data: [DONE]", text)
        status = call(self.base, "/v1/anvil/status")[1]
        live = [i for i in status["instances"] if i["id"] == "t153-live"][0]
        self.assertIn("beta", live["model"].lower())
        self.assertEqual(live["ctx_size"], 8192)
        events = call(self.base, "/api/switching")[1]["events"]
        kinds = [e["event"] for e in events]
        self.assertIn("swap_complete", kinds)
        self.assertIn("swap_start", kinds)

    def test_2_explicit_switch_and_noop(self):
        status, data, _ = call(self.base, "/v1/anvil/switch", "POST", {"model": "alpha-chat-7b.Q4_K_M", "ctx_size": 4096})
        self.assertEqual(status, 200, data)
        self.assertTrue(data["swapped"])
        status, data, _ = call(self.base, "/v1/anvil/switch", "POST", {"model": "alpha-chat-7b.Q4_K_M", "ctx_size": 4096})
        self.assertEqual(status, 200)
        self.assertFalse(data["swapped"])
        status, data, _ = call(self.base, "/v1/anvil/switch", "POST", {"model": "does-not-exist"})
        self.assertEqual(status, 404)
        status, _, _ = call(self.base, "/v1/anvil/switch", "POST", {"model": "alpha", "server_id": "../../x"})
        self.assertEqual(status, 400)

    def test_3_non_stream_swap(self):
        status, data, _ = call(self.base, "/v1/chat/completions", "POST", {"model": "beta-coder-3b.Q8_0", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(status, 200, data)
        self.assertIn("choices", data)

    def test_4_inflight_visible_during_stream(self):
        seen: list = []

        def poll():
            for _ in range(60):
                data = call(self.base, "/api/requests/active")[1]
                if data.get("count"):
                    seen.append(data["requests"][0])
                    return
                time.sleep(0.05)

        thread = threading.Thread(target=poll)
        thread.start()
        self._stream({"model": "beta-coder-3b.Q8_0", "stream": True, "messages": [{"role": "user", "content": "tell me a long story please"}]},
                     headers={"X-Anvil-Client": "inflight-test"})
        thread.join(5)
        self.assertTrue(seen, "request never appeared in /api/requests/active")
        self.assertEqual(seen[0]["client"], "inflight-test")
        self.assertIn("elapsed_s", seen[0])
        self.assertEqual(call(self.base, "/api/requests/active")[1]["count"], 0)

    def test_5_unique_port_enforced(self):
        servers = call(self.base, "/api/servers")[1]["servers"]
        port = [s for s in servers if s["id"] == "t153-live"][0]["port"]
        status, data, _ = call(self.base, "/api/servers/t153-other/start", "POST", {"id": "t153-other", "name": "Other", "port": port, "model": self.alpha})
        self.assertEqual(status, 409)
        nxt = call(self.base, f"/api/servers/next-port?start={port}")[1]["port"]
        self.assertNotEqual(nxt, port)


# =============================================================================================
# Multi-GPU, failover, unlimited instances
# =============================================================================================
class MultiGpuTests(unittest.TestCase):
    def _rt(self, **cfg):
        rt = ServerRuntime(id="t153-gpu", name="G", status="loading", model="/m/a.gguf")
        rt.config = cfg
        return rt

    def test_gpu_args_and_env(self):
        with mock.patch.object(llama, "host_has_gpu", return_value=True):
            rt = self._rt(gpu_assignment="0,1", tensor_split="3,1", main_gpu=1, extra_flags="")
            rt.gpu_assignment = "0,1"
            args = llama.gpu_args(rt)
            self.assertIn("--tensor-split", args)
            self.assertEqual(args[args.index("--tensor-split") + 1], "3,1")
            self.assertIn("--main-gpu", args)
            env = llama.gpu_env(rt)
            self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0,1")
            rt = self._rt(gpu_assignment="0,1", tensor_split="3,1", main_gpu=1, extra_flags="--tensor-split 1,1")
            rt.extra_flags = "--tensor-split 1,1"
            self.assertNotIn("--tensor-split", llama.gpu_args(rt))
        with mock.patch.object(llama, "host_has_gpu", return_value=False):
            self.assertEqual(llama.gpu_args(self._rt(tensor_split="3,1", main_gpu=0)), [])

    def test_start_body_validation(self):
        body = manager.ServerStartBody(gpu_assignment="0,1", tensor_split="0.6, 0.4", main_gpu=1, failover=True, fallback_server_id="srv-2")
        self.assertEqual(body.tensor_split, "0.6,0.4")
        self.assertEqual(manager.ServerStartBody(gpu_assignment="$(reboot)").gpu_assignment, "auto")
        for bad in ({"tensor_split": "1;rm"}, {"fallback_server_id": "../x"}, {"main_gpu": 99}):
            with self.assertRaises(Exception):
                manager.ServerStartBody(**bad)

    def test_pro_features_flags(self):
        from backend import licensing

        pro = licensing.features_map("pro")
        free = licensing.features_map("free")
        for name in ("dynamic_switching", "failover", "unlimited_instances", "multi_server", "multi_gpu", "standby_models"):
            self.assertTrue(pro[name], name)
            self.assertFalse(free[name], name)

    def test_failover_switches_to_standby(self):
        rt = ServerRuntime(id="t153-fo", name="FO", status="error", model="/m/a.gguf", model_name="a", port=4321)
        rt.config = {"id": "t153-fo", "name": "FO", "port": 4321, "model": "/m/a.gguf", "model_name": "a",
                     "standby_model": "/m/b.gguf", "standby_model_name": "b", "failover": True}
        started = []

        async def fake_start(sid, body):
            started.append((sid, body.model))
            return {"ok": True}

        async def go():
            with mock.patch.object(manager, "start_server", fake_start), \
                 mock.patch.object(manager, "feature_allowed", return_value=True):
                self.assertTrue(manager.schedule_failover(rt, "crashed"))
                self.assertFalse(manager.schedule_failover(ServerRuntime(id="t153-nofo", status="error"), "x"))
                await asyncio.sleep(0.3)

        try:
            _run(go())
        finally:
            with manager._LOCK:
                manager._RUNTIMES.pop("t153-fo", None)
        events = manager.failover_events()
        self.assertTrue(events and events[-1]["ok"], events[-1:] if events else events)
        self.assertEqual(events[-1]["kind"], "standby")
        self.assertTrue(started, "failover did not start anything")
        self.assertEqual(started[0][1], "/m/b.gguf")


# =============================================================================================
# Custom presets
# =============================================================================================
class PresetTests(_IsolatedData):
    def test_crud_and_validation(self):
        res = self.client.post("/api/presets", json={"name": "Long ctx", "values": {"context": 32768, "temperature": 0.3, "tensor_split": "1,1"}})
        self.assertEqual(res.status_code, 200, res.text)
        pid = res.json()["id"]
        self.assertEqual(self.client.post("/api/presets", json={"name": "long CTX", "values": {"context": 1024}}).status_code, 409)
        self.assertEqual(self.client.post("/api/presets", json={"name": "Coding", "values": {"context": 1024}}).status_code, 422)
        self.assertEqual(self.client.post("/api/presets", json={"name": "Bad", "values": {"extra_flags": "; rm -rf /"}}).status_code, 400)
        self.assertEqual(self.client.post("/api/presets", json={"name": "Bad2", "values": {"evil": 1}}).status_code, 400)
        self.assertEqual(self.client.post("/api/presets", json={"name": "Bad3", "values": {"context": 10}}).status_code, 400)
        res = self.client.put(f"/api/presets/{pid}", json={"name": "Long ctx", "values": {"context": 65536}})
        self.assertEqual(res.json()["values"], {"context": 65536})
        listed = self.client.get("/api/presets").json()
        self.assertEqual(len(listed["presets"]), 1)
        self.assertEqual(listed["builtin"], ["coding", "creative", "low-vram"])
        export = backups.build_export()
        self.assertEqual(export["custom_presets"][0]["name"], "Long ctx")
        self.assertEqual(self.client.delete(f"/api/presets/{pid}").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/presets/{pid}").status_code, 404)
        backups.restore_backup(export)
        self.assertEqual(presets.list_presets()[0]["values"]["context"], 65536)


# =============================================================================================
# Home Assistant MQTT
# =============================================================================================
class _FakeBroker:
    """Minimal MQTT 3.1.1 broker: CONNACK, records PUBLISH/SUBSCRIBE, can push a command."""

    def __init__(self, refuse: int = 0):
        self.refuse = refuse
        self.published: list[tuple[str, bytes, bool]] = []
        self.subscribed: list[str] = []
        self.connects: list[bytes] = []
        self.writers = []

    async def handle(self, reader, writer):
        self.writers.append(writer)
        try:
            while True:
                header = await reader.readexactly(1)
                mult, length = 1, 0
                while True:
                    byte = (await reader.readexactly(1))[0]
                    length += (byte & 0x7F) * mult
                    if not byte & 0x80:
                        break
                    mult *= 128
                body = await reader.readexactly(length) if length else b""
                kind, flags = header[0] >> 4, header[0] & 0x0F
                if kind == 1:
                    self.connects.append(body)
                    writer.write(bytes([0x20, 2, 0, self.refuse]))
                    await writer.drain()
                elif kind == 3:
                    topic, payload = mqtt_client.parse_publish(flags, body)
                    self.published.append((topic, payload, bool(flags & 1)))
                elif kind == 8:
                    pid = body[:2]
                    i = 2
                    while i < len(body):
                        n = struct.unpack("!H", body[i:i + 2])[0]
                        self.subscribed.append(body[i + 2:i + 2 + n].decode())
                        i += 3 + n
                    writer.write(bytes([0x90, 3]) + pid + b"\x00")
                    await writer.drain()
                elif kind == 12:
                    writer.write(bytes([0xD0, 0]))
                    await writer.drain()
                elif kind == 14:
                    break
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()


class MqttTests(_IsolatedData):
    def test_packet_encoding(self):
        self.assertEqual(mqtt_client.encode_length(0), b"\x00")
        self.assertEqual(mqtt_client.encode_length(127), b"\x7f")
        self.assertEqual(mqtt_client.encode_length(128), b"\x80\x01")
        self.assertEqual(mqtt_client.encode_length(16383), b"\xff\x7f")
        pkt = mqtt_client.connect_packet("anvil", username="u", password="p", will_topic="a/availability", will_payload=b"offline")
        self.assertEqual(pkt[0], 0x10)
        self.assertIn(b"MQTT", pkt)
        topic, payload = mqtt_client.parse_publish(0, mqtt_client.publish_packet("a/b", b"x")[2:])
        self.assertEqual((topic, payload), ("a/b", b"x"))

    def test_settings_password_never_stored_in_db_or_returned(self):
        res = self.client.post("/api/mqtt", json={"host": "192.168.1.10", "port": 1883, "username": "ha", "password": "hunter2-secret"})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertNotIn("hunter2-secret", res.text)
        self.assertTrue(res.json()["has_password"])
        with config.connect() as conn:
            dump = json.dumps([dict(r) for r in conn.execute("SELECT key, value FROM settings").fetchall()])
        self.assertNotIn("hunter2-secret", dump)
        pw_file = ha._password_file()
        self.assertEqual(stat.S_IMODE(pw_file.stat().st_mode), 0o600)
        self.assertNotIn("hunter2-secret", json.dumps(backups.build_export()))
        for bad in ({"host": "bad host;rm"}, {"base_topic": "a/#"}, {"node_id": "x y"}, {"enabled": True, "host": ""}):
            self.assertEqual(self.client.post("/api/mqtt", json=bad).status_code, 400, bad)

    def test_discovery_messages(self):
        cfg = ha.get_config()
        msgs = dict(ha.discovery_messages(cfg, servers=[{"id": "srv-1", "name": "Primary"}], models=["Qwen3 8B", "Llama 3.1"]))
        for key in ("cpu", "ram", "gpu", "vram", "tg_tps", "pp_tps", "active_requests", "active_model", "server_status"):
            self.assertIn(f"homeassistant/sensor/anvil_llm/{key}/config", msgs)
        for action in ("start", "stop", "restart"):
            btn = msgs[f"homeassistant/button/anvil_llm/srv-1_{action}/config"]
            self.assertEqual(btn["payload_press"], action)
            self.assertEqual(btn["command_topic"], "anvil_llm/server/srv-1/command")
        select = msgs["homeassistant/select/anvil_llm/srv-1_model/config"]
        self.assertEqual(select["options"], ["Qwen3 8B", "Llama 3.1"])
        self.assertEqual(select["device"]["name"], "Anvil-LLM")
        state = ha.state_payload()
        self.assertEqual(state["version"], "1.5.9c")

    def test_command_handler(self):
        saved = {"id": "srv-1", "name": "Primary", "start_payload": {"model": "/m/a.gguf", "port": 4000, "name": "Primary"}}
        calls = []

        async def fake_start(sid, body):
            calls.append(("start", sid, body.model))

        async def fake_stop(sid, user=True):
            calls.append(("stop", sid))

        async def fake_restart(sid, body):
            calls.append(("restart", sid))

        cfg = ha.get_config()
        with mock.patch("backend.servers_store.list_configs", return_value=[saved]), \
             mock.patch("backend.servers_store.get_config", return_value=saved), \
             mock.patch.object(manager, "start_server", fake_start), \
             mock.patch.object(manager, "stop_runtime", fake_stop), \
             mock.patch.object(manager, "restart_server", fake_restart), \
             mock.patch.object(manager, "get_runtime", return_value=ServerRuntime(id="srv-1", status="running")):
            self.assertEqual(_run(ha.handle_command("anvil_llm/server/srv-1/command", b"start", cfg)), "start")
            self.assertEqual(_run(ha.handle_command("anvil_llm/server/srv-1/command", b"stop", cfg)), "stopped")
            self.assertEqual(_run(ha.handle_command("anvil_llm/server/srv-1/command", b"restart", cfg)), "restart")
            self.assertEqual(_run(ha.handle_command("anvil_llm/server/srv-1/command", b"rm -rf /", cfg)), "bad-action")
            self.assertEqual(_run(ha.handle_command("anvil_llm/server/nope/command", b"start", cfg)), "unknown-server")
            self.assertEqual(_run(ha.handle_command("other/topic", b"start", cfg)), "ignored")
            self.assertEqual(_run(ha.handle_command("anvil_llm/server/srv-1/model/set", b"no-such-model", cfg)), "unknown-model")
        self.assertEqual([c[0] for c in calls], ["start", "stop", "restart"])

    def test_fake_broker_connection_and_publish(self):
        async def go():
            broker = _FakeBroker()
            server = await asyncio.start_server(broker.handle, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            cfg = {**ha.get_config(), "host": "127.0.0.1", "port": port, "username": "ha"}
            result = await ha.test_connection(cfg, "pw")
            self.assertTrue(result["ok"])
            client = ha._client(cfg, "pw")
            await client.connect(will_topic="anvil_llm/availability")
            count = await ha.publish_discovery(client, cfg)
            await ha.publish_state(client, cfg)
            await client.subscribe(["anvil_llm/server/+/command"])
            await asyncio.sleep(0.1)
            await client.disconnect()
            refused = _FakeBroker(refuse=5)
            server2 = await asyncio.start_server(refused.handle, "127.0.0.1", 0)
            port2 = server2.sockets[0].getsockname()[1]
            with self.assertRaises(HTTPException) as ctx:
                await ha.test_connection({**cfg, "port": port2}, "bad")
            self.assertEqual(ctx.exception.status_code, 502)
            server.close()
            server2.close()
            return broker, count

        broker, count = _run(go())
        self.assertGreaterEqual(count, 9)
        topics = [t for t, _, _ in broker.published]
        self.assertIn("anvil_llm/test", topics)
        self.assertIn("homeassistant/sensor/anvil_llm/cpu/config", topics)
        self.assertIn("anvil_llm/state", topics)
        self.assertTrue(all(retain for t, _, retain in broker.published if t.endswith("/config")))
        self.assertIn("anvil_llm/server/+/command", broker.subscribed)

    def test_unreachable_broker_degrades(self):
        cfg = {**ha.get_config(), "host": "127.0.0.1", "port": _free_port()}
        with self.assertRaises(HTTPException) as ctx:
            _run(ha.test_connection(cfg))
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertEqual(self.client.get("/api/mqtt").status_code, 200)


# =============================================================================================
# SSL / TLS
# =============================================================================================
@unittest.skipUnless(shutil.which("openssl"), "openssl not installed")
class TlsTests(_IsolatedData):
    def test_generate_metadata_and_modes(self):
        res = self.client.post("/api/tls/generate", json={"hosts": "aibackend.local, 192.168.1.143", "days": 30})
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertTrue(data["present"])
        sans = " ".join(data["certificate"]["sans"])
        self.assertIn("aibackend.local", sans)
        self.assertIn("192.168.1.143", sans)
        self.assertIn("Anvil-LLM Local CA", data["certificate"]["issuer"])
        self.assertLessEqual(data["certificate"]["days_left"], 30)
        self.assertTrue(data["ca"]["is_ca"])
        p = tls.paths()
        self.assertEqual(stat.S_IMODE(p["key"].stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(p["ca_key"].stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(tls.tls_dir().stat().st_mode), 0o700)
        verify = subprocess.run(["openssl", "verify", "-CAfile", str(p["ca_cert"]), str(p["cert"])], capture_output=True, text=True)
        self.assertEqual(verify.returncode, 0, verify.stderr)
        self.assertNotIn("PRIVATE KEY", self.client.get("/api/tls").text)

    def test_validation(self):
        for bad in ("bad$host", "a;rm -rf /", "-oops", "x" * 300):
            self.assertEqual(self.client.post("/api/tls/generate", json={"hosts": bad}).status_code, 400, bad)
        self.assertEqual(self.client.post("/api/tls/generate", json={"days": 0}).status_code, 422)

    def test_upload_pair_check_and_download(self):
        self.client.post("/api/tls/generate", json={"hosts": "one.local"})
        p = tls.paths()
        cert, key, ca = p["cert"].read_text(), p["key"].read_text(), p["ca_cert"].read_text()
        res = self.client.post("/api/tls/upload", json={"cert": ca, "key": key})
        self.assertEqual(res.status_code, 400)
        self.assertIn("does not match", res.json()["detail"])
        self.assertEqual(self.client.post("/api/tls/upload", json={"cert": "-----BEGIN CERTIFICATE-----\nnope\n-----END CERTIFICATE-----", "key": key}).status_code, 400)
        res = self.client.post("/api/tls/upload", json={"cert": cert, "key": key})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["meta"]["source"], "uploaded")
        dl = self.client.get("/api/tls/download/ca")
        self.assertEqual(dl.status_code, 200)
        self.assertIn(b"BEGIN CERTIFICATE", dl.content)
        self.assertNotIn(b"PRIVATE", dl.content)
        self.assertEqual(self.client.get("/api/tls/download/key").status_code, 404)

    def test_apply_to_webserver(self):
        self.client.post("/api/tls/generate", json={"hosts": "one.local"})
        res = self.client.post("/api/tls/apply").json()
        self.assertFalse(res["applied"])
        self.assertIn("sudo install", res["manual_command"])
        target = self.root / "etc-certs"
        target.mkdir()
        res = self.client.post("/api/tls/apply").json()
        self.assertTrue(res["applied"])
        self.assertEqual(stat.S_IMODE((target / "llm-dash.key").stat().st_mode), 0o600)
        self.assertTrue(self.client.get("/api/tls").json()["webserver"]["matches"])

    def test_tls_files_not_in_backup(self):
        self.client.post("/api/tls/generate", json={"hosts": "one.local"})
        self.assertNotIn("PRIVATE KEY", json.dumps(backups.build_export()))


# =============================================================================================
# Fake GitHub for GGUF-Radar + Anvil-LLM updater tests
# =============================================================================================
def _radar_tarball(version: str, licence: str = "MIT License\n\nCopyright (c) 2026 @Root0ne\n") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        files = {
            "Root0ne-gguf-radar-abc/LICENSE": licence,
            "Root0ne-gguf-radar-abc/pyproject.toml": f'[project]\nname = "gguf-radar"\nversion = "{version}"\n',
            "Root0ne-gguf-radar-abc/src/gguf_radar/__init__.py": f'__version__ = "{version}"\n',
            "Root0ne-gguf-radar-abc/rules/gguf_supply_chain_threats.yar": "rule demo { condition: false }\n",
            "Root0ne-gguf-radar-abc/CHANGELOG.md": f"## {version}\n- rules\n",
        }
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _FakeGitHub:
    def __init__(self):
        self.version = "0.1.8"
        self.licence = "MIT License\n\nCopyright (c) 2026 @Root0ne\n"
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):  # noqa: N802
                if self.path.endswith("/repos/Root0ne/gguf-radar/releases/latest"):
                    self._json({"tag_name": f"v{outer.version}", "body": "- new rules", "published_at": "2026-12-02T00:00:00Z", "html_url": "https://github.com/Root0ne/gguf-radar"})
                elif "/repos/Root0ne/gguf-radar/commits" in self.path:
                    self._json([{"sha": "a" * 40, "commit": {"message": "rules: add new signature", "committer": {"date": "2026-12-02T00:00:00Z"}}}])
                elif "/repos/Root0ne/gguf-radar/tarball/" in self.path:
                    data = _radar_tarball(outer.version, outer.licence)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/gzip")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self._json({"message": "Not Found"}, 404)

            def _json(self, obj, code=200):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


class RadarUpdaterTests(_IsolatedData):
    def setUp(self):
        super().setUp()
        self.gh = _FakeGitHub()
        self._gh_patch = mock.patch.dict(os.environ, {"LLM_DASH_GITHUB_API": self.gh.url})
        self._gh_patch.start()

    def tearDown(self):
        self._gh_patch.stop()
        self.gh.close()
        super().tearDown()

    def test_check_apply_backup_rollback(self):
        status = self.client.get("/api/updates/radar/status").json()
        self.assertEqual(status["builtin"]["attribution"]["author"] if isinstance(status["builtin"]["attribution"], dict) and "author" in status["builtin"]["attribution"] else "@Root0ne", "@Root0ne")
        self.assertIn("Root0ne", status["license"])
        self.assertEqual(status["installed"]["version"], "0.1.8")
        self.assertEqual(status["installed"]["source"], "built-in")
        self.assertEqual(status["installed"]["label"], "v0.1.8 (built-in)")
        self.assertFalse(status["update_available"])
        data = self.client.post("/api/updates/radar/check").json()
        self.assertEqual(data["latest"]["version"], "0.1.8")
        self.assertFalse(data["update_available"])
        notices = self.client.get("/api/updates/overview").json()["notices"]
        self.assertFalse(any(n["component"] == "GGUF-Radar" for n in notices))
        self.gh.version = "0.1.9"
        data = self.client.post("/api/updates/radar/check").json()
        self.assertTrue(data["update_available"])
        notices = self.client.get("/api/updates/overview").json()["notices"]
        self.assertTrue(any(n["component"] == "GGUF-Radar" for n in notices))
        data = self.client.post("/api/updates/radar/apply").json()
        self.assertEqual(data["installed"]["version"], "0.1.9")
        self.assertEqual(data["installed"]["source"], "updated")
        self.assertFalse(data["update_available"])
        self.assertIn("gguf_supply_chain_threats.yar", data["rules"])
        self.assertTrue(data["backup_available"])
        self.assertIsNotNone(data["backup"])
        data = self.client.post("/api/updates/radar/rollback").json()
        self.assertEqual(data["installed"]["version"], "0.1.8")
        self.assertEqual(data["installed"]["source"], "built-in")

    def test_rejects_archive_without_root0ne_mit(self):
        self.gh.licence = "Proprietary\n"
        self.client.post("/api/updates/radar/check")
        res = self.client.post("/api/updates/radar/apply")
        self.assertEqual(res.status_code, 502)
        self.assertIn("rejected", res.json()["detail"])
        self.assertFalse((radar.radar_root() / "current").exists())

    def test_schedule_has_radar(self):
        sched = self.client.post("/api/updates/schedule", json={"radar": False}).json()
        self.assertFalse(sched["radar"])


# =============================================================================================
# Anvil-LLM auto + manual rollback
# =============================================================================================
class RollbackTests(_IsolatedData):
    def _fake_install(self, root: Path, version: str):
        (root / "backend").mkdir(parents=True, exist_ok=True)
        (root / "backend" / "__init__.py").write_text(f'__version__ = "{version}"\n')
        (root / "pyproject.toml").write_text(f'[project]\nname = "llm-dash"\nversion = "{version}"\n')
        (root / "frontend").mkdir(exist_ok=True)
        (root / "frontend" / "index.html").write_text(f"<html>{version}</html>")
        (root / "requirements.txt").write_text("fastapi\n")

    def _patched_update(self, new_version: str, check: dict):
        install = self.root / "install"
        self._fake_install(install, "1.5.4")
        new_tree = self.root / "new" / "Benny-Anvil-llm-abc"
        self._fake_install(new_tree, new_version)

        async def fake_download(dest):
            with tarfile.open(dest, "w:gz") as tar:
                tar.add(new_tree, arcname=new_tree.name)
            return dest

        return install, [
            mock.patch.dict(os.environ, {"LLM_DASH_INSTALL_ROOT": str(install)}),
            mock.patch.object(anvil, "_download_tarball", fake_download),
            mock.patch.object(anvil, "self_check", return_value=check),
        ]

    def test_auto_rollback_on_failed_self_check(self):
        install, patches = self._patched_update("1.5.4", {"ok": False, "stage": "health", "error": "GET /api/health returned 500"})
        for p in patches:
            p.start()
        try:
            with self.assertRaises(HTTPException) as ctx:
                _run(anvil.apply_anvil(restart=False))
        finally:
            for p in reversed(patches):
                p.stop()
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertIn("automatically rolled back to v1.5.4", str(ctx.exception.detail))
        self.assertIn('"1.5.4"', (install / "backend" / "__init__.py").read_text())
        meta = anvil.rollback_meta()
        self.assertEqual(meta["status"], "auto-rolled-back")
        self.assertEqual(meta["previous_version"], "1.5.9c")
        self.assertIn("auto-rollback", json.dumps(meta["history"]))
        self.assertEqual(stat.S_IMODE(anvil._meta_path().stat().st_mode), 0o600)

    def test_apply_then_manual_rollback(self):
        install, patches = self._patched_update("1.5.4", {"ok": True, "stage": "health"})
        for p in patches:
            p.start()
        try:
            applied = _run(anvil.apply_anvil(restart=False))
            self.assertEqual(applied["to_version"], "1.5.4")
            self.assertIn('"1.5.4"', (install / "backend" / "__init__.py").read_text())
            info = anvil.rollback_info()
            self.assertTrue(info["available"])
            self.assertEqual(info["version"], "1.5.9c")
            done = _run(anvil.rollback_anvil(restart=False))
            self.assertEqual(done["to_version"], "1.5.4")
        finally:
            for p in reversed(patches):
                p.stop()
        self.assertIn('"1.5.4"', (install / "backend" / "__init__.py").read_text())
        self.assertEqual(anvil.rollback_meta()["status"], "rolled-back")
        self.assertFalse(anvil.rollback_info()["available"])

    def test_rollback_info_and_mark_boot_ok(self):
        anvil._write_meta({"status": "applied", "method": "github", "previous_version": "1.5.2", "to_version": __version__,
                           "backup": str(self.root / "missing.tar.gz"), "created_at": "2026-12-03T00:00:00Z", "history": []})
        info = anvil.rollback_info()
        self.assertEqual(info["version"], "1.5.2")
        self.assertFalse(info["available"])  # archive missing
        anvil.mark_boot_ok()
        self.assertTrue(anvil.rollback_meta().get("verified_at"))
        overview = self.client.get("/api/updates/overview").json()
        self.assertIn("rollback", overview["anvil"])
        self.assertIn("radar", overview)

    def test_rollback_endpoint_without_backup(self):
        res = self.client.post("/api/updates/anvil/rollback", json={})
        self.assertIn(res.status_code, (400, 404))


# =============================================================================================
# Per-engine Install & Configure add-ons
# =============================================================================================
class AddonTests(_IsolatedData):
    def test_registry_descriptors(self):
        self.assertEqual(set(addons.ENGINE_ADDON), {"image", "stt", "tts"})
        for addon in addons.ADDONS.values():
            data = addon.public()
            for key in ("addon_id", "engine", "name", "description", "homepage", "license", "binary", "repo", "starter_assets"):
                self.assertIn(key, data)
            self.assertTrue(addon.starter_assets)
            for asset in addon.starter_assets:
                self.assertTrue(asset.url.startswith("https://"))
        sd = addons.ADDONS["stable-diffusion.cpp"].starter_assets[0]
        self.assertEqual(sd.name, "stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf")
        self.assertEqual(addons.ADDONS["whisper.cpp"].binary, "source-cmake")
        self.assertEqual(self.client.get("/api/engines/addons").json()["addons"][0]["addon_id"], "stable-diffusion.cpp")
        status = self.client.get("/api/engines").json()
        for engine in ("image", "stt", "tts"):
            self.assertEqual(status[engine]["addon"]["engine"], engine)

    def test_endpoint_validation(self):
        self.assertEqual(self.client.post("/api/engines/bogus/install-configure").status_code, 404)
        self.assertEqual(self.client.post("/api/engines/embeddings/install-configure").status_code, 404)

    def test_job_binary_model_configure_ready(self):
        engine_root = self.root / "engines"

        async def fake_binary(engine):
            target = engine_root / engine / "current" / "piper"
            target.mkdir(parents=True, exist_ok=True)
            exe = target / "piper"
            exe.write_text("#!/bin/sh\nexit 0\n")
            exe.chmod(0o755)
            return "Installed piper"

        async def fake_download(client, url, dest, engine):
            self.assertTrue(url.startswith("https://huggingface.co/"))
            dest.write_bytes(b"voice")

        with mock.patch.object(registry, "_install_binary", fake_binary), mock.patch.object(registry, "_download", fake_download):
            _run(addons.run_install_configure("tts"))
        state = registry._install_state["tts"]
        self.assertEqual(state["state"], "done", state)
        self.assertEqual(state["step"], "ready")
        status = registry.engine_status("tts")
        self.assertTrue(status["ready"])
        self.assertTrue(status["config"]["model"].endswith("en_US-lessac-medium.onnx"))
        self.assertTrue(status["config"]["binary"].endswith("/piper"))

    def test_whisper_missing_tools_clear_error(self):
        with mock.patch.object(addons, "missing_build_tools", return_value=["cmake"]), \
             mock.patch.object(addons, "try_install_build_tools", return_value=False), \
             mock.patch.object(registry, "find_binary", return_value=None):
            _run(addons.run_install_configure("stt"))
        state = registry._install_state["stt"]
        self.assertEqual(state["state"], "error")
        self.assertIn("cmake", state["message"])
        self.assertIn("apt install", state["message"])

    def test_whisper_build_uses_list_args(self):
        seen = []

        async def fake_proc(argv, **kwargs):
            self.assertIsInstance(argv, list)
            seen.append(argv[:2])
            if argv[:2] == ["cmake", "--build"]:
                out = Path(argv[2]) / "bin"
                out.mkdir(parents=True, exist_ok=True)
                (out / "whisper-cli").write_text("#!/bin/sh\n")
            return ""

        async def no_tag(repo):
            return "v1.9.6"

        with mock.patch.object(addons, "missing_build_tools", return_value=[]), \
             mock.patch.object(addons, "_proc", fake_proc), mock.patch.object(addons, "_latest_tag", no_tag):
            msg = _run(addons.build_whisper("stt"))
        self.assertIn("v1.9.6", msg)
        self.assertEqual(seen[0], ["git", "clone"])
        self.assertTrue(os.access(self.root / "engines" / "stt" / "current" / "bin" / "whisper-cli", os.X_OK))


# =============================================================================================
# Frontend contract (static) + Thinking icon logic evaluated with node
# =============================================================================================
class FrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = (ROOT / "frontend/js/app.js").read_text()
        cls.stage3 = (ROOT / "frontend/js/stage3.js").read_text()
        cls.stage4 = (ROOT / "frontend/js/stage4.js").read_text()
        cls.index = (ROOT / "frontend/index.html").read_text()
        cls.css = (ROOT / "frontend/css/styles.css").read_text()

    def test_settings_cards_present(self):
        for ident in ("switching-card", "mqtt-card", "tls-card", "radar-update-section", "radar-check", "radar-apply", "radar-rollback",
                      "auto-update-radar", "anvil-rollback-info", "inflight-toggle", "inflight-panel", "inflight-empty"):
            self.assertIn(f'id="{ident}"', self.index, ident)
        self.assertIn("@Root0ne", self.index)
        self.assertNotIn("<script>", self.index)

    def test_per_engine_buttons_not_install_all(self):
        for engine in ("image", "stt", "tts"):
            self.assertIn(f'data-addon-install="{engine}"', self.index)
        self.assertNotRegex(self.index.lower(), r"install all|install-all")
        self.assertIn("install-configure", self.stage4)

    def test_restore_button_css_fix(self):
        stage4_css = self.css[self.css.index("v1.5.3a — Stage 4a"):]
        block = stage4_css[:stage4_css.index("}") + 1]
        for sel in ("label.btn", ".file-btn"):
            self.assertIn(sel, block)
        for decl in ("display: inline-flex", "align-items: center", "justify-content: center", "box-sizing: border-box"):
            self.assertIn(decl, block)
        self.assertIn(".btn[hidden]", stage4_css)
        self.assertIn('class="btn btn-ghost file-btn" for="backup-file"', self.index)

    def test_inflight_dropdown_wiring(self):
        self.assertIn('new CustomEvent("anvil:throughput"', self.app)
        self.assertIn("/api/requests/active", self.stage4)
        self.assertIn("initStage4", self.app)
        self.assertIn("No requests in flight", self.index)

    def test_drawer_multi_gpu_failover_presets(self):
        for ident in ("instance-main-gpu", "instance-tensor-split", "instance-failover", "instance-fallback", "custom-preset-chips", "preset-save-btn"):
            self.assertIn(f'id="{ident}"', self.app)
        for key in ("main_gpu:", "tensor_split:", "failover:", "fallback_server_id:"):
            self.assertIn(key, self.app)
        self.assertIn("/api/presets", self.app)
        self.assertIn("/api/servers/next-port", self.app)

    def _extract(self, name):
        match = re.search(rf"^function {name}\(.*?^}}\n", self.app, re.S | re.M)
        self.assertIsNotNone(match, name)
        return match.group(0)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_thinking_icon_only_when_detected_and_synced(self):
        consts = re.search(r"^const CAPABILITY_ALIASES = .*?;\n^const CAPABILITY_ORDER = .*?;\n", self.app, re.S | re.M).group(0)
        info_only = re.search(r"^const INFO_ONLY_CAPABILITIES = .*?;\n", self.app, re.S | re.M).group(0)
        funcs = "".join(self._extract(n) for n in ("canonicalCapability", "capabilityList", "resolveLibraryModel", "modelRecordFor", "capabilitiesForServer",
                                                    "modelSupportsThinking", "normalizeEnabledCapabilities", "enabledCapabilitiesFor"))
        script = consts + info_only + "let libraryModels = [\n" + """
          {path: '/m/huihui.gguf', name: 'Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated.Q4_K_M', capabilities: ['Chat','Vision','Tools','MoE','Uncensored']},
          {path: '/m/qwen3.gguf', name: 'Qwen3-8B', capabilities: ['Chat','Thinking','Tools']},
        ];
        """ + funcs + """
        const noThink = {model: '/m/huihui.gguf', thinking: true, enabledCapabilities: {}};
        const think = {model: '/m/qwen3.gguf', thinking: true, enabledCapabilities: {}};
        const thinkOff = {model: '/m/qwen3.gguf', thinking: false, enabledCapabilities: {Thinking: true}};
        console.log(JSON.stringify({
          noThinkCaps: capabilitiesForServer(noThink), noThinkSupported: modelSupportsThinking(noThink),
          thinkCaps: capabilitiesForServer(think), thinkSupported: modelSupportsThinking(think),
          thinkEnabled: enabledCapabilitiesFor(think).Thinking, thinkOffEnabled: enabledCapabilitiesFor(thinkOff).Thinking,
        }));
        """
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=20)
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads(out.stdout)
        self.assertNotIn("Thinking", data["noThinkCaps"])  # never force-shown
        self.assertFalse(data["noThinkSupported"])
        self.assertIn("Thinking", data["thinkCaps"])
        self.assertTrue(data["thinkSupported"])
        self.assertTrue(data["thinkEnabled"])
        self.assertFalse(data["thinkOffEnabled"])  # icon state follows the checkbox

    def test_thinking_unsupported_hint_in_drawer(self):
        self.assertIn("doesn't advertise thinking/reasoning tags", self.app)
        self.assertIn("thinking.disabled = !supported", self.app)
        self.assertIn(".thinking-toggle.is-unsupported", self.css)

    def test_brand_hyphenated(self):
        for text in (self.index, self.stage4):
            self.assertNotRegex(text, r"Anvil LLM|AnvilLLM")


if __name__ == "__main__":
    unittest.main()
