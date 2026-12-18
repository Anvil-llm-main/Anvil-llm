"""v1.4.3: delete inference server + optional inference API key."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from subprocess import DEVNULL, Popen
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ggufutil import write_gguf_with_metadata  # noqa: E402

from backend import __version__, inference_key  # noqa: E402
from backend.runner import llama  # noqa: E402
from backend.runner.base import ServerRuntime  # noqa: E402

FAKE_SERVER = textwrap.dedent(
    """
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    port = int(sys.argv[sys.argv.index("--port") + 1])
    alias = sys.argv[sys.argv.index("--alias") + 1]
    key = os.environ.get("LLAMA_API_KEY", "")
    print("fake args: " + " ".join(sys.argv[1:]), flush=True)
    print("fake auth: " + ("on" if key else "off"), flush=True)
    class H(BaseHTTPRequestHandler):
        def _send(self, payload, code=200):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def _ok(self):
            return not key or self.headers.get("Authorization") == "Bearer " + key
        def do_GET(self):
            if self.path == "/health":
                return self._send({"status": "ok"})
            if not self._ok():
                return self._send({"error": {"message": "Invalid API Key"}}, 401)
            if self.path == "/v1/models":
                return self._send({"object": "list", "data": [{"id": alias, "object": "model"}]})
            self.send_error(404)
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length) or b"{}")
            if not self._ok():
                return self._send({"error": {"message": "Invalid API Key"}}, 401)
            text = req["messages"][-1]["content"]
            self._send({"object": "chat.completion", "model": alias,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "real:" + text}, "finish_reason": "stop"}]})
        def log_message(self, *a):
            return
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
    """
)


def call(base, path, method="GET", payload=None, headers=None, timeout=30):
    body = json.dumps(payload).encode() if payload is not None else None
    hdrs = dict(headers or {})
    if body:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=body, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"detail": raw}


class UnitTests(unittest.TestCase):
    def test_key_generation_format_and_masking(self):
        key = inference_key.generate_key()
        self.assertTrue(key.startswith("anvil-sk-"))
        self.assertGreaterEqual(len(key), len("anvil-sk-") + 40)
        self.assertNotEqual(key, inference_key.generate_key())
        masked = inference_key.mask(key)
        self.assertNotIn(key[-12:], masked)
        self.assertTrue(masked.startswith(key[:13]))

    def test_llama_env_carries_key_not_argv(self):
        env = llama._env_for(Path("/opt/core/llama-server"), "anvil-sk-secret")
        self.assertEqual(env["LLAMA_API_KEY"], "anvil-sk-secret")
        runtime = ServerRuntime(id="s", port=1240, model="/m/t.gguf", model_name="t", context=2048, layers=0)
        runtime.config = {}
        command = llama.build_command(Path("/opt/core/llama-server"), runtime)
        self.assertNotIn("--api-key", command)
        self.assertFalse(any("secret" in part for part in command))
        with mock.patch.dict(os.environ, {"LLAMA_API_KEY": "stale"}):
            self.assertNotIn("LLAMA_API_KEY", llama._env_for(Path("/x/llama-server"), None))

    def test_frontend_contract(self):
        index = (ROOT / "frontend/index.html").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        self.assertIn(f'__version__ = "{__version__}"', (ROOT / "backend/__init__.py").read_text())
        self.assertIn(f"Anvil-LLM v{__version__}", index)
        for needle in (
            'id="inference-key-card"', 'id="toggle-inference-key"', 'id="inference-key-value"',
            'id="inference-key-show"', 'id="inference-key-copy"', 'id="inference-key-regenerate"',
            "Authorization: Bearer", 'id="delete-server-modal"', 'id="delete-server-confirm"',
        ):
            self.assertIn(needle, index)
        self.assertIn('type="password" id="inference-key-value" readonly', index)
        self.assertIn("openDeleteServerModal", app)
        self.assertIn("btn-delete-server", app)
        self.assertIn("if (servers.length > 1) {", app)
        self.assertIn("?configured=${servers.length}", app)
        self.assertIn('method: "DELETE"', app)
        # key actions never ping the notification bell: no showToast success calls in the key code
        key_block = app.split("/* === INFERENCE API KEY === */")[1].split("/* === INFERENCE MODE")[0]
        self.assertNotIn("pushNotification", key_block)
        self.assertNotIn('showToast("', key_block.replace("showToast(error.message", ""))
        self.assertNotIn("innerHTML", key_block)
        # delete is routine -> no notification except errors
        delete_block = app.split("/* === DELETE SERVER === */")[1].split("/* === INFERENCE API KEY === */")[0]
        self.assertNotIn("notify: true", delete_block)
        self.assertNotIn("innerHTML", delete_block)
        self.assertIn("/* ---- v1.4.3:", css)
        for text in (index, app):
            self.assertNotIn("onclick=", text)


class LiveApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.model = root / "models" / "Tiny-Q4_K_M.gguf"
        cls.model.parent.mkdir(parents=True)
        write_gguf_with_metadata(cls.model, {})
        fake = root / "core" / "llama-server"
        fake.parent.mkdir(parents=True)
        fake.write_text(f"#!{sys.executable}\n" + FAKE_SERVER)
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        env = os.environ.copy()
        env.update(
            {
                "LLM_DASH_DATA_DIR": str(root / "data"),
                "LLM_DASH_LLAMA_SERVER": str(fake),
                "LLM_DASH_LLAMA_CORE_DIR": str(root / "llama-core"),
            }
        )
        cls.base = "http://127.0.0.1:8785"
        cls.proc = Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8785", "--log-level", "warning"],
            cwd=str(ROOT), env=env, stdout=DEVNULL, stderr=DEVNULL,
        )
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                if call(cls.base, "/api/health", timeout=2)[0] == 200:
                    break
            except Exception:
                time.sleep(0.2)
        call(cls.base, "/api/dev-emulator", "POST", {"enabled": False})
        call(cls.base, "/api/settings", "POST", {"unified_router_enabled": True})

    @classmethod
    def tearDownClass(cls):
        for sid in ("a", "b", "key", "locked-1", "locked-2"):
            try:
                call(cls.base, f"/api/servers/{sid}/stop", "POST", {})
            except Exception:
                pass
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=10)
        except Exception:
            cls.proc.kill()
        cls.tmp.cleanup()

    def start(self, sid, port, model=None):
        status, body = call(
            self.base, f"/api/servers/{sid}/start", "POST",
            {"name": f"Srv {sid}", "port": port, "model": str(model or self.model), "model_name": f"tiny-{sid}", "threads": 1},
        )
        self.assertEqual(status, 200, body)
        return body

    def wait_status(self, sid, wanted, timeout=20):
        deadline = time.time() + timeout
        runtime = {}
        while time.time() < deadline:
            runtime = next((s for s in call(self.base, "/api/servers")[1]["servers"] if s["id"] == sid), {})
            if runtime.get("status") in wanted:
                return runtime
            time.sleep(0.2)
        self.fail(f"{sid} never reached {wanted}: {runtime}")

    def ids(self):
        return {s["id"] for s in call(self.base, "/api/servers")[1]["servers"]}

    def port_open(self, port):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return True
        except Exception:
            return False

    # ---- delete ----

    def test_1_delete_stops_running_server_and_protects_last(self):
        # an errored server first (Free mode allows one running server at a time)
        self.start("b", 18802, model=self.model.parent / "missing.gguf")
        self.wait_status("b", {"error"})
        self.start("a", 18801)
        self.wait_status("a", {"running"})
        self.assertTrue(self.port_open(18801))
        status, result = call(self.base, "/api/servers/a", "DELETE")
        self.assertEqual(status, 200, result)
        self.assertTrue(result["removed"])
        self.assertNotIn("a", self.ids())
        time.sleep(0.5)
        self.assertFalse(self.port_open(18801), "llama-server must be stopped before removal")
        logs = " ".join(item["msg"] for item in call(self.base, "/api/logs")[1]["logs"])
        self.assertIn("server removed", logs)
        # b is now the only server the backend knows about
        status, result = call(self.base, "/api/servers/b", "DELETE")
        self.assertEqual(status, 400, result)
        self.assertIn("last remaining server", result["detail"])
        self.assertIn("b", self.ids())
        status, result = call(self.base, "/api/servers/b?configured=1", "DELETE")
        self.assertEqual(status, 400, result)
        status, result = call(self.base, "/api/servers/nope", "DELETE")
        self.assertEqual(status, 404, result)

    def test_2_delete_pro_locked_extra_server_in_free_mode(self):
        self.assertEqual(call(self.base, "/api/license")[1]["tier"], "free")
        self.start("locked-1", 18803, model=self.model.parent / "missing.gguf")
        self.wait_status("locked-1", {"error"})
        # dashboard has 3 configured servers (one only exists in the browser)
        status, result = call(self.base, "/api/servers/locked-1?configured=3", "DELETE")
        self.assertEqual(status, 200, result)
        self.assertNotIn("locked-1", self.ids())
        # a configured server that never started on the backend is accepted too
        status, result = call(self.base, "/api/servers/testing?configured=2", "DELETE")
        self.assertEqual(status, 200, result)
        self.assertFalse(result["removed"])
        self.assertEqual(call(self.base, "/api/license")[1]["tier"], "free")

    # ---- api key ----

    def test_3_key_auth_end_to_end(self):
        # off by default: existing clients keep working
        state = call(self.base, "/api/inference-key")[1]
        self.assertEqual((state["enabled"], state["has_key"]), (False, False))
        self.start("key", 18804)
        self.wait_status("key", {"running"})
        self.assertEqual(call(self.base, "/v1/models")[0], 200)
        self.assertEqual(call(self.base, "/api/settings")[1]["inference_api_key_enabled"], False)
        self.assertEqual(call(self.base, "/api/inference-key/reveal")[0], 404)

        # enable: auto-generates a key (stored in SQLite settings)
        status, state = call(self.base, "/api/inference-key", "POST", {"enabled": True})
        self.assertEqual(status, 200, state)
        self.assertTrue(state["enabled"] and state["has_key"] and state["rotated"])
        self.assertTrue(state["restart_required"])
        key1 = call(self.base, "/api/inference-key/reveal")[1]["key"]
        self.assertTrue(key1.startswith("anvil-sk-"))
        self.assertNotIn(key1, json.dumps(state))
        self.assertNotIn(key1, json.dumps(call(self.base, "/api/settings")[1]))
        self.assertTrue(call(self.base, "/api/settings")[1]["inference_api_key_enabled"])
        # re-enable keeps the key
        call(self.base, "/api/inference-key", "POST", {"enabled": True})
        self.assertEqual(call(self.base, "/api/inference-key/reveal")[1]["key"], key1)

        expected = {"error": {"message": "Invalid or missing API key", "type": "invalid_request_error", "code": "invalid_api_key"}}
        chat = {"model": "tiny-key", "messages": [{"role": "user", "content": "hi"}]}
        for path, method, payload in (("/v1/models", "GET", None), ("/v1/chat/completions", "POST", chat), ("/v1/completions", "POST", {"model": "tiny-key", "prompt": "hi"})):
            status, body = call(self.base, path, method, payload)
            self.assertEqual((status, body), (401, expected), path)
            status, body = call(self.base, path, method, payload, headers={"Authorization": "Bearer wrong"})
            self.assertEqual((status, body), (401, expected), path)
        status, body = call(self.base, "/v1/models", headers={"Authorization": f"Bearer {key1}"})
        self.assertEqual(status, 200, body)
        status, body = call(self.base, "/v1/chat/completions", "POST", chat, headers={"Authorization": f"Bearer {key1}"})
        self.assertEqual(status, 200, body)

        # key is set after launch: instance was started without it, so nothing to forward and still works
        # built-in chat tester (session-authenticated, no key needed from the browser)
        status, body = call(self.base, "/api/servers/key/v1/chat/completions", "POST", chat)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "real:hi")

        # restart under auth: llama-server enforces the key on its direct port
        status, body = call(self.base, "/api/servers/key/restart", "POST", {"name": "Srv key", "port": 18804, "model": str(self.model), "model_name": "tiny-key", "threads": 1})
        self.assertEqual(status, 200, body)
        self.wait_status("key", {"running"})
        status, _ = call(self.base, "/v1/models", headers={"Authorization": "Bearer nope"}, timeout=5)
        self.assertEqual(status, 401)
        direct = "http://127.0.0.1:18804"
        self.assertEqual(call(direct, "/v1/models")[0], 401)
        self.assertEqual(call(direct, "/v1/models", headers={"Authorization": f"Bearer {key1}"})[0], 200)
        self.assertEqual(call(direct, "/health")[0], 200)
        # unified router and built-in chat forward the key automatically
        status, body = call(self.base, "/v1/chat/completions", "POST", chat, headers={"Authorization": f"Bearer {key1}"})
        self.assertEqual((status, body["choices"][0]["message"]["content"]), (200, "real:hi"))
        status, body = call(self.base, "/api/servers/key/v1/chat/completions", "POST", chat)
        self.assertEqual((status, body["choices"][0]["message"]["content"]), (200, "real:hi"))
        self.assertEqual(call(self.base, "/api/servers/key/v1/models")[0], 200)

        # key never in logs, and not in argv (only the env var)
        logs = " ".join(item["msg"] for item in call(self.base, "/api/logs")[1]["logs"])
        self.assertNotIn(key1, logs)
        self.assertIn("fake auth: on", logs)
        self.assertNotIn("--api-key", logs)
        pid = subprocess.run(["pgrep", "-f", "--", "--port 18804"], capture_output=True, text=True).stdout.split()
        for item in pid:
            cmdline = Path(f"/proc/{item}/cmdline").read_bytes().decode(errors="replace")
            self.assertNotIn(key1, cmdline)

        # rotation: /v1 needs the new key immediately; direct port keeps the old one until restart
        status, state = call(self.base, "/api/inference-key", "POST", {"regenerate": True})
        self.assertTrue(state["rotated"] and state["restart_required"])
        key2 = call(self.base, "/api/inference-key/reveal")[1]["key"]
        self.assertNotEqual(key1, key2)
        self.assertEqual(call(self.base, "/v1/models", headers={"Authorization": f"Bearer {key1}"})[0], 401)
        self.assertEqual(call(self.base, "/v1/models", headers={"Authorization": f"Bearer {key2}"})[0], 200)
        status, body = call(self.base, "/v1/chat/completions", "POST", chat, headers={"Authorization": f"Bearer {key2}"})
        self.assertEqual(status, 200, body)
        self.assertEqual(call(direct, "/v1/models", headers={"Authorization": f"Bearer {key1}"})[0], 200)
        self.assertEqual(call(direct, "/v1/models", headers={"Authorization": f"Bearer {key2}"})[0], 401)
        status, body = call(self.base, "/api/servers/key/restart", "POST", {"name": "Srv key", "port": 18804, "model": str(self.model), "model_name": "tiny-key", "threads": 1})
        self.wait_status("key", {"running"})
        self.assertEqual(call(direct, "/v1/models", headers={"Authorization": f"Bearer {key2}"})[0], 200)
        self.assertEqual(call(direct, "/v1/models", headers={"Authorization": f"Bearer {key1}"})[0], 401)
        logs = " ".join(item["msg"] for item in call(self.base, "/api/logs")[1]["logs"])
        self.assertNotIn(key1, logs)
        self.assertNotIn(key2, logs)

        # disable: open again, key retained for later
        status, state = call(self.base, "/api/inference-key", "POST", {"enabled": False})
        self.assertFalse(state["enabled"])
        self.assertTrue(state["has_key"])
        self.assertEqual(call(self.base, "/v1/models")[0], 200)
        self.assertEqual(call(self.base, "/api/inference-key/reveal")[1]["key"], key2)
        call(self.base, f"/api/servers/key/stop", "POST", {})


if __name__ == "__main__":
    unittest.main()
