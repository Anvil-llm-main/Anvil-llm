"""v1.4.4 Live llama-server runner, CPU defaults, notifications allow-list, Anvil-LLM branding."""

from __future__ import annotations

import asyncio
import json
import os
import stat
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

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ggufutil import write_gguf_with_metadata  # noqa: E402

from backend.runner import llama  # noqa: E402
from backend.runner.base import ServerRuntime  # noqa: E402
from backend.updater import core as updater  # noqa: E402
from backend import __version__

FAKE_SERVER = textwrap.dedent(
    """
    import json, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    if "--version" in sys.argv:
        print("version: 9999 (fake)")
        sys.exit(0)
    port = int(sys.argv[sys.argv.index("--port") + 1])
    alias = sys.argv[sys.argv.index("--alias") + 1]
    print("fake llama-server args: " + " ".join(sys.argv[1:]), flush=True)
    class H(BaseHTTPRequestHandler):
        def _send(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path == "/health":
                return self._send({"status": "ok"})
            if self.path == "/v1/models":
                return self._send({"object": "list", "data": [{"id": alias, "object": "model"}]})
            self.send_error(404)
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length) or b"{}")
            text = req["messages"][-1]["content"]
            self._send({"object": "chat.completion", "model": alias,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "real:" + text}, "finish_reason": "stop"}]})
        def log_message(self, *a):
            return
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
    """
)


def _request(base, path, method="GET", payload=None, timeout=30):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + path, data=body, method=method, headers={"Content-Type": "application/json"} if body else {})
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


class RunnerUnitTests(unittest.TestCase):
    def test_cpu_safe_defaults_without_gpu(self):
        with mock.patch.object(llama, "host_has_gpu", return_value=False), mock.patch("os.cpu_count", return_value=2):
            defaults = llama.cpu_safe_defaults()
        self.assertEqual(defaults["context"], 2048)
        self.assertEqual(defaults["layers"], 0)
        self.assertEqual(defaults["threads"], 2)
        self.assertFalse(defaults["has_gpu"])
        with mock.patch("os.cpu_count", return_value=64):
            self.assertEqual(llama.default_threads(), 8)

    def test_build_command_forces_cpu_offload_and_threads(self):
        runtime = ServerRuntime(id="s1", port=1240, model="/m/tiny.gguf", model_name="tiny", context=2048, layers=33)
        runtime.config = {"threads": 0}
        with mock.patch.object(llama, "host_has_gpu", return_value=False), mock.patch("os.cpu_count", return_value=2):
            cmd = llama.build_command(Path("/opt/core/llama-server"), runtime)
        self.assertEqual(cmd[cmd.index("--n-gpu-layers") + 1], "0")
        self.assertEqual(cmd[cmd.index("--threads") + 1], "2")
        self.assertEqual(cmd[cmd.index("--ctx-size") + 1], "2048")
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        runtime.config = {"threads": 3}
        with mock.patch.object(llama, "host_has_gpu", return_value=True):
            cmd = llama.build_command(Path("/opt/core/llama-server"), runtime)
        self.assertEqual(cmd[cmd.index("--n-gpu-layers") + 1], "33")
        self.assertEqual(cmd[cmd.index("--threads") + 1], "3")

    def test_extra_flags_cannot_override_managed_flags(self):
        self.assertEqual(llama._extra_args("--flash-attn --no-mmap"), ["--flash-attn", "--no-mmap"])
        with self.assertRaises(Exception):
            llama._extra_args("--port 9999")
        with self.assertRaises(Exception):
            llama._extra_args("--model=/etc/passwd")

    def test_updater_follows_nightly_tag_to_linux_build(self):
        stable = {
            "tag_name": "v1.1.0",
            "body": "Stable notes",
            "assets": [{"name": "nightly-tag.txt", "browser_download_url": "https://dl.example/nightly-tag.txt"}],
        }
        build = {
            "tag_name": "b12774",
            "assets": [
                {"name": "llama-b12774-bin-ubuntu-x64.tar.gz", "size": 10, "browser_download_url": "https://dl.example/cpu.tgz"},
                {"name": "llama-b12774-bin-ubuntu-vulkan-x64.tar.gz", "size": 20, "browser_download_url": "https://dl.example/vk.tgz"},
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("nightly-tag.txt"):
                return httpx.Response(200, text="b12774\n")
            if url.endswith("/releases/tags/b12774"):
                return httpx.Response(200, json=build)
            return httpx.Response(404, json={})

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await updater._resolve_build(client, stable, "cpu")

        release, asset = asyncio.run(run())
        self.assertEqual(release["tag_name"], "b12774")
        self.assertEqual(release["stable_tag"], "v1.1.0")
        self.assertEqual(asset["name"], "llama-b12774-bin-ubuntu-x64.tar.gz")


class FrontendContractTests(unittest.TestCase):
    def test_branding_layout_mode_and_notifications(self):
        index = (ROOT / "frontend/index.html").read_text()
        login = (ROOT / "frontend/login.html").read_text()
        login_js = (ROOT / "frontend/js/login.js").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        market = (ROOT / "frontend/js/marketplace.js").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        self.assertIn(f'__version__ = "{__version__}"', (ROOT / "backend/__init__.py").read_text())
        for html in (index, login):
            self.assertNotIn("AnvilLLM", html)
            self.assertIn('brand-name">Anvil-LLM</span>', html)
        self.assertIn("<title>Anvil-LLM</title>", index)
        self.assertIn(f'id="footer-version">Anvil-LLM v{__version__}', index)
        self.assertIn("Anvil-LLM ${label}", app)
        # CLI reset hint removed from UI
        for text in (index, login, login_js, (ROOT / "frontend/js/auth.js").read_text()):
            self.assertNotIn("reset_password --disable-login", text)
            self.assertNotIn("auth-cli-hint", text)
        # Dashboard: 2x2 telemetry order and full-width logs card
        order = [index.find(f'data-metric="{name}"') for name in ("gpu", "cpu", "vram", "ram")]
        self.assertEqual(order, sorted(order))
        self.assertIn('class="card dashboard-logs-card"', index)
        instance = index.split('<article class="card instance-card">')[1].split('class="card dashboard-logs-card"')[0]
        self.assertNotIn('id="dashboard-logs"', instance)
        block = css.split("/* ---- v1.4.2:", 1)[1]
        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr));", block)
        self.assertIn("min-height: 0;", block)
        self.assertIn(".settings-grid {\n  align-items: stretch;", block)
        self.assertIn(".market-files-body {\n  grid-template-columns: minmax(0, 1fr);", block)
        self.assertIn("max-height: min(52vh, 22rem);", block)
        # Inference Mode Settings card removed in v1.5.5; production stays Live.
        self.assertNotIn('id="dev-emulator-toggle"', index)
        self.assertNotIn('id="inference-mode-card"', index)
        self.assertNotIn('id="inference-mode-switch"', index)
        self.assertIn('id="instances-mode-pill"', index)
        self.assertIn(">Live</span>", index)
        self.assertIn('id="instance-threads"', app)
        self.assertIn('api("/api/servers/defaults")', app)
        self.assertNotIn("Number(server.layers) || 33", app)
        # Notifications allow-list
        self.assertIn("function shouldNotify(", app)
        self.assertIn('return kind === "error" || kind === "warning";', app)
        self.assertIn('showToast("Upload finished", "success", name, { notify: true });', app)
        self.assertIn("announceRuntimeChange", app)
        self.assertIn("card.hidden = active.length === 0;", market)
        self.assertIn("isMarketplaceVisible", market)
        self.assertIn('hooks.notify?.("Download finished", "success", name);', market)
        self.assertIn('{ notify: false }', market)


class LiveRunnerApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.model = root / "models" / "Tiny-Live-Q4_K_M.gguf"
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
                "LLM_DASH_HF_BASE": "http://127.0.0.1:1",
                "LLM_DASH_PROVIDER_TIMEOUT": "1",
            }
        )
        cls.base = "http://127.0.0.1:8784"
        cls.proc = Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8784", "--log-level", "warning"],
            cwd=str(ROOT), env=env, stdout=DEVNULL, stderr=DEVNULL,
        )
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                if _request(cls.base, "/api/health", timeout=2)[0] == 200:
                    break
            except Exception:
                time.sleep(0.2)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=10)
        except Exception:
            cls.proc.kill()
        cls.tmp.cleanup()

    def test_defaults_and_mode(self):
        status, defaults = _request(self.base, "/api/servers/defaults")
        self.assertEqual(status, 200, defaults)
        self.assertTrue(defaults["llama_server_installed"])
        self.assertGreaterEqual(defaults["threads"], 1)
        if not defaults["has_gpu"]:
            self.assertEqual((defaults["context"], defaults["layers"]), (2048, 0))
        _request(self.base, "/api/dev-emulator", "POST", {"enabled": True})
        self.assertEqual(_request(self.base, "/api/servers")[1]["mode"], "emulated")
        status, live = _request(self.base, "/api/dev-emulator", "POST", {"enabled": False})
        self.assertEqual((live["runner"], live["mode"]), ("llama-server", "live"))
        self.assertEqual(_request(self.base, "/api/servers")[1]["mode"], "live")
        status, health = _request(self.base, "/api/health")
        self.assertEqual(health["version"], f"{__version__}")

    def test_live_start_chat_logs_and_stop(self):
        _request(self.base, "/api/dev-emulator", "POST", {"enabled": False})
        status, started = _request(
            self.base,
            "/api/servers/srv-live/start",
            "POST",
            {"name": "Live Test", "port": 18790, "model": str(self.model), "model_name": "Tiny-Live", "threads": 2},
        )
        self.assertEqual(status, 200, started)
        runtime = {}
        deadline = time.time() + 20
        while time.time() < deadline:
            listing = _request(self.base, "/api/servers")[1]
            runtime = next((s for s in listing["servers"] if s["id"] == "srv-live"), {})
            if runtime.get("status") in {"running", "error"}:
                break
            time.sleep(0.3)
        self.assertEqual(runtime.get("status"), "running", runtime)
        self.assertFalse(runtime["emulated"])
        self.assertEqual(runtime["endpoint"], "http://127.0.0.1:18790/v1")

        status, chat = _request(
            self.base, "/api/servers/srv-live/v1/chat/completions", "POST",
            {"messages": [{"role": "user", "content": "ping"}]},
        )
        self.assertEqual(status, 200, chat)
        self.assertEqual(chat["choices"][0]["message"]["content"], "real:ping")

        logs = " ".join(item["msg"] for item in _request(self.base, "/api/logs")[1]["logs"])
        self.assertIn("fake llama-server args:", logs)
        self.assertIn("--threads 2", logs)
        self.assertIn("healthy on http://127.0.0.1:18790", logs)

        status, stopped = _request(self.base, "/api/servers/srv-live/stop", "POST", {})
        self.assertEqual(status, 200, stopped)
        self.assertEqual(stopped["server"]["status"], "stopped")
        with self.assertRaises(Exception):
            urllib.request.urlopen("http://127.0.0.1:18790/health", timeout=2)

    def test_missing_model_reports_clean_error(self):
        _request(self.base, "/api/dev-emulator", "POST", {"enabled": False})
        _request(self.base, "/api/servers/srv-bad/start", "POST", {"name": "Bad", "port": 18791, "model": "/nope/missing.gguf"})
        runtime = {}
        deadline = time.time() + 10
        while time.time() < deadline:
            runtime = next((s for s in _request(self.base, "/api/servers")[1]["servers"] if s["id"] == "srv-bad"), {})
            if runtime.get("status") == "error":
                break
            time.sleep(0.2)
        self.assertEqual(runtime.get("status"), "error")
        self.assertIn(".gguf model that exists", runtime.get("error", ""))


if __name__ == "__main__":
    unittest.main()
