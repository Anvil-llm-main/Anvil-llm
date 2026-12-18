"""v1.4.0 Anvil-LLM auth, unified /v1 router, updates, marketplace, and branding."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.cookiejar import CookieJar
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from subprocess import DEVNULL, Popen
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from ggufutil import write_gguf_with_metadata  # noqa: E402

from backend.auth import generate_recovery_key, hash_secret, normalize_recovery_key, verify_secret  # noqa: E402
from backend.marketplace.modelscope import clean_modelscope_error  # noqa: E402
from backend.updater.core import pick_linux_asset, summarize_notes  # noqa: E402
from backend import __version__


def _request(base, path, method="GET", payload=None, timeout=30, opener=None):
    headers = {}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
    opener = opener or urllib.request.build_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return resp.status, parsed, resp.headers
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            parsed = json.loads(raw) if raw else {"detail": exc.reason}
        except json.JSONDecodeError:
            parsed = {"detail": raw or exc.reason}
        return exc.code, parsed, exc.headers


ASSETS = [
    {"name": "llama-b1234-bin-ubuntu-x64.tar.gz", "size": 11, "browser_download_url": "http://127.0.0.1:18787/cpu.tgz"},
    {"name": "llama-b1234-bin-ubuntu-cuda-12.4-x64.tar.gz", "size": 22, "browser_download_url": "http://127.0.0.1:18787/cuda.tgz"},
    {"name": "llama-b1234-bin-ubuntu-vulkan-x64.tar.gz", "size": 33, "browser_download_url": "http://127.0.0.1:18787/vk.tgz"},
    {"name": "llama-b1234-bin-win-cuda-12.4-x64.zip", "size": 44, "browser_download_url": "http://127.0.0.1:18787/win.zip"},
]


class UnitTests(unittest.TestCase):
    def test_recovery_key_and_password_hash(self):
        key = generate_recovery_key()
        self.assertTrue(key.startswith("ANVIL-"))
        self.assertEqual(normalize_recovery_key(key.lower()), key)
        stored = hash_secret("s3cret-pass")
        self.assertTrue(verify_secret("s3cret-pass", stored))
        self.assertFalse(verify_secret("wrong-pass", stored))

    def test_pick_linux_asset_by_backend(self):
        cuda = pick_linux_asset(ASSETS, "cuda")
        self.assertIn("cuda-12.4", cuda["name"])
        cpu = pick_linux_asset(ASSETS, "cpu")
        self.assertEqual(cpu["name"], "llama-b1234-bin-ubuntu-x64.tar.gz")
        vulkan = pick_linux_asset(ASSETS, "vulkan")
        self.assertIn("vulkan", vulkan["name"])
        self.assertTrue(summarize_notes("# Hello\n\nWorld").startswith("Hello"))

    def test_modelscope_error_is_human_readable(self):
        message = clean_modelscope_error(
            RuntimeError("unihub GET https://modelscope.cn/api/v1/models/x requestId=abc 404 record not found")
        )
        self.assertNotIn("unihub", message.lower())
        self.assertNotIn("requestId", message)
        self.assertNotIn("https://", message)
        self.assertIn("ModelScope", message)

    def test_frontend_and_branding_contracts(self):
        index = (ROOT / "frontend/index.html").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        market = (ROOT / "frontend/js/marketplace.js").read_text()
        auth = (ROOT / "frontend/js/auth.js").read_text()
        init = (ROOT / "backend/__init__.py").read_text()
        self.assertIn(f'__version__ = "{__version__}"', init)
        self.assertIn("<title>Anvil-LLM</title>", index)
        self.assertIn('brand-name">Anvil-LLM</span>', index)
        self.assertIn(f'id="footer-version">Anvil-LLM v{__version__}', index)
        self.assertNotIn(">LLM Dash<", index)
        self.assertIn('id="password-modal"', index)
        self.assertNotIn('id="auth-screen"', index)
        self.assertIn('id="toggle-auth"', index)
        self.assertIn("Login Required", index)
        self.assertIn('id="market-search-btn">Search', index)
        self.assertIn('id="market-load-more">Load more', index)
        self.assertIn("Unified /v1 API Router", index)
        self.assertIn("Updates &amp; Core Sync", index)
        self.assertIn("Anvil-LLM ${label}", app)
        self.assertIn("handleUnauthorized", app)
        self.assertIn("limit: String(marketState.pageSize)", market)
        self.assertIn('offset: String(offset)', market)
        self.assertIn("currentSource()", market)
        self.assertIn("searchGen", market)
        self.assertIn("ANVIL-XXXX-XXXX-XXXX-XXXX", (ROOT / "frontend/login.html").read_text())
        self.assertIn("recovery_key", auth)
        self.assertIn("notify: false", auth)
        self.assertIn("Change Password", index)
        self.assertIn("overflow-wrap: anywhere", css)
        self.assertIn(".market-search-submit", css)
        self.assertIn("[hidden]", css)
        self.assertIn("display: none !important", css)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.core_dir = root / "llama-core"
        cls.models_dir.mkdir(parents=True)
        cls.model = cls.models_dir / "Tiny-Chat-Q4_K_M.gguf"
        write_gguf_with_metadata(cls.model, {})
        cls.gh_port = 18787
        cls.app_port = 8782
        cls.feed_port = 18788

        class GitHubHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/repos/ggml-org/llama.cpp/releases/latest"):
                    body = json.dumps(
                        {
                            "tag_name": "b1234",
                            "name": "b1234",
                            "published_at": "2026-12-01T00:00:00Z",
                            "html_url": "https://github.com/ggml-org/llama.cpp/releases/tag/b1234",
                            "body": "Bug fixes and CUDA improvements.",
                            "assets": ASSETS,
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(404)

            def log_message(self, *_args):
                return

        class FeedHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/models"):
                    rows = [
                        {
                            "id": "Qwen/Qwen2.5-7B-Instruct-GGUF",
                            "author": "Qwen",
                            "downloads": 10,
                            "likes": 1,
                            "tags": ["gguf"],
                            "pipeline_tag": "text-generation",
                        }
                    ]
                    body = json.dumps(rows).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(404)

            def log_message(self, *_args):
                return

        cls.gh = ThreadingHTTPServer(("127.0.0.1", cls.gh_port), GitHubHandler)
        cls.hf = ThreadingHTTPServer(("127.0.0.1", cls.feed_port), FeedHandler)
        threading.Thread(target=cls.gh.serve_forever, daemon=True).start()
        threading.Thread(target=cls.hf.serve_forever, daemon=True).start()

        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        env["LLM_DASH_GITHUB_API"] = f"http://127.0.0.1:{cls.gh_port}"
        env["LLM_DASH_LLAMA_CORE_DIR"] = str(cls.core_dir)
        env["LLM_DASH_HF_BASE"] = f"http://127.0.0.1:{cls.feed_port}"
        env["LLM_DASH_OLLAMA_WEB"] = "http://127.0.0.1:1"
        env["LLM_DASH_OLLAMA_REGISTRY"] = "http://127.0.0.1:1"
        env["LLM_DASH_MODELSCOPE_SITE"] = "http://127.0.0.1:1"
        env["LLM_DASH_PROVIDER_TIMEOUT"] = "1"
        cls.base = f"http://127.0.0.1:{cls.app_port}"
        cls.proc = Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.app_port),
                "--log-level",
                "warning",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=DEVNULL,
            stderr=DEVNULL,
        )
        deadline = time.time() + 15
        health = {}
        status = 0
        while time.time() < deadline:
            try:
                status, health, _ = _request(cls.base, "/api/health", timeout=2)
                if status == 200:
                    break
            except Exception:
                time.sleep(0.2)
        if status != 200:
            cls.proc.terminate()
            raise RuntimeError(f"uvicorn failed to start: {health}")
        status, auth, _ = _request(cls.base, "/api/auth/status")
        if status != 200 or auth.get("login_required") or auth.get("has_account"):
            cls.proc.terminate()
            raise RuntimeError(f"fresh install should not require login: {auth}")

    @classmethod
    def tearDownClass(cls):
        try:
            cls.proc.terminate()
            cls.proc.wait(timeout=8)
        except Exception:
            cls.proc.kill()
        for server in (cls.gh, cls.hf):
            try:
                server.shutdown()
            except Exception:
                pass
        cls.tmpdir.cleanup()

    def test_health_version(self):
        status, health, _ = _request(self.base, "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health.get("version"), f"{__version__}")

    def test_auth_setup_login_guard_and_recovery_reset(self):
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
        status, payload, _ = _request(
            self.base,
            "/api/auth/setup",
            "POST",
            {"username": "ben", "password": "hunter2x", "login_required": True},
            opener=opener,
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue(payload["login_required"])
        self.assertTrue(payload["authenticated"])
        self.assertEqual(payload["username"], "ben")
        key = payload["recovery_key"]
        self.assertTrue(key.startswith("ANVIL-"))

        status, models, _ = _request(self.base, "/api/models", opener=opener)
        self.assertEqual(status, 200, models)

        bare = urllib.request.build_opener()
        status, denied, _ = _request(self.base, "/api/models", opener=bare)
        self.assertEqual(status, 401, denied)
        status, health, _ = _request(self.base, "/api/health", opener=bare)
        self.assertEqual(status, 200, health)

        status, bad, _ = _request(
            self.base,
            "/api/auth/login",
            "POST",
            {"username": "ben", "password": "wrong-pass"},
            opener=bare,
        )
        self.assertEqual(status, 401, bad)

        status, reset, _ = _request(
            self.base,
            "/api/auth/reset-password",
            "POST",
            {"username": "ben", "recovery_key": key, "new_password": "newpass12"},
            opener=bare,
        )
        self.assertEqual(status, 200, reset)
        self.assertTrue(reset["recovery_key"].startswith("ANVIL-"))
        self.assertNotEqual(reset["recovery_key"], key)
        self.assertTrue(reset["authenticated"])

        # old session should be invalid
        status, stale, _ = _request(self.base, "/api/models", opener=opener)
        self.assertEqual(status, 401, stale)

        login_opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
        status, logged, _ = _request(
            self.base,
            "/api/auth/login",
            "POST",
            {"username": "ben", "password": "newpass12"},
            opener=login_opener,
        )
        self.assertEqual(status, 200, logged)
        status, out, _ = _request(self.base, "/api/auth/logout", "POST", {}, opener=login_opener)
        self.assertEqual(status, 200, out)
        status, after, _ = _request(self.base, "/api/models", opener=login_opener)
        self.assertEqual(status, 401, after)

        # leave login required off so later tests can talk to the API without cookies
        status, unlocked, _ = _request(
            self.base,
            "/api/auth/login",
            "POST",
            {"username": "ben", "password": "newpass12"},
            opener=login_opener,
        )
        self.assertEqual(status, 200, unlocked)
        status, settings, _ = _request(
            self.base,
            "/api/settings",
            "POST",
            {"login_required": False},
            opener=login_opener,
        )
        self.assertEqual(status, 200, settings)
        self.assertFalse(settings["login_required"])
        status, open_models, _ = _request(self.base, "/api/models")
        self.assertEqual(status, 200, open_models)

    def test_unified_router_and_updates(self):
        status, disabled, _ = _request(self.base, "/v1/models")
        self.assertEqual(status, 503, disabled)
        detail = disabled.get("detail")
        self.assertIn("disabled", str(detail).lower())

        status, settings, _ = _request(self.base, "/api/settings", "POST", {"unified_router_enabled": True})
        self.assertEqual(status, 200, settings)
        self.assertTrue(settings["unified_router_enabled"])

        status, empty, _ = _request(self.base, "/v1/models")
        self.assertEqual(status, 200, empty)
        self.assertEqual(empty.get("object"), "list")
        self.assertEqual(empty.get("data"), [])

        status, emu, _ = _request(self.base, "/api/dev-emulator", "POST", {"enabled": True})
        self.assertEqual(status, 200, emu)
        status, started, _ = _request(
            self.base,
            "/api/servers/srv-v1/start",
            "POST",
            {"name": "Router Test", "port": 1240, "model": str(self.model), "model_name": "Tiny-Chat"},
        )
        self.assertEqual(status, 200, started)
        deadline = time.time() + 8
        runtime = started.get("server") or {}
        while time.time() < deadline:
            status, listing, _ = _request(self.base, "/api/servers")
            runtime = next((item for item in listing.get("servers") or [] if item["id"] == "srv-v1"), runtime)
            if runtime.get("status") == "running":
                break
            time.sleep(0.2)
        self.assertEqual(runtime.get("status"), "running", runtime)

        status, models, _ = _request(self.base, "/v1/models")
        self.assertEqual(status, 200, models)
        ids = [item["id"] for item in models.get("data") or []]
        self.assertIn("Tiny-Chat", ids)

        status, chat, _ = _request(
            self.base,
            "/v1/chat/completions",
            "POST",
            {"model": "Tiny-Chat", "messages": [{"role": "user", "content": "hello from /v1"}]},
        )
        self.assertEqual(status, 200, chat)
        content = chat["choices"][0]["message"]["content"]
        self.assertIn("Anvil-LLM Dev Emulator", content)
        self.assertIn("hello from /v1", content)
        status, logs, _ = _request(self.base, "/api/logs")
        joined = " ".join(item.get("msg") or "" for item in logs.get("logs") or [])
        self.assertIn("/v1/chat/completions", joined)

        status, updates, _ = _request(self.base, "/api/updates/status")
        self.assertEqual(status, 200, updates)
        self.assertEqual(updates.get("app_version"), f"{__version__}")
        status, checked, _ = _request(self.base, "/api/updates/check", "POST", {})
        self.assertEqual(status, 200, checked)
        self.assertEqual(checked["release"]["tag"], "b1234")
        self.assertTrue(checked["release"]["asset"]["name"])

        # marketplace source switching + pagination fields
        status, hf, _ = _request(self.base, "/api/marketplace/search?q=qwen&source=huggingface&limit=20")
        self.assertEqual(status, 200, hf)
        self.assertIn("has_more", hf)
        self.assertEqual(hf.get("limit"), 20)
        self.assertTrue(all(item.get("source_id") == "huggingface" for item in hf.get("models") or []))
        status, ol, _ = _request(self.base, "/api/marketplace/search?q=qwen&source=ollama&limit=20")
        # ollama mock is down, but the request must not silently return HF cards
        if status == 200:
            self.assertTrue(all(item.get("source_id") == "ollama" for item in ol.get("models") or []))
        else:
            self.assertIn(status, {502, 504})


if __name__ == "__main__":
    unittest.main()
