"""v1.4.4 server-side /login gate, marketplace rows, and settings/auth UI."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path
from subprocess import DEVNULL, Popen
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _opener(cookie_jar=None, follow=True):
    handlers = []
    if cookie_jar is not None:
        handlers.append(urllib.request.HTTPCookieProcessor(cookie_jar))
    if not follow:
        handlers.append(NoRedirect())
    return urllib.request.build_opener(*handlers)


def _request(base, path, method="GET", payload=None, timeout=20, opener=None, follow=True):
    headers = {}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
    opener = opener or _opener(follow=follow)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, raw, resp.headers
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        return exc.code, raw, exc.headers


def _json(base, path, method="GET", payload=None, opener=None):
    status, raw, headers = _request(base, path, method, payload, opener=opener)
    parsed = {}
    if raw:
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            parsed = {"raw": raw.decode("utf-8", "replace")}
    return status, parsed, headers


class FrontendContractTests(unittest.TestCase):
    def test_layout_login_and_settings_contracts(self):
        index = (ROOT / "frontend/index.html").read_text()
        login = (ROOT / "frontend/login.html").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        market = (ROOT / "frontend/js/marketplace.js").read_text()
        auth = (ROOT / "frontend/js/auth.js").read_text()
        login_js = (ROOT / "frontend/js/login.js").read_text()
        init = (ROOT / "backend/__init__.py").read_text()
        self.assertIn(f'__version__ = "{__version__}"', init)
        self.assertIn(f'id="footer-version">Anvil-LLM v{__version__}', index)
        self.assertNotIn('id="auth-screen"', index)
        self.assertNotIn('id="auth-secured-actions"', index)
        self.assertNotIn("Regenerate Recovery Key", index)
        self.assertIn('id="toggle-auth"', index)
        self.assertIn("Login Required", index)
        self.assertIn('id="user-change-password"', index)
        self.assertIn("Change Password", index)
        self.assertIn('id="user-recovery-key"', index)
        self.assertIn('Generate New Recovery Key', index)
        self.assertIn('id="password-modal"', index)
        self.assertIn('id="recovery-modal"', index)
        self.assertIn('autocomplete="current-password"', index)
        self.assertIn('autocomplete="new-password"', index)
        self.assertIn("<title>Sign In · Anvil-LLM</title>", login)
        self.assertNotIn('id="tab-dashboard"', login)
        self.assertNotIn('id="tab-dashboard"', login)
        self.assertIn('src="/js/login.js"', login)
        self.assertNotIn("/js/app.js", login)
        self.assertNotIn("/js/marketplace.js", login)
        self.assertIn("window.location.replace(\"/\")", login_js)
        self.assertIn("showView", login_js)
        self.assertIn("[hidden] {", css)
        self.assertIn("display: none !important;", css)
        self.assertIn("overflow-x: hidden", css)
        self.assertIn("align-items: start", css)
        self.assertIn("grid-template-columns: 1fr", css)
        self.assertIn(".market-files-body", css)
        self.assertIn('input[type="password"]', css)
        self.assertIn('textContent = "SAVE TO"', market)
        self.assertIn("market-files-body", market)
        self.assertIn("function shouldNotify(", app)
        self.assertIn('window.location.replace("/login")', auth)
        self.assertIn("notify: false", auth)


class LoginGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        env["LLM_DASH_HF_BASE"] = "http://127.0.0.1:1"
        env["LLM_DASH_OLLAMA_WEB"] = "http://127.0.0.1:1"
        env["LLM_DASH_MODELSCOPE_SITE"] = "http://127.0.0.1:1"
        env["LLM_DASH_PROVIDER_TIMEOUT"] = "1"
        cls.app_port = 8783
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
        status = 0
        while time.time() < deadline:
            try:
                status, payload, _ = _json(cls.base, "/api/health")
                if status == 200:
                    break
            except Exception:
                time.sleep(0.2)
        if status != 200:
            cls.proc.terminate()
            raise RuntimeError("uvicorn failed to start")

    @classmethod
    def tearDownClass(cls):
        try:
            cls.proc.terminate()
            cls.proc.wait(timeout=8)
        except Exception:
            cls.proc.kill()
        cls.tmpdir.cleanup()

    def test_health_version(self):
        status, payload, _ = _json(self.base, "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload.get("version"), f"{__version__}")

    def test_login_gate_redirects_and_hides_dashboard(self):
        jar = CookieJar()
        cookies = _opener(jar, follow=True)
        status, payload, _ = _json(
            self.base,
            "/api/auth/setup",
            "POST",
            {"username": "ben", "password": "hunter2x", "login_required": True},
            opener=cookies,
        )
        self.assertEqual(status, 200, payload)

        bare = _opener(follow=False)
        status, raw, headers = _request(self.base, "/", follow=False, opener=bare)
        self.assertEqual(status, 302, raw[:200])
        self.assertEqual((headers.get("Location") or "").rstrip("/").split("://")[-1].split("/", 1)[-1], "login")
        self.assertTrue(str(headers.get("Location", "")).endswith("/login") or headers.get("Location") == "/login")

        status, raw, _ = _request(self.base, "/login", follow=False, opener=bare)
        self.assertEqual(status, 200)
        html = raw.decode("utf-8")
        self.assertIn("Anvil-LLM", html)
        self.assertIn("Sign In", html)
        self.assertIn("/js/login.js", html)
        self.assertNotIn('id="tab-dashboard"', html)
        self.assertNotIn('id="servers-list"', html)
        self.assertNotIn("/js/app.js", html)
        self.assertNotIn("/js/marketplace.js", html)

        status, raw, _ = _request(self.base, "/js/app.js", follow=False, opener=bare)
        self.assertEqual(status, 401, raw[:200])
        status, raw, _ = _request(self.base, "/js/marketplace.js", follow=False, opener=bare)
        self.assertEqual(status, 401)
        status, payload, _ = _json(self.base, "/api/servers", opener=bare)
        self.assertEqual(status, 401, payload)
        status, raw, _ = _request(self.base, "/js/login.js", follow=False, opener=bare)
        self.assertEqual(status, 200, raw[:40])
        status, raw, _ = _request(self.base, "/css/styles.css", follow=False, opener=bare)
        self.assertEqual(status, 200)

        # authenticated session can load the dashboard and app.js
        status, raw, _ = _request(self.base, "/", follow=False, opener=cookies)
        self.assertEqual(status, 200, raw[:120])
        dash = raw.decode("utf-8")
        self.assertIn('id="tab-dashboard"', dash)
        self.assertIn('id="view-dashboard"', dash)
        status, raw, _ = _request(self.base, "/js/app.js", follow=False, opener=cookies)
        self.assertEqual(status, 200)
        self.assertIn("startAuthenticatedApp", raw.decode("utf-8"))

        locked = _opener(jar, follow=False)
        status, raw, headers = _request(self.base, "/login", follow=False, opener=locked)
        self.assertEqual(status, 302)
        location = headers.get("Location") or ""
        self.assertTrue(location.endswith("/") or location.endswith("://127.0.0.1:8783") or location == "/")


if __name__ == "__main__":
    unittest.main()
