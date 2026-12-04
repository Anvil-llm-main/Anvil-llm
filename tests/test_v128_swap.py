"""v1.2.8 standby swap endpoint plus Dashboard accordion UX contracts."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from subprocess import DEVNULL, Popen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from ggufutil import write_gguf_with_metadata  # noqa: E402


def _request(base: str, path: str, method: str = "GET", payload=None, timeout=30):
    headers = {}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return resp.status, parsed
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            parsed = json.loads(raw) if raw else {"detail": exc.reason}
        except json.JSONDecodeError:
            parsed = {"detail": raw or exc.reason}
        return exc.code, parsed


class StandbySwapAndUxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        cls.chat_model = cls.models_dir / "Tiny-Chat-Q4_K_M.gguf"
        cls.reasoner_model = cls.models_dir / "Tiny-Reasoner-Vision-Instruct-Q4_K_M.gguf"
        write_gguf_with_metadata(cls.chat_model, {})
        write_gguf_with_metadata(cls.reasoner_model, {})
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8775
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.port),
                "--log-level",
                "warning",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=DEVNULL,
            stderr=DEVNULL,
        )
        deadline = time.time() + 8
        last = None
        while time.time() < deadline:
            try:
                status, payload = _request(cls.base, "/api/health")
                if status == 200:
                    cls.health = payload
                    break
                last = (status, payload)
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(0.1)
        else:
            cls.proc.terminate()
            raise RuntimeError(f"server did not start: {last}")
        _request(cls.base, "/api/dev-emulator", method="POST", payload={"enabled": True})
        _request(cls.base, "/api/license", method="POST", payload={"tier": "pro"})

    @classmethod
    def tearDownClass(cls):
        try:
            _request(cls.base, "/api/servers/srv-swap/stop", method="POST")
        except Exception:
            pass
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()
        cls.tmpdir.cleanup()

    def test_health_version(self):
        self.assertEqual(self.health.get("version"), "1.5.5a")

    def _wait_running(self, server_id: str):
        deadline = time.time() + 8
        runtime = None
        while time.time() < deadline:
            status, payload = _request(self.base, "/api/servers")
            self.assertEqual(status, 200)
            runtime = next((item for item in payload["servers"] if item["id"] == server_id), None)
            if runtime and runtime["status"] == "running":
                return runtime
            if runtime and runtime["status"] == "error":
                self.fail(f"server error: {runtime}")
            time.sleep(0.2)
        self.fail(f"server did not reach running: {runtime}")

    def test_swap_requires_standby_model(self):
        status, payload = _request(
            self.base,
            "/api/servers/srv-swap-empty/swap",
            method="POST",
            payload={
                "id": "srv-swap-empty",
                "name": "Empty",
                "port": 18781,
                "model": str(self.chat_model),
                "model_name": "Tiny-Chat-Q4_K_M",
                "start": False,
            },
        )
        self.assertEqual(status, 400, payload)
        detail = payload.get("detail") or payload
        self.assertIn("standby", str(detail).lower())

    def test_swap_running_server_reloads_standby_model(self):
        status, started = _request(
            self.base,
            "/api/servers/srv-swap/start",
            method="POST",
            payload={
                "id": "srv-swap",
                "name": "testing",
                "port": 18780,
                "model": str(self.chat_model),
                "model_name": "Tiny-Chat-Q4_K_M",
                "standby_model": str(self.reasoner_model),
                "standby_model_name": "Tiny-Reasoner-Vision-Instruct-Q4_K_M",
                "detected_capabilities": ["Chat"],
                "enabled_capabilities": {"Chat": True},
            },
        )
        self.assertEqual(status, 200, started)
        runtime = self._wait_running("srv-swap")
        self.assertEqual(runtime["model"], str(self.chat_model))

        status, swapped = _request(
            self.base,
            "/api/servers/srv-swap/swap",
            method="POST",
            payload={
                "id": "srv-swap",
                "name": "testing",
                "port": 18780,
                "model": str(self.chat_model),
                "model_name": "Tiny-Chat-Q4_K_M",
                "standby_model": str(self.reasoner_model),
                "standby_model_name": "Tiny-Reasoner-Vision-Instruct-Q4_K_M",
                "start": True,
            },
        )
        self.assertEqual(status, 200, swapped)
        self.assertTrue(swapped.get("swapped"))
        server = swapped["server"]
        self.assertEqual(server["model"], str(self.reasoner_model))
        self.assertEqual(server["standby_model"], str(self.chat_model))
        self.assertIn(server["status"], {"loading", "running"})

        runtime = self._wait_running("srv-swap")
        self.assertEqual(runtime["model"], str(self.reasoner_model))
        self.assertEqual(runtime["model_name"], "Tiny-Reasoner-Vision-Instruct-Q4_K_M")
        self.assertEqual(runtime["standby_model"], str(self.chat_model))
        caps = runtime.get("detected_capabilities") or []
        self.assertIn("Chat", caps)
        self.assertIn("Thinking", caps)
        self.assertIn("Vision", caps)
        enabled = runtime.get("enabled_capabilities") or {}
        self.assertTrue(enabled.get("Thinking"))
        self.assertTrue(enabled.get("Vision"))

        status, logs = _request(self.base, "/api/logs")
        self.assertEqual(status, 200)
        messages = [item["msg"] for item in logs["logs"]]
        self.assertTrue(
            any("swapped models: now loading Tiny-Reasoner-Vision-Instruct-Q4_K_M" in msg for msg in messages),
            messages,
        )

        status, stopped = _request(self.base, "/api/servers/srv-swap/stop", method="POST")
        self.assertEqual(status, 200, stopped)
        self.assertEqual(stopped["server"]["status"], "stopped")

        status, swapped = _request(
            self.base,
            "/api/servers/srv-swap/swap",
            method="POST",
            payload={
                "id": "srv-swap",
                "name": "testing",
                "port": 18780,
                "model": str(self.reasoner_model),
                "model_name": "Tiny-Reasoner-Vision-Instruct-Q4_K_M",
                "standby_model": str(self.chat_model),
                "standby_model_name": "Tiny-Chat-Q4_K_M",
                "start": True,
            },
        )
        self.assertEqual(status, 200, swapped)
        self.assertEqual(swapped["server"]["model"], str(self.chat_model))
        self.assertEqual(swapped["server"]["standby_model"], str(self.reasoner_model))
        runtime = self._wait_running("srv-swap")
        self.assertEqual(runtime["model"], str(self.chat_model))
        self.assertEqual(runtime["status"], "running")

    def test_dashboard_ux_contracts(self):
        index = (ROOT / "frontend/index.html").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        self.assertNotIn("add-server-modal", index)
        self.assertNotIn("add-server-modal", app)
        self.assertIn('id="add-server-drawer"', index)
        # v1.5.5: Add Server renders the shared settings panel (same fields as editing).
        self.assertIn('id="new-server-settings"', index)
        self.assertIn('renderInstancePanel(newServerDraft, { mode: "create" })', app)
        self.assertIn('id="context-length"', app)
        self.assertIn('id="gpu-layers"', app)
        self.assertIn('id="temperature"', app)
        self.assertIn("Enable Custom Power Limit", app)
        self.assertIn("data-close-add", index)
        self.assertIn("<th>Actions</th>", index)
        self.assertIn("toggleAddDrawer", app)
        self.assertIn("toggleServerSettings", app)
        self.assertIn("swapServerModels", app)
        self.assertIn("Swap Model", app)
        self.assertIn("settingsOpenServerId", app)
        self.assertIn("instance-settings-drawer", app)
        self.assertIn("instance-settings-drawer", css)
        self.assertIn("add-server-drawer", css)
        self.assertNotIn("list.append(renderInstancePanel(current))", app)


if __name__ == "__main__":
    unittest.main()
