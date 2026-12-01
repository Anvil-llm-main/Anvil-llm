"""v1.2.7 real-time capability toggles and emulator chat honoring."""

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


class CapabilityToggleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        write_gguf_with_metadata(cls.models_dir / "Tiny-Reasoner-Vision-Instruct-Q4_K_M.gguf", {})
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8774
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
            _request(cls.base, "/api/servers/srv-caps/stop", method="POST")
        except Exception:
            pass
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()
        cls.tmpdir.cleanup()

    def test_health_version(self):
        self.assertEqual(self.health.get("version"), "1.4.2")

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

    def test_patch_toggles_reasoning_and_vision_in_realtime(self):
        model = str(self.models_dir / "Tiny-Reasoner-Vision-Instruct-Q4_K_M.gguf")
        status, started = _request(
            self.base,
            "/api/servers/srv-caps/start",
            method="POST",
            payload={
                "id": "srv-caps",
                "name": "Caps",
                "port": 18776,
                "model": model,
                "model_name": "Tiny-Reasoner-Vision-Instruct-Q4_K_M",
                "detected_capabilities": ["Chat", "Reasoning", "Vision"],
                "enabled_capabilities": {"Chat": True, "Reasoning": True, "Vision": True},
            },
        )
        self.assertEqual(status, 200, started)
        runtime = self._wait_running("srv-caps")
        self.assertTrue(runtime["enabled_capabilities"].get("Reasoning"))
        self.assertTrue(runtime["enabled_capabilities"].get("Vision"))

        status, chat = _request(
            self.base,
            "/api/servers/srv-caps/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "hello"}]},
        )
        self.assertEqual(status, 200, chat)
        message = chat["choices"][0]["message"]
        self.assertTrue(message.get("reasoning_content") or message.get("reasoning"))

        status, patched = _request(
            self.base,
            "/api/servers/srv-caps/capabilities",
            method="PATCH",
            payload={"capability": "Reasoning", "enabled": False},
        )
        self.assertEqual(status, 200, patched)
        self.assertFalse(patched["enabled_capabilities"]["Reasoning"])
        self.assertTrue(patched["enabled_capabilities"]["Vision"])

        status, logs = _request(self.base, "/api/logs")
        self.assertEqual(status, 200)
        messages = [item["msg"] for item in logs["logs"]]
        self.assertTrue(any("[config] Reasoning disabled in real time" in msg for msg in messages), messages)

        status, chat = _request(
            self.base,
            "/api/servers/srv-caps/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "hello again"}]},
        )
        self.assertEqual(status, 200, chat)
        message = chat["choices"][0]["message"]
        self.assertFalse(message.get("reasoning_content"))
        self.assertFalse(message.get("reasoning"))

        status, patched = _request(
            self.base,
            "/api/servers/srv-caps/capabilities",
            method="PATCH",
            payload={"capability": "Vision", "enabled": False},
        )
        self.assertEqual(status, 200, patched)
        self.assertFalse(patched["enabled_capabilities"]["Vision"])
        status, logs = _request(self.base, "/api/logs")
        messages = [item["msg"] for item in logs["logs"]]
        self.assertTrue(any("[config] Vision disabled in real time" in msg for msg in messages), messages)

        # Re-enable reasoning in real time (no restart) and confirm it returns.
        status, patched = _request(
            self.base,
            "/api/servers/srv-caps/capabilities",
            method="PATCH",
            payload={"capabilities": {"Reasoning": True}},
        )
        self.assertEqual(status, 200, patched)
        self.assertTrue(patched["enabled_capabilities"]["Reasoning"])
        status, chat = _request(
            self.base,
            "/api/servers/srv-caps/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "think"}]},
        )
        self.assertEqual(status, 200, chat)
        message = chat["choices"][0]["message"]
        self.assertTrue(message.get("reasoning_content"))

        status, denied = _request(
            self.base,
            "/api/servers/srv-caps/v1/chat/completions",
            method="POST",
            payload={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is in this image?"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                        ],
                    }
                ]
            },
        )
        self.assertEqual(status, 400, denied)
        detail = denied.get("detail") or (denied.get("error") or {}).get("message") or ""
        self.assertIn("Vision is disabled", str(detail))

        _request(self.base, "/api/servers/srv-caps/stop", method="POST")


if __name__ == "__main__":
    unittest.main()
