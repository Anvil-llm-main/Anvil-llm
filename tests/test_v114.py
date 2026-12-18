"""v1.1.4 API checks: settings, GPU backend detection, licenses page."""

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
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _request(base: str, path: str, method: str = "GET", body: dict | None = None):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            payload = json.loads(raw) if raw and "json" in ctype else raw
            return resp.status, payload, dict(resp.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            payload = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            payload = {"detail": raw}
        return exc.code, payload, dict(exc.headers)


class V114ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.data_dir = Path(cls.tmpdir.name) / "data"
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8766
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
                status, payload, _ = _request(cls.base, "/api/health")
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

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()
        cls.tmpdir.cleanup()

    def setUp(self):
        _request(
            self.base,
            "/api/settings",
            "POST",
            {
                "web_protocol": "https",
                "web_port": 443,
                "gpu_backend": "auto",
                "primary_gpu_index": 0,
            },
        )

    def test_health_and_licenses(self):
        self.assertEqual(self.health.get("version"), f"{__version__}")
        status, body, _ = _request(self.base, "/licenses")
        self.assertEqual(status, 200)
        self.assertIn("Open-Source Licenses", body)
        self.assertIn("llama.cpp", body)
        self.assertIn("SQLite", body)
        self.assertIn("FastAPI", body)
        self.assertIn("Uvicorn", body)
        self.assertIn("Starlette", body)
        self.assertIn("Pydantic", body)
        self.assertIn("Nginx", body)
        self.assertIn("Python", body)
        self.assertIn("MIT License", body)
        self.assertIn("Back to Dashboard", body)

    def test_settings_defaults_and_persist(self):
        status, payload, _ = _request(self.base, "/api/settings")
        self.assertEqual(status, 200)
        self.assertEqual(payload["web_protocol"], "https")
        self.assertEqual(payload["web_port"], 443)
        self.assertEqual(payload["gpu_backend"], "auto")
        self.assertEqual(payload["primary_gpu_index"], 0)
        self.assertIn(payload["detected_backend"], {"cuda", "rocm", "vulkan", "cpu"})
        self.assertIn("detected_label", payload)
        status, payload, _ = _request(
            self.base,
            "/api/settings",
            "POST",
            {"web_protocol": "http", "web_port": 80, "gpu_backend": "cpu", "primary_gpu_index": 0},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["web_protocol"], "http")
        self.assertEqual(payload["web_port"], 80)
        self.assertEqual(payload["gpu_backend"], "cpu")
        status, payload, _ = _request(self.base, "/api/settings")
        self.assertEqual(payload["web_protocol"], "http")
        self.assertEqual(payload["gpu_backend"], "cpu")
        status, payload, _ = _request(self.base, "/api/settings", "POST", {"web_protocol": "https"})
        self.assertEqual(status, 200)
        self.assertEqual(payload["web_protocol"], "https")
        self.assertEqual(payload["web_port"], 443)
        status, payload, _ = _request(self.base, "/api/settings", "POST", {"web_protocol": "ftp"})
        self.assertEqual(status, 400)
        status, payload, _ = _request(self.base, "/api/settings", "POST", {"gpu_backend": "metal"})
        self.assertEqual(status, 400)

    def test_gpus_include_detected_backend(self):
        status, payload, _ = _request(self.base, "/api/system/gpus")
        self.assertEqual(status, 200)
        self.assertIn(payload["detected_backend"], {"cuda", "rocm", "vulkan", "cpu"})
        if payload.get("source") == "none":
            self.assertEqual(payload["count"], 0)
            self.assertEqual(payload["gpus"], [])
        else:
            self.assertGreaterEqual(payload["count"], 1)
            self.assertTrue(payload["gpus"][0]["label"])

    def test_protocol_port_switch_defaults(self):
        _request(self.base, "/api/settings", "POST", {"web_protocol": "http", "web_port": 80})
        status, payload, _ = _request(self.base, "/api/settings", "POST", {"web_protocol": "https"})
        self.assertEqual(status, 200)
        self.assertEqual(payload["web_port"], 443)
        status, payload, _ = _request(self.base, "/api/settings", "POST", {"web_protocol": "http"})
        self.assertEqual(payload["web_port"], 80)


class DetectionUnitTests(unittest.TestCase):
    def test_detect_backend_shape(self):
        from backend.system import BACKEND_LABELS, detect_backend, list_gpus

        info = detect_backend()
        self.assertIn(info["detected_backend"], BACKEND_LABELS)
        self.assertEqual(info["detected_label"], BACKEND_LABELS[info["detected_backend"]])
        payload = list_gpus()
        self.assertIn("detected_backend", payload)
        self.assertGreaterEqual(payload["count"], 1)


if __name__ == "__main__":
    unittest.main()
