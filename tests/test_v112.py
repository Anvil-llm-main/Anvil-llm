"""v1.1.2 API checks: license, GPUs, model mtime sort, folders + scan."""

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
from subprocess import Popen, DEVNULL
from urllib.parse import urlencode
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


class V112ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        names = [
            "alpha-Q4_K_M.gguf",
            "bravo-Q5_K_M.gguf",
            "charlie-Q8_0.gguf",
            "delta-F16.gguf",
            "echo-Q3_K_S.gguf",
            "foxtrot-Q4_0.gguf",
            "golf-Q6_K.gguf",
        ]
        now = time.time()
        for index, name in enumerate(names):
            path = cls.models_dir / name
            path.write_bytes(b"GGUF" + name.encode() + b"\0" * 32)
            mtime = now - (len(names) - 1 - index) * 60
            os.utime(path, (mtime, mtime))
        cls.expected_newest = [name[:-5] for name in reversed(names)]

        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8765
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

    def test_health_version(self):
        self.assertEqual(self.health.get("status"), "ok")
        self.assertEqual(self.health.get("version"), f"{__version__}")

    def test_root_and_assets(self):
        status, body, headers = _request(self.base, "/")
        self.assertEqual(status, 200)
        self.assertIn("content-security-policy", {k.lower() for k in headers})
        self.assertIn("tab-menu-toggle", body)
        self.assertIn("telemetry-gpu", body)
        self.assertIn("library-pager", body)
        self.assertIn("browse-folder-btn", body)
        self.assertNotIn("folder-path", body)
        self.assertNotIn("SQLite", body)
        self.assertIn("busy-overlay", body)
        self.assertIn("web-protocol-switch", body)
        self.assertNotIn("arrives in", body)
        # The v1.5.5 update overlay legitimately says "Waiting for Anvil-LLM to come back online…".
        self.assertNotIn("Waiting for", body.replace("Waiting for Anvil-LLM to come back online…", ""))
        self.assertIn("anvil-update-overlay", body)
        self.assertEqual(_request(self.base, "/css/styles.css")[0], 200)
        self.assertEqual(_request(self.base, "/js/app.js")[0], 200)

    def test_licence_is_free_without_a_key_and_has_no_tier_switch(self):
        status, payload, _ = _request(self.base, "/api/license")
        self.assertEqual(status, 200)
        self.assertEqual(payload["tier"], "free")
        self.assertFalse(payload["features"]["multi_gpu"])
        self.assertFalse(payload["features"]["multi_server"])
        self.assertEqual(payload["mode"], "licence")
        self.assertEqual(payload["licence"]["state"], "none")
        # The old dev toggle is gone: nobody can pick a tier.
        status, _, _ = _request(self.base, "/api/license", "POST", {"tier": "pro"})
        self.assertIn(status, (404, 405))
        status, payload, _ = _request(self.base, "/api/license")
        self.assertEqual(payload["tier"], "free")

    def test_gpus_fallback(self):
        status, payload, _ = _request(self.base, "/api/system/gpus")
        self.assertEqual(status, 200)
        self.assertIn(payload["source"], {"fallback", "nvidia-smi", "none"})
        if payload["source"] == "none":
            self.assertEqual(payload["count"], 0)
            self.assertEqual(payload["gpus"], [])
            self.assertEqual(payload["detected_backend"], "cpu")
        else:
            self.assertGreaterEqual(payload["count"], 1)
            self.assertTrue(payload["gpus"])
            gpu = payload["gpus"][0]
            self.assertEqual(gpu["index"], 0)
            self.assertIn("label", gpu)
            self.assertTrue(gpu["label"].startswith("GPU 0"))

    def test_folder_add_scan_and_mtime_sort(self):
        path = str(self.models_dir)
        status, payload, _ = _request(
            self.base,
            "/api/models/folders",
            "POST",
            {"path": path, "recursive": True},
        )
        self.assertIn(status, (200, 409))
        status, payload, _ = _request(self.base, "/api/models/scan", "POST")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(payload["count"], 7)
        names = [item["name"] for item in payload["models"]]
        self.assertEqual(names[:7], self.expected_newest)
        for item in payload["models"]:
            self.assertIn("mtime", item)
            self.assertIn("modified_at", item)
            self.assertTrue(item["mtime"])
        status, payload, _ = _request(self.base, "/api/models")
        self.assertEqual(status, 200)
        mtimes = [item["mtime"] for item in payload["models"]]
        self.assertEqual(mtimes, sorted(mtimes, reverse=True))
        status, payload, _ = _request(
            self.base,
            "/api/models/folders",
            "POST",
            {"path": path, "recursive": True},
        )
        self.assertEqual(status, 409)
        self.assertIn("already configured", str(payload.get("detail", "")).lower())


class GpuParseTests(unittest.TestCase):
    def test_parse_and_label(self):
        from backend.system import _parse_smi_line, fallback_gpus, gpu_label, list_gpus

        parsed = _parse_smi_line("0, NVIDIA GeForce RTX 3060, 12288")
        self.assertEqual(parsed["index"], 0)
        self.assertEqual(parsed["label"], "GPU 0 — NVIDIA GeForce RTX 3060 (12 GB)")
        self.assertEqual(gpu_label(1, "RTX 4090", 24576), "GPU 1 — RTX 4090 (24 GB)")
        fallback = fallback_gpus()
        self.assertEqual(fallback["count"], 1)
        self.assertEqual(fallback["source"], "fallback")
        live = list_gpus()
        if live["source"] == "none":
            self.assertEqual(live["count"], 0)
            self.assertEqual(live["gpus"], [])
        else:
            self.assertGreaterEqual(live["count"], 1)
            self.assertTrue(live["gpus"][0]["label"])


if __name__ == "__main__":
    unittest.main()
