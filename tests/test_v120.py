"""v1.2.0 live telemetry collector, REST snapshot, and WebSocket stream."""

from __future__ import annotations

import asyncio
import json
import os
import ssl
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from subprocess import DEVNULL, Popen
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _request(base: str, path: str):
    req = urllib.request.Request(base + path)
    with urllib.request.urlopen(req, timeout=8) as resp:
        raw = resp.read().decode("utf-8")
        ctype = resp.headers.get("Content-Type", "")
        payload = json.loads(raw) if raw and "json" in ctype else raw
        return resp.status, payload


class CollectorUnitTests(unittest.TestCase):
    def test_snapshot_has_host_metrics(self):
        from backend.telemetry import take_snapshot

        snap = take_snapshot()
        self.assertIn("ts", snap)
        self.assertIn("host", snap)
        self.assertIn("cpu_percent", snap["host"])
        self.assertIn("memory", snap["host"])
        self.assertIn("percent", snap["host"]["memory"])
        self.assertIn("uptime_seconds", snap["host"])
        self.assertIn("disk", snap["host"])
        self.assertIn("gpu_available", snap)
        self.assertIsInstance(snap["gpu_available"], bool)
        if not snap["gpu_available"]:
            self.assertEqual(snap["gpu"]["util_percent"], 0)
            self.assertIn("No GPU", snap["gpu"]["name"])

    def test_gpu_filter_all_and_missing(self):
        from backend.telemetry import apply_gpu_filter, take_snapshot

        snap = take_snapshot()
        all_view = apply_gpu_filter(snap, "all")
        self.assertEqual(all_view["gpu_filter"], "all")
        missing = apply_gpu_filter(snap, "99")
        self.assertEqual(missing["gpu_filter"], "99")
        self.assertFalse(missing["gpu"]["available"])


class TelemetryApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(Path(cls.tmpdir.name) / "data")
        cls.port = 8767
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
        # allow the collector to store a couple of samples
        time.sleep(1.3)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()
        cls.tmpdir.cleanup()

    def test_health_version(self):
        self.assertEqual(self.health.get("version"), f"{__version__}")

    def test_telemetry_rest(self):
        status, payload = _request(self.base, "/api/telemetry")
        self.assertEqual(status, 200)
        current = payload["current"]
        self.assertIn("cpu_percent", current["host"])
        self.assertGreaterEqual(current["host"]["memory"]["total_gb"], 0)
        self.assertIsInstance(payload["history"], list)
        self.assertGreaterEqual(len(payload["history"]), 1)
        self.assertIn("gpu_available", current)
        status, filtered = _request(self.base, "/api/telemetry?gpu=all")
        self.assertEqual(status, 200)
        self.assertEqual(filtered["gpu_filter"], "all")

    def test_websocket_stream(self):
        import websockets

        async def _collect():
            frames = []
            uri = f"ws://127.0.0.1:{self.port}/ws/telemetry"
            async with websockets.connect(uri, open_timeout=5) as socket:
                while len(frames) < 3:
                    raw = await asyncio.wait_for(socket.recv(), timeout=5)
                    frames.append(json.loads(raw))
            return frames

        frames = asyncio.run(_collect())
        self.assertGreaterEqual(len(frames), 2)
        self.assertEqual(frames[0].get("type"), "hello")
        self.assertIn("current", frames[0])
        self.assertIn("history", frames[0])
        samples = [frame for frame in frames if frame.get("type") == "sample"]
        self.assertGreaterEqual(len(samples), 1)
        first = samples[0]["current"]
        self.assertIn("cpu_percent", first["host"])
        self.assertIn("memory", first["host"])
        if len(samples) >= 2:
            self.assertNotEqual(samples[0]["current"]["ts"], samples[1]["current"]["ts"])


if __name__ == "__main__":
    unittest.main()
