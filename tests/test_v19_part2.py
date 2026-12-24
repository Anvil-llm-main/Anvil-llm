"""v1.9 part 1 follow-up and part 2: client IP, engine tags, QEngine host check."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.client_ip import client_ip  # noqa: E402
from backend.runner.engines.compat import engines_for_model  # noqa: E402
from backend.runner import qengine  # noqa: E402
from backend.runner.strata import health_ok  # noqa: E402


class ClientIpTests(unittest.TestCase):
    def test_spoofed_xff_through_loopback_uses_trusted_end(self):
        headers = {
            "x-forwarded-for": "9.9.9.9, 203.0.113.10",
            "x-real-ip": "203.0.113.10",
        }
        self.assertEqual(client_ip("127.0.0.1", headers), "203.0.113.10")
        spoof_only = {"x-forwarded-for": "9.9.9.9, 203.0.113.10"}
        self.assertEqual(client_ip("127.0.0.1", spoof_only), "203.0.113.10")
        self.assertEqual(client_ip("198.51.100.8", spoof_only), "198.51.100.8")


class EngineCompatTests(unittest.TestCase):
    def test_library_tags_and_uncertain(self):
        qwen = engines_for_model({"name": "Qwen4-35B-A3B-UD-Q4_K_M.gguf", "architecture": "qwen4", "path": "/m/q.gguf", "expert_count": 64})
        self.assertIn("llama.cpp", qwen["engines"])
        self.assertIn("strata", qwen["engines"])
        dense = engines_for_model({"name": "llama-7b.gguf", "architecture": "llama", "path": "/m/l.gguf", "expert_count": 0})
        self.assertEqual(dense["engines"], ["llama.cpp"])
        moe = engines_for_model({"name": "mystery-moe.gguf", "architecture": "custom", "path": "/m/m.gguf", "expert_count": 8})
        self.assertIn("strata", moe["uncertain"])


class QEngineHostTests(unittest.TestCase):
    def test_t4_cannot_run_qengine(self):
        fake = [{"index": 0, "name": "Tesla T4", "compute_cap": 7.5, "compute_cap_text": "7.5", "driver": "580.0", "memory_mb": 16384}]
        with mock.patch.object(qengine.host, "nvidia_gpus", return_value=fake):
            req = qengine.requirements()
        self.assertFalse(req["ok"])
        self.assertTrue(any("T4" in p or "8.6" in p for p in req["problems"]))


class StrataHealthTests(unittest.TestCase):
    def test_health_requires_loaded(self):
        class Resp:
            status_code = 200

            def json(self):
                return {"status": "ok", "loaded": False}

        self.assertFalse(health_ok(Resp()))

        class Ready(Resp):
            def json(self):
                return {"status": "ok", "loaded": True}

        self.assertTrue(health_ok(Ready()))
