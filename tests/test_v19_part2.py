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
        # cloudflared-style: visitor spoofs X-Real-IP; only X-Forwarded-For is set by the proxy.
        spoof_real = {"x-forwarded-for": "203.0.113.10", "x-real-ip": "9.9.9.9"}
        self.assertEqual(client_ip("127.0.0.1", spoof_real), "203.0.113.10")
        # Outer proxy: nginx appends, so the visitor is not the left-most hop.
        outer = {"x-forwarded-for": "198.51.100.20, 203.0.113.10"}
        self.assertEqual(client_ip("127.0.0.1", outer), "203.0.113.10")


class EngineCompatTests(unittest.TestCase):
    def test_library_tags_and_uncertain(self):
        qwen = engines_for_model({"name": "Qwen4-35B-A3B-UD-Q4_K_M.gguf", "architecture": "qwen4", "path": "/m/q.gguf", "expert_count": 64})
        self.assertIn("llama.cpp", qwen["engines"])
        self.assertIn("strata", qwen["engines"])
        dense = engines_for_model({"name": "llama-7b.gguf", "architecture": "llama", "path": "/m/l.gguf", "expert_count": 0})
        self.assertEqual(dense["engines"], ["llama.cpp"])
        dense_family = engines_for_model({"name": "qwen4-dense.gguf", "architecture": "qwen4", "path": "/data/qwen4/dense.gguf", "expert_count": 0})
        self.assertNotIn("strata", dense_family["engines"])
        moe = engines_for_model({"name": "mystery-moe.gguf", "architecture": "custom", "path": "/m/m.gguf", "expert_count": 8})
        self.assertIn("strata", moe["uncertain"])
        proj = engines_for_model({"name": "mmproj-model.gguf", "path": "/m/mmproj-model.gguf", "is_projector": True})
        self.assertNotIn("llama.cpp", proj["engines"])
        diff = engines_for_model({"name": "flux.gguf", "path": "/m/flux.gguf", "diffusion_role": "model"})
        self.assertNotIn("llama.cpp", diff["engines"])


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


class StrataConfigTests(unittest.TestCase):
    def test_overlay_keeps_exe_and_respects_zero_reserve(self):
        from backend.runner import strata

        class Runtime:
            id = "s1"
            model = "/m/q.gguf"
            model_name = "q"
            context = 8192
            parallel = 1
            port = 8095
            gpu_assignment = "auto"
            config = {"strata_vram_reserve_mib": 0, "strata_vram_reserve_later_mib": 0, "strata_vision": "off", "strata_spec": "none", "strata_kv": "int8"}

        base = {
            "exe": "/opt/strata/bin/strata",
            "tokenizer": "/opt/strata/tokenizer",
            "args": ["--pack", "pack", "--native", "trunk.gguf", "--mtp", "/draft", "--vision"],
            "vision": {"exe": "strata-vision", "gpu": True},
            "mtp": True,
        }
        out = strata.overlay_config(base, Runtime())
        self.assertEqual(out["exe"], "/opt/strata/bin/strata")
        self.assertIn("--pack", out["args"])
        self.assertEqual(out["args"][out["args"].index("--vram-reserve-mib") + 1], "0")
        self.assertFalse(out["mtp"])
        self.assertNotIn("vision", out)
        self.assertNotIn("--vision", out["args"])


class PidEngineTests(unittest.TestCase):
    def test_engine_markers(self):
        from backend.runner.llama import pid_matches_engine

        with mock.patch("backend.runner.llama.pid_cmdline", return_value="/opt/strata serve --profile x"):
            self.assertTrue(pid_matches_engine(1, "strata"))
            self.assertFalse(pid_matches_engine(1, "llama.cpp"))
        with mock.patch("backend.runner.llama.pid_cmdline", return_value="bash /opt/qengine/server/run.sh 8080"):
            self.assertTrue(pid_matches_engine(1, "qengine"))
