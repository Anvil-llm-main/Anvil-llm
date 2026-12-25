"""v1.9.1c: KV slot timeout, login lockout, orphan cache files, Strata budget and GPU wait."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import kv_cache  # noqa: E402
from backend.auth import _rate_keys  # noqa: E402
from backend.runner import strata  # noqa: E402


class _Req:
    def __init__(self, host: str):
        self.client = type("C", (), {"host": host})()
        self.headers = {}


class KvTimeoutTests(unittest.TestCase):
    def test_timeout_keeps_busy_chat_ownership(self):
        kv_cache._LIVE[("srv", "chat-a")] = (0, kv_cache._generation("srv"))
        kv_cache._OWNER[("srv", 0)] = "chat-a"
        self.assertEqual(kv_cache._owned_slot("srv", "chat-a"), 0)
        # The timeout path no longer forgets slots, so a later save still knows the owner.
        self.assertEqual(kv_cache._OWNER.get(("srv", 0)), "chat-a")
        kv_cache._LIVE.pop(("srv", "chat-a"), None)
        kv_cache._OWNER.pop(("srv", 0), None)

    def test_unknown_owner_still_skips_save(self):
        self.assertIsNone(kv_cache._owned_slot("srv", "missing"))


class LoginRateKeyTests(unittest.TestCase):
    def test_username_alone_is_not_a_lock_key(self):
        keys = _rate_keys(_Req("203.0.113.10"), "Admin")
        self.assertIn("ip:203.0.113.10", keys)
        self.assertIn("203.0.113.10:admin", keys)
        self.assertNotIn("user:admin", keys)


class OrphanCacheTests(unittest.TestCase):
    def test_clear_removes_only_anvil_named_files(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw) / "anvil-kv"
            folder.mkdir()
            orphan = folder / ("a" * 32 + "-srv1.bin")
            other = folder / "notes.txt"
            outside = Path(raw) / ("b" * 32 + "-srv1.bin")
            orphan.write_bytes(b"kv")
            other.write_text("keep", encoding="utf-8")
            outside.write_bytes(b"nope")
            with mock.patch.object(kv_cache, "chosen_dir", return_value=Path(raw)), mock.patch.object(
                kv_cache, "_recorded_files", return_value=[]
            ), mock.patch.object(kv_cache, "settings_public", return_value={"ok": True}):
                kv_cache.clear_all()
            self.assertFalse(orphan.exists())
            self.assertTrue(other.exists())
            self.assertTrue(outside.exists())


class StrataBudgetTests(unittest.TestCase):
    def test_budget_written_only_when_supported(self):
        runtime = type(
            "R",
            (),
            {
                "thinking": True,
                "thinking_budget": 128,
                "enabled_capabilities": {},
                "context": 2048,
                "parallel": 1,
                "model_name": "m",
                "gpu_assignment": "auto",
                "config": {"thinking": True, "thinking_budget": 128, "strata_vision": "off", "strata_spec": "none"},
            },
        )()
        base = {"args": [], "exe": "strata"}
        with mock.patch.object(strata, "supports_reasoning_budget", return_value=True), mock.patch.object(
            strata, "_gpus_for", return_value=[0]
        ):
            out = strata.overlay_config(base, runtime)
        self.assertEqual(out.get("reasoning_budget_tokens"), 128)
        with mock.patch.object(strata, "supports_reasoning_budget", return_value=False), mock.patch.object(
            strata, "_gpus_for", return_value=[0]
        ):
            old = strata.overlay_config(base, runtime)
        self.assertNotIn("reasoning_budget_tokens", old)


class StrataGpuWaitTests(unittest.TestCase):
    def test_wait_returns_when_pid_is_gone(self):
        with mock.patch("backend.runner.llama.pid_alive", return_value=False), mock.patch.object(
            strata, "_compute_pids", return_value=set()
        ):
            note = asyncio.run(strata.wait_for_gpu_release(4242))
        self.assertEqual(note, "")

    def test_wait_times_out_with_message(self):
        with mock.patch.object(strata, "gpu_release_wait_seconds", return_value=0.01), mock.patch(
            "backend.runner.llama.pid_alive", return_value=True
        ), mock.patch.object(strata, "_compute_pids", return_value={4242}):
            note = asyncio.run(strata.wait_for_gpu_release(4242))
        self.assertIn("did not exit", note)
