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
from fastapi import HTTPException  # noqa: E402

from backend.auth import LOGIN_MAX_ATTEMPTS, LOGIN_USERNAME_MAX_ATTEMPTS, _LOGIN_ATTEMPTS, _rate_keys, check_login_rate  # noqa: E402
from backend.runner import strata  # noqa: E402


class _Req:
    def __init__(self, host: str):
        self.client = type("C", (), {"host": host})()
        self.headers = {}


class KvTimeoutTests(unittest.TestCase):
    def test_timeout_keeps_busy_chat_ownership(self):
        runtime = type(
            "R",
            (),
            {
                "id": "srv",
                "status": "running",
                "port": 9,
                "endpoint": "http://127.0.0.1:9",
                "config": {"engine": "llama.cpp"},
                "mmproj_path": "",
                "model": "/nope.gguf",
            },
        )()
        kv_cache.note_process_started("srv")
        kv_cache._pin("srv", "chat-a", 0)
        kv_cache._INFLIGHT.add(("srv", "chat-a"))

        async def busy(*_args, **_kwargs):
            return None

        async def run():
            with mock.patch.object(kv_cache, "enabled", return_value=True), mock.patch.object(
                kv_cache, "skip_reason", return_value=""
            ), mock.patch.object(kv_cache, "_int", return_value=1), mock.patch.object(kv_cache, "_assign_slot", side_effect=busy):
                with self.assertRaises(HTTPException) as raised:
                    await kv_cache.restore_for_request(runtime, {"messages": []}, "chat-b")
                self.assertEqual(raised.exception.status_code, 503)
                self.assertEqual(kv_cache._owned_slot("srv", "chat-a"), 0)

        asyncio.run(run())
        kv_cache.clear_server("srv")

    def test_unknown_owner_still_skips_save(self):
        self.assertIsNone(kv_cache._owned_slot("srv", "missing"))


class LoginRateKeyTests(unittest.TestCase):
    def test_username_ceiling_is_above_the_address_limit(self):
        keys = _rate_keys(_Req("203.0.113.10"), "Admin")
        self.assertIn("ip:203.0.113.10", keys)
        self.assertIn("203.0.113.10:admin", keys)
        self.assertGreater(LOGIN_USERNAME_MAX_ATTEMPTS, LOGIN_MAX_ATTEMPTS)
        _LOGIN_ATTEMPTS.clear()
        req = _Req("203.0.113.10")
        for _ in range(LOGIN_MAX_ATTEMPTS):
            check_login_rate(req, "Admin")
        with self.assertRaises(HTTPException) as raised:
            check_login_rate(req, "Admin")
        self.assertEqual(raised.exception.status_code, 429)
        self.assertLess(len(_LOGIN_ATTEMPTS.get("user:admin") or []), LOGIN_USERNAME_MAX_ATTEMPTS)
        _LOGIN_ATTEMPTS.clear()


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
        ), mock.patch.object(strata, "_compute_pids", return_value={4242}), mock.patch.object(
            strata, "collect_process_tree", return_value=[(4242, 0.0)]
        ):
            note = asyncio.run(strata.wait_for_gpu_release(4242))
        self.assertIn("did not exit", note)

    def test_wait_sees_child_listed_by_nvidia_smi(self):
        import subprocess
        import sys
        import time

        parent = subprocess.Popen(
            [sys.executable, "-c", "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)']); time.sleep(20)"]
        )
        try:
            deadline = time.time() + 3
            tree = []
            while time.time() < deadline:
                tree = strata.collect_process_tree(parent.pid)
                if len(tree) >= 2:
                    break
                time.sleep(0.1)
            self.assertGreaterEqual(len(tree), 2)
            child = next(pid for pid, _created in tree if pid != parent.pid)
            with mock.patch.object(strata, "gpu_release_wait_seconds", return_value=1.2), mock.patch.object(
                strata, "_compute_pids", return_value={child}
            ):
                started = time.monotonic()
                note = asyncio.run(strata.wait_for_gpu_release(tree))
            self.assertGreaterEqual(time.monotonic() - started, 1.0)
            self.assertIn("did not exit", note)
            self.assertNotIn(parent.pid, {child})
        finally:
            parent.kill()
            parent.wait(timeout=5)
