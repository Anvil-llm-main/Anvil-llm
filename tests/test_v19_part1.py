"""v1.9 part 1: licence transfer-count flags and marketplace GPU memory fallback."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import licence_testing as lt  # noqa: E402
from backend.licensing import keys  # noqa: E402
from backend.marketplace import huggingface  # noqa: E402

DAY = 86400


class TransferFlagTests(unittest.TestCase):
    def setUp(self):
        for patcher in (
            mock.patch.object(keys, "PUBLIC_KEYS_HEX", (lt.TEST_PUBLIC_HEX,)),
            mock.patch.object(keys, "platform_machine_id", lambda: lt.TEST_MACHINE_ID),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_transfer_count_with_without_and_trial(self):
        # bit 1 set, bits 4-7 = 7 transfers left
        with_count = lt.issue(flags=0x0002 | (7 << 4))
        res = keys.verify_key(with_count)
        self.assertTrue(res.ok, res.reason)
        self.assertTrue(res.licence.transfers_present)
        self.assertEqual(res.licence.transfers_left, 7)

        older = lt.issue(flags=0)
        res = keys.verify_key(older)
        self.assertTrue(res.ok, res.reason)
        self.assertFalse(res.licence.transfers_present)
        self.assertIsNone(res.licence.transfers_left)

        trial = lt.issue(flags=0x0001 | 0x0002 | (3 << 4), expires=int(time.time()) + 7 * DAY)
        res = keys.verify_key(trial)
        self.assertTrue(res.ok, res.reason)
        self.assertTrue(res.licence.is_trial)
        self.assertIsNone(res.licence.transfers_left)


class GpuFallbackBudgetTests(unittest.TestCase):
    def test_fallback_finds_card_when_first_check_has_no_memory(self):
        first = {
            "gpus": [{"index": 0, "name": "NVIDIA", "memory_mb": 0}],
            "count": 1,
            "source": "nvidia-smi",
            "detected_backend": "cuda",
        }
        second = {
            "gpu_available": True,
            "source": "pynvml",
            "gpus": [{"index": 0, "name": "NVIDIA", "memory": {"total_mb": 8192}}],
        }
        with mock.patch.object(huggingface, "list_gpus", return_value=first), mock.patch(
            "backend.telemetry.gpu.read_gpus", return_value=second
        ), mock.patch.dict("os.environ", {}, clear=False):
            # Ensure test env overrides are not set.
            import os

            os.environ.pop("LLM_DASH_TEST_VRAM_BYTES", None)
            os.environ.pop("LLM_DASH_TEST_RAM_BYTES", None)
            budget = huggingface.host_memory_budget()
        self.assertTrue(budget["has_gpu"])
        self.assertEqual(budget["vram_bytes"], 8192 * 1024 * 1024)
        self.assertEqual(budget["source"], "pynvml")
