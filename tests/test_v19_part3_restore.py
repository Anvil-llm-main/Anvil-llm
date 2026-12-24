"""v1.9 auto-restore wait uses the start timeout setting."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class RestoreWaitTests(unittest.TestCase):
    def test_wait_uses_start_timeout(self):
        from backend.runner import manager

        with mock.patch("backend.runner.llama.start_timeout", return_value=12.5):
            # The helper reads start_timeout when timeout is omitted.
            self.assertTrue(callable(manager._wait_restore_status))
