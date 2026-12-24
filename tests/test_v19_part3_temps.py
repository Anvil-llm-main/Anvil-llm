"""v1.9 temperature history sampling."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import temp_history  # noqa: E402


class TempHistoryTests(unittest.TestCase):
    def test_sample_and_prune_window(self):
        temp_history._LAST = 0
        temp_history.maybe_sample([{"label": "GPU0", "temp_c": 41.5, "fan_percent": 30}])
        data = temp_history.history()
        self.assertIn("GPU0", data["series"])
        self.assertEqual(data["hours"], 72)
        self.assertGreaterEqual(data["interval_s"], 15)
