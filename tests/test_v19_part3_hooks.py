"""v1.9 before_chat direct reply and preset listing."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.plugins.hooks import _messages_from, take_direct_reply  # noqa: E402
from backend.presets import BUILTIN  # noqa: E402


class HookShapeTests(unittest.TestCase):
    def test_messages_return_still_works(self):
        self.assertEqual(_messages_from({"messages": [{"role": "user", "content": "hi"}]})[0]["content"], "hi")
        self.assertIsNone(_messages_from({"reply": "hello"}))
        self.assertIsNone(take_direct_reply())
        self.assertIn("coding", BUILTIN)
