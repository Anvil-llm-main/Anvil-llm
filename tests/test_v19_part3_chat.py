"""v1.9 chat history is stored per user."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.chat_history import load_for, save_for  # noqa: E402


class ChatHistoryTests(unittest.TestCase):
    def test_users_do_not_share_history(self):
        save_for("alice", {"conversations": [{"id": "a", "messages": []}], "activeId": "a"}, force=True)
        save_for("bob", {"conversations": [{"id": "b", "messages": []}], "activeId": "b"}, force=True)
        self.assertEqual(load_for("alice")["activeId"], "a")
        self.assertEqual(load_for("bob")["activeId"], "b")
        self.assertNotEqual(load_for("alice")["activeId"], load_for("bob")["activeId"])
