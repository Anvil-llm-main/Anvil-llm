"""v1.9 session key helper."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.session_key import session_key  # noqa: E402


class SessionKeyTests(unittest.TestCase):
    def test_order_and_user_separation(self):
        body = {"user": "chat-a", "messages": [{"role": "user", "content": "hello"}]}
        headers = {"x-anvil-session": "sess-1"}
        first = session_key(headers=headers, body=body, user="alice")
        again = session_key(headers=headers, body=body, user="alice")
        self.assertEqual(first, again)
        self.assertEqual(len(first), 64)
        self.assertNotEqual(first, session_key(headers=headers, body=body, user="bob"))
        from_body = session_key(headers={}, body=body, user="alice")
        self.assertNotEqual(first, from_body)
        hashed = session_key(headers={}, body={"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
        ]}, user="alice")
        self.assertEqual(hashed, session_key(headers={}, body={"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
        ]}, user="alice"))
        self.assertNotIn("sess-1", first)
        self.assertNotIn("chat-a", from_body)
