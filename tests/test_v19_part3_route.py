"""v1.9 route_model hook helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.plugins.hooks import safe_headers  # noqa: E402


class RouteModelTests(unittest.TestCase):
    def test_headers_drop_credentials(self):
        cleaned = safe_headers({
            "Authorization": "Bearer secret",
            "X-Api-Key": "abc",
            "X-Anvil-Session": "sess",
            "User-Agent": "pytest",
        })
        self.assertNotIn("authorization", cleaned)
        self.assertNotIn("x-api-key", cleaned)
        self.assertEqual(cleaned.get("x-anvil-session"), "sess")
        self.assertEqual(cleaned.get("user-agent"), "pytest")
