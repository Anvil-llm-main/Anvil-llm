"""v1.9 KV cache settings and skip rules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import kv_cache  # noqa: E402


class KvCacheTests(unittest.TestCase):
    def test_off_by_default_and_skips_vision(self):
        with mock.patch.object(kv_cache, "enabled", return_value=False):
            self.assertEqual(kv_cache.launch_args(type("R", (), {"config": {}, "mmproj_path": "", "model": "/m.gguf"})()), [])
        runtime = type("R", (), {"config": {"engine": "llama.cpp"}, "mmproj_path": "/m/mmproj.gguf", "model": "/m.gguf", "id": "s"})()
        self.assertIn("mmproj", kv_cache.skip_reason(runtime))
        folder = kv_cache.cache_dir()
        self.assertTrue(folder.is_dir())
        self.assertEqual(folder.name, "anvil-kv")
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
