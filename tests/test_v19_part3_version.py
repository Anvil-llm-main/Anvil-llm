"""v1.9 version comparisons."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import __version__  # noqa: E402
from backend.plugins.manifest import parse_version as plugin_version  # noqa: E402
from backend.updater.anvil import parse_version as updater_version  # noqa: E402


class VersionTests(unittest.TestCase):
    def test_19_is_newer_than_181j_and_equal_to_190(self):
        self.assertEqual(__version__, "1.9.1c")
        self.assertGreater(updater_version("1.9.1c"), updater_version("1.9.1b"))
        self.assertGreater(updater_version("1.9.1b"), updater_version("1.9.1a"))
        self.assertGreater(updater_version("1.9.1a"), updater_version("1.9"))
        self.assertGreater(updater_version("1.9"), updater_version("1.8.1j"))
        self.assertEqual(updater_version("1.9"), updater_version("1.9.0"))
        self.assertGreater(plugin_version("1.9.1c"), plugin_version("1.9.0"))
        self.assertGreater(plugin_version("1.9"), plugin_version("1.8.1j"))
        self.assertEqual(plugin_version("1.9"), plugin_version("1.9.0"))
        self.assertTrue(plugin_version("1.9.1c") >= plugin_version("1.9.0"))
