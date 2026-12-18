"""v1.5.4: unify the GGUF-Radar updater around the built-in engine version."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import __version__  # noqa: E402
from backend.radar import engine  # noqa: E402
from backend.updater import anvil, radar  # noqa: E402
from test_v153a_stage4a import _FakeGitHub, _IsolatedData  # noqa: E402


class VersionTests(unittest.TestCase):
    def test_version_is_153d(self):
        self.assertEqual(__version__, f"{__version__}")
        self.assertIn(f'version = "{__version__}"', (ROOT / "pyproject.toml").read_text())
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn(f'id="version-pill">v{__version__}', index)
        self.assertIn(f'id="dashboard-version">v{__version__}', index)
        self.assertIn(f'id="footer-version">Anvil-LLM v{__version__}', index)
        self.assertIn(f"Anvil-LLM v{__version__}", (ROOT / "frontend/licenses.html").read_text())
        self.assertIn(f'"v{__version__}"', (ROOT / "frontend/js/app.js").read_text())
        self.assertGreater(anvil.parse_version("1.5.4"), anvil.parse_version("1.5.3c"))
        changelog = (ROOT / "CHANGELOG.md").read_text()
        self.assertIn("## v1.5.4", changelog)
        self.assertIn("v0.1.8 (built-in)", changelog)
        self.assertIn("Update GGUF-Radar", changelog)


class BuiltinVersionUnitTests(unittest.TestCase):
    def test_shipped_baseline_is_upstream_0_1_8(self):
        self.assertEqual(engine.ENGINE_VERSION, "0.1.8")
        self.assertEqual(engine.BASELINE_VERSION, "0.1.8")
        self.assertFalse(radar.version_greater("0.1.8", "0.1.8"))
        self.assertFalse(radar.version_greater("v0.1.8", "0.1.8"))
        self.assertTrue(radar.version_greater("0.1.9", "0.1.8"))
        self.assertTrue(radar.version_greater("v0.2.0", "0.1.8"))
        self.assertFalse(radar.version_greater("0.1.7", "0.1.8"))
        self.assertFalse(radar.version_greater(None, "0.1.8"))

    def test_frontend_shows_unified_builtin_card(self):
        index = (ROOT / "frontend/index.html").read_text()
        stage4 = (ROOT / "frontend/js/stage4.js").read_text()
        self.assertIn("Installed version", index)
        self.assertIn("Latest available", index)
        self.assertIn('id="radar-installed"', index)
        self.assertIn('id="radar-latest"', index)
        self.assertIn('id="radar-uptodate-pill"', index)
        self.assertIn("Up to date", index)
        self.assertNotIn("Installed upstream", index)
        self.assertNotIn("Latest upstream", index)
        self.assertNotIn('id="radar-builtin"', index)
        self.assertNotIn("Built-in engine", index)
        self.assertNotIn("Install GGUF-Radar", index)
        self.assertNotIn("Install GGUF-Radar", stage4)
        self.assertNotIn("Not installed (built-in rules in use)", stage4)
        self.assertIn('apply.textContent = "Update GGUF-Radar"', stage4)
        self.assertIn("radar-uptodate-pill", stage4)
        self.assertIn("/api/updates/radar/", stage4)


class RadarBuiltinUpdaterTests(_IsolatedData):
    def setUp(self):
        super().setUp()
        self.gh = _FakeGitHub()
        self._gh_patch = mock.patch.dict(os.environ, {"LLM_DASH_GITHUB_API": self.gh.url})
        self._gh_patch.start()

    def tearDown(self):
        self._gh_patch.stop()
        self.gh.close()
        super().tearDown()

    def _status(self, path="/api/updates/radar"):
        return self.client.get(path).json()

    def test_status_reports_builtin_immediately_on_load(self):
        for path in ("/api/updates/radar", "/api/updates/radar/status"):
            status = self._status(path)
            self.assertEqual(status["installed"]["version"], "0.1.8", path)
            self.assertEqual(status["installed"]["source"], "built-in", path)
            self.assertEqual(status["installed"]["label"], "v0.1.8 (built-in)", path)
            self.assertIsNone(status["latest"])
            self.assertFalse(status["update_available"])
            self.assertNotEqual(status["status"], "update-available")
            self.assertIsNone(radar.notice())

        overview = self.client.get("/api/updates/overview").json()
        self.assertEqual(overview["radar"]["installed"]["version"], "0.1.8")
        self.assertFalse(overview["radar"]["update_available"])
        self.assertFalse(any(item["component"] == "GGUF-Radar" for item in overview["notices"]))

    def test_matching_latest_is_not_an_update(self):
        data = self.client.post("/api/updates/radar/check").json()
        self.assertEqual(data["installed"]["version"], "0.1.8")
        self.assertEqual(data["installed"]["label"], "v0.1.8 (built-in)")
        self.assertEqual(data["latest"]["version"], "0.1.8")
        self.assertFalse(data["update_available"])
        self.assertEqual(data["status"], "up-to-date")
        self.assertIsNone(radar.notice())
        notices = self.client.get("/api/updates/overview").json()["notices"]
        self.assertFalse(any(item["component"] == "GGUF-Radar" for item in notices))
        self.assertFalse(any(item.get("key", "").startswith("radar:") for item in notices))

    def test_newer_version_marks_update_and_updates_builtin_in_place(self):
        self.client.post("/api/updates/radar/check")
        self.gh.version = "0.1.9"
        data = self.client.post("/api/updates/radar/check").json()
        self.assertTrue(data["update_available"])
        self.assertEqual(data["latest"]["version"], "0.1.9")
        self.assertEqual(data["installed"]["version"], "0.1.8")
        notice = radar.notice()
        self.assertIsNotNone(notice)
        self.assertEqual(notice["component"], "GGUF-Radar")
        self.assertEqual(notice["key"], "radar:0.1.9")
        self.assertIn("v0.1.8 (built-in)", notice["detail"])
        notices = self.client.get("/api/updates/overview").json()["notices"]
        self.assertTrue(any(item["key"] == "radar:0.1.9" for item in notices))

        data = self.client.post("/api/updates/radar/apply").json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["installed"]["version"], "0.1.9")
        self.assertEqual(data["installed"]["source"], "updated")
        self.assertEqual(data["installed"]["label"], "v0.1.9")
        self.assertFalse(data["update_available"])
        self.assertTrue(data["backup_available"])
        self.assertIsNotNone(data["backup"])
        self.assertTrue((radar.radar_root() / "current" / "src" / "gguf_radar" / "__init__.py").is_file())
        self.assertEqual(engine.active_version(), "0.1.9")
        self.assertIsNone(radar.notice())
        about = self.client.get("/api/radar/about").json()
        self.assertEqual(about["version"], "0.1.9")

        data = self.client.post("/api/updates/radar/rollback").json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["installed"]["version"], "0.1.8")
        self.assertEqual(data["installed"]["source"], "built-in")
        self.assertEqual(data["installed"]["label"], "v0.1.8 (built-in)")
        self.assertFalse((radar.radar_root() / "current").exists())
        self.assertEqual(engine.active_version(), "0.1.8")
        about = self.client.get("/api/radar/about").json()
        self.assertEqual(about["version"], "0.1.8")

    def test_v0_2_0_update_then_rollback_preserves_backup_chain(self):
        self.gh.version = "0.2.0"
        data = self.client.post("/api/updates/radar/check").json()
        self.assertTrue(data["update_available"])
        self.assertEqual(data["latest"]["version"], "0.2.0")
        self.assertTrue(any(item["component"] == "GGUF-Radar" for item in self.client.get("/api/updates/overview").json()["notices"]))
        data = self.client.post("/api/updates/radar/apply").json()
        self.assertEqual(data["installed"]["version"], "0.2.0")
        self.assertEqual(engine.active_version(), "0.2.0")
        self.assertTrue(data["backup_available"])
        data = self.client.post("/api/updates/radar/rollback").json()
        self.assertEqual(data["installed"]["label"], "v0.1.8 (built-in)")
        self.assertEqual(engine.active_version(), "0.1.8")


if __name__ == "__main__":
    unittest.main()
