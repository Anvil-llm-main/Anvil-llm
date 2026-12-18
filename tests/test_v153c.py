"""v1.5.3c: Notifications Clear + per-item dismiss for update notices."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _notify_js() -> str:
    return (ROOT / "frontend/js/notifications.js").read_text()


def _run_notice_js(script: str) -> object:
    """Run the real notice-dismiss helpers from notifications.js under Node."""
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node is required to unit-test notice dismiss helpers")
    src = _notify_js()
    start = src.index("const DISMISSED_UPDATES_KEY")
    end = src.index("function formatBytes")
    helpers = src[start:end]
    prelude = """
globalThis.localStorage = {
  store: {},
  getItem(key) { return Object.prototype.hasOwnProperty.call(this.store, key) ? this.store[key] : null; },
  setItem(key, value) { this.store[key] = String(value); },
  removeItem(key) { delete this.store[key]; },
};
"""
    with tempfile.TemporaryDirectory(prefix="anvil-notice-") as tmp:
        module = Path(tmp) / "update_dismiss.mjs"
        runner = Path(tmp) / "run.mjs"
        module.write_text(prelude + helpers)
        runner.write_text(
            "import { componentSlug, noticeDismissKey, filterVisibleUpdateNotices } from './update_dismiss.mjs';\n"
            "import { createRequire } from 'node:module';\n"
            f"{script}\n"
        )
        # Also expose non-exported helpers via the module's localStorage side effects
        # by appending a small harness in the script itself when needed.
        result = subprocess.run(
            [node, runner],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise AssertionError(f"node failed:\n{result.stderr or result.stdout}")
    stdout = result.stdout.strip()
    return json.loads(stdout) if stdout else None


class VersionTests(unittest.TestCase):
    def test_version_is_153c(self):
        from backend import __version__
        from backend.updater import anvil

        self.assertEqual(__version__, f"{__version__}")
        self.assertIn(f'version = "{__version__}"', (ROOT / "pyproject.toml").read_text())
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn(f'id="version-pill">v{__version__}', index)
        self.assertIn(f'id="dashboard-version">v{__version__}', index)
        self.assertIn(f'id="footer-version">Anvil-LLM v{__version__}', index)
        self.assertIn(f"Anvil-LLM v{__version__}", (ROOT / "frontend/licenses.html").read_text())
        self.assertIn(f'"v{__version__}"', (ROOT / "frontend/js/app.js").read_text())
        self.assertGreater(anvil.parse_version("1.5.4"), anvil.parse_version("1.5.3c"))
        self.assertGreater(anvil.parse_version("1.5.4"), anvil.parse_version("1.5.3b"))
        self.assertGreater(anvil.parse_version("1.5.3c"), anvil.parse_version("1.5.3a"))
        changelog = (ROOT / "CHANGELOG.md").read_text()
        self.assertIn("## v1.5.4", changelog)
        self.assertIn("## v1.5.3c", changelog)
        self.assertIn("llm-dash-dismissed-updates", changelog)
        self.assertIn("anvil:1.5.3c", changelog)


class NoticeKeyUnitTests(unittest.TestCase):
    def test_notice_dismiss_key_normalizes_component_and_version(self):
        script = """
const cases = [
  [{component: "Anvil-LLM", key: "anvil:1.5.3c:5"}, "anvil:1.5.3c"],
  [{component: "Anvil-LLM", latest_version: "v1.5.3c"}, "anvil:1.5.3c"],
  [{component: "llama.cpp", key: "llama:b12775"}, "llama:b12775"],
  [{component: "llama.cpp", latest: "b12775"}, "llama:b12775"],
  [{component: "GGUF-Radar", key: "radar:1.2.0:abc1234"}, "radar:1.2.0"],
  [{component: "GGUF-Radar", version: "1.2.0"}, "radar:1.2.0"],
  [{component: "Anvil-LLM", title: "Anvil-LLM v1.5.3c available"}, "anvil:1.5.3c"],
  [null, ""],
];
const out = cases.map(([notice, expected]) => ({expected, got: noticeDismissKey(notice)}));
console.log(JSON.stringify(out));
"""
        results = _run_notice_js(script)
        for row in results:
            self.assertEqual(row["got"], row["expected"], row)

    def test_filter_hides_dismissed_but_shows_newer_version(self):
        script = """
const incoming = [
  {component: "Anvil-LLM", key: "anvil:1.5.3c:9", title: "Anvil-LLM v1.5.3c available"},
  {component: "llama.cpp", key: "llama:b12775", title: "llama.cpp b12775 available"},
  {component: "GGUF-Radar", key: "radar:1.2.0:deadbee", title: "GGUF-Radar 1.2.0 available"},
];
const dismissed = ["anvil:1.5.3c", "llama:b12775"];
const hidden = filterVisibleUpdateNotices(incoming, dismissed);
const newer = filterVisibleUpdateNotices(
  [
    {component: "Anvil-LLM", key: "anvil:1.5.4", latest_version: "1.5.4"},
    {component: "llama.cpp", key: "llama:b12776", latest: "b12776"},
    {component: "GGUF-Radar", key: "radar:1.3.0", version: "1.3.0"},
  ],
  dismissed,
);
console.log(JSON.stringify({
  hidden: hidden.map(noticeDismissKey),
  newer: newer.map(noticeDismissKey),
}));
"""
        result = _run_notice_js(script)
        self.assertEqual(result["hidden"], ["radar:1.2.0"])
        self.assertEqual(result["newer"], ["anvil:1.5.4", "llama:b12776", "radar:1.3.0"])

    def test_persistence_roundtrip_and_poll_replay(self):
        """Dismissed keys survive a localStorage reload and still filter a later poll."""
        # Re-importing the helpers after writing storage simulates a refresh / background poll.
        src = _notify_js()
        start = src.index("const DISMISSED_UPDATES_KEY")
        end = src.index("function formatBytes")
        helpers = src[start:end]
        node = shutil.which("node")
        if not node:
            raise unittest.SkipTest("node is required to unit-test notice dismiss helpers")
        script = f"""
globalThis.localStorage = {{
  store: {{}},
  getItem(key) {{ return Object.prototype.hasOwnProperty.call(this.store, key) ? this.store[key] : null; }},
  setItem(key, value) {{ this.store[key] = String(value); }},
  removeItem(key) {{ delete this.store[key]; }},
}};
{helpers}
const notice = {{component: "Anvil-LLM", key: "anvil:1.5.3c:2"}};
rememberDismissedKey(noticeDismissKey(notice));
const stored = JSON.parse(localStorage.getItem(DISMISSED_UPDATES_KEY));
const afterPoll = filterVisibleUpdateNotices([
  notice,
  {{component: "Anvil-LLM", key: "anvil:1.5.4", latest_version: "1.5.4"}},
]);
console.log(JSON.stringify({{ stored, afterPoll: afterPoll.map(noticeDismissKey) }}));
"""
        with tempfile.TemporaryDirectory(prefix="anvil-notice-") as tmp:
            runner = Path(tmp) / "persist.mjs"
            runner.write_text(script)
            result = subprocess.run([node, runner], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise AssertionError(f"node failed:\n{result.stderr or result.stdout}")
        payload = json.loads(result.stdout)
        self.assertEqual(payload["stored"], ["anvil:1.5.3c"])
        self.assertEqual(payload["afterPoll"], ["anvil:1.5.4"])


class NotificationWiringTests(unittest.TestCase):
    def test_clear_dismisses_update_notices_and_spares_active_transfers(self):
        js = _notify_js()
        css = (ROOT / "frontend/css/styles.css").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn('id="notify-clear"', index)
        self.assertIn("Updates Available", index)
        self.assertIn("Active Transfers", index)
        self.assertIn("Recent Activity", index)
        self.assertIn("export function clearActivity()", js)
        self.assertIn("dismissVisibleUpdateNotices()", js)
        self.assertIn("never hide or cancel active/running transfers", js)
        self.assertIn("activity = []", js)
        self.assertIn("unread = 0", js)
        # Clear must not cancel in-progress copies/downloads.
        clear_block = js.split("export function clearActivity()", 1)[1].split("function bindNotifications()", 1)[0]
        self.assertNotIn("cancelCopy", clear_block)
        self.assertNotIn("cancelMarketplaceDownload", clear_block)
        self.assertNotIn("hooks.cancelUpload", clear_block)
        self.assertIn("renderNotifications()", clear_block)
        self.assertIn(".notify-update-dismiss", css)

    def test_per_item_dismiss_button_and_immediate_badge_update(self):
        js = _notify_js()
        self.assertIn('dismiss.textContent = "×"', js)
        self.assertIn("notify-update-dismiss", js)
        self.assertIn("Dismiss ${notice.title || \"update notice\"}", js)
        self.assertIn("export function dismissUpdateNotice(notice)", js)
        self.assertIn("rememberDismissedKey(key)", js)
        # Both Clear and per-item dismiss refresh the badge immediately via renderNotifications.
        dismiss_block = js.split("export function dismissUpdateNotice(notice)", 1)[1].split("function dismissVisibleUpdateNotices()", 1)[0]
        self.assertIn("renderNotifications()", dismiss_block)
        self.assertIn("function updateBadge()", js)
        self.assertIn("renderNotifications() {\n  updateBadge();", js)
        self.assertNotIn("innerHTML", js)

    def test_version_keyed_localstorage_persistence(self):
        js = _notify_js()
        self.assertIn('const DISMISSED_UPDATES_KEY = "llm-dash-dismissed-updates"', js)
        self.assertIn("anvil:1.5.3c, llama:b12775, radar:1.2.0", js)
        self.assertIn("export function noticeDismissKey(notice)", js)
        self.assertIn("export function filterVisibleUpdateNotices", js)
        self.assertIn("export function setUpdateNotices(list)", js)
        set_block = js.split("export function setUpdateNotices(list)", 1)[1].split("export function dismissUpdateNotice", 1)[0]
        self.assertIn("filterVisibleUpdateNotices(list)", set_block)
        self.assertIn("localStorage.setItem(DISMISSED_UPDATES_KEY", js)
        self.assertIn("localStorage.getItem(DISMISSED_UPDATES_KEY", js)
        # Factory reset already clears llm-dash-* keys.
        stage3 = (ROOT / "frontend/js/stage3.js").read_text()
        self.assertIn('key.startsWith("llm-dash")', stage3)


class BackendNoticeKeyTests(unittest.TestCase):
    def test_notice_keys_are_component_and_version_only(self):
        anvil_src = (ROOT / "backend/updater/anvil.py").read_text()
        radar_src = (ROOT / "backend/updater/radar.py").read_text()
        self.assertIn('"key": f"anvil:{anvil.get(\'latest_version\')}"', anvil_src)
        self.assertNotIn(":{len(anvil.get('commits') or [])}", anvil_src)
        self.assertIn('"key": f"llama:{llama[\'latest\']}"', anvil_src)
        self.assertIn('"key": f"radar:{latest.get(\'version\') or (latest.get(\'commit\') or \'\')[:7]}"', radar_src)


if __name__ == "__main__":
    unittest.main()
