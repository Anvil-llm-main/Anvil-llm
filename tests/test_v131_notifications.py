"""v1.3.6 top-bar notifications bell, popover, and download activity hooks."""

from __future__ import annotations

import unittest
from pathlib import Path
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]


class NotificationUxTests(unittest.TestCase):
    def test_version_strings_are_1_3_6(self):
        init = (ROOT / "backend/__init__.py").read_text()
        pyproject = (ROOT / "pyproject.toml").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        self.assertIn(f'__version__ = "{__version__}"', init)
        self.assertIn(f'version = "{__version__}"', pyproject)
        self.assertIn(f"v{__version__}", index)
        self.assertIn(f'"v{__version__}"', app)

    def test_bell_and_popover_markup(self):
        index = (ROOT / "frontend/index.html").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        js = (ROOT / "frontend/js/notifications.js").read_text()
        self.assertIn('id="notify-btn"', index)
        self.assertIn('aria-label="Notifications"', index)
        self.assertIn('aria-expanded="false"', index)
        self.assertIn('aria-controls="notify-popover"', index)
        self.assertIn('id="notify-popover"', index)
        self.assertIn('id="notify-badge"', index)
        self.assertIn('id="notify-clear"', index)
        self.assertIn("Active Transfers", index)
        self.assertIn("Recent Activity", index)
        self.assertIn("notify-btn", index.split('id="notify-wrap"')[1].split('aria-label="User"')[0])
        self.assertIn('class="avatar notify-btn"', index)
        self.assertIn(".notify-popover", css)
        self.assertIn(".notify-badge", css)
        self.assertIn("notify-pulse", css)
        self.assertIn(".notify-btn:hover", css)
        self.assertIn("[data-theme=\"high-contrast\"] .notify-badge", css)
        self.assertIn("aria-expanded", js)
        self.assertIn("closeNotifications", js)
        self.assertIn("No recent notifications", js)
        self.assertIn("textContent", js)
        self.assertNotIn("innerHTML", js)

    def test_hooks_toast_uploads_and_download_endpoints(self):
        app = (ROOT / "frontend/js/app.js").read_text()
        market = (ROOT / "frontend/js/marketplace.js").read_text()
        js = (ROOT / "frontend/js/notifications.js").read_text()
        self.assertIn("pushNotification({ title, detail: extra, kind: resolved })", app)
        self.assertIn("initNotifications", app)
        self.assertIn("closeNotifications", app)
        self.assertIn("refreshNotifications()", app)
        self.assertIn("cancelActiveUpload", app)
        self.assertIn("getUploadJob", app)
        self.assertIn("/api/marketplace/downloads", market)
        self.assertIn('method: "DELETE"', market)
        self.assertIn("cancelMarketplaceDownload", js)
        self.assertIn("beginDownloadPoll", js)
        self.assertIn("setDownloadPollKeepAlive", js)
        self.assertIn("getActiveDownloads", js)
        self.assertIn("getActiveCopies", js)
        self.assertIn("beginCopyPoll", js)
        self.assertIn("cancelCopy", js)
        self.assertIn("Copying to local disk", js)
        self.assertIn("encodeURIComponent(id)", market)
        self.assertIn("Copy to Local", (ROOT / "frontend/index.html").read_text())
        self.assertIn('id="copy-local-modal"', (ROOT / "frontend/index.html").read_text())


if __name__ == "__main__":
    unittest.main()
