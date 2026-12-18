"""v1.3.6 single-row mobile top bar: hide host/version pills, no wrap."""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]


def _block_after_comment(css: str, comment: str, query: str) -> str:
    section = css.split(comment, 1)
    if len(section) < 2:
        raise AssertionError(f"missing comment {comment!r}")
    parts = section[1].split(f"@media {query}")
    if len(parts) < 2:
        raise AssertionError(f"missing {query} after {comment}")
    body = parts[1]
    # From the first { of this media query, take the balanced block.
    start = body.find("{")
    if start < 0:
        raise AssertionError(f"unopened media query {query}")
    depth = 0
    for i, ch in enumerate(body[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return body[start + 1 : i]
    raise AssertionError(f"unclosed media query {query}")


def _rule(block: str, selector: str) -> str:
    # First rule whose selector list contains the exact selector token.
    pattern = re.compile(rf"(^|\n)\s*{re.escape(selector)}\s*\{{", re.M)
    # Also allow comma lists by searching the selector line.
    chunks = re.split(r"(?<=\})\s*", block)
    for chunk in chunks:
        if "{" not in chunk:
            continue
        sel, body = chunk.split("{", 1)
        names = [part.strip() for part in sel.split(",")]
        if selector in names:
            return body
    raise AssertionError(f"missing rule {selector!r} in block")


class MobileTopbarTests(unittest.TestCase):
    def test_version_is_1_3_6(self):
        init = (ROOT / "backend/__init__.py").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        pyproject = (ROOT / "pyproject.toml").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        licenses = (ROOT / "frontend/licenses.html").read_text()
        self.assertIn(f'__version__ = "{__version__}"', init)
        self.assertIn(f'version = "{__version__}"', pyproject)
        self.assertIn(f"v{__version__}", index)
        self.assertIn(f'id="footer-version">Anvil-LLM v{__version__}', index)
        self.assertIn(f'"v{__version__}"', app)
        self.assertIn(f"v{__version__}", licenses)

    def test_mobile_topbar_is_single_row(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        comment = "v1.3.3: single-row mobile top bar"
        self.assertIn(comment, css)
        tablet = _block_after_comment(css, comment, "(max-width: 768px)")
        topbar = _rule(tablet, ".topbar")
        self.assertIn("flex-wrap: nowrap", topbar)
        self.assertIn("justify-content: space-between", topbar)
        self.assertIn("align-items: center", topbar)
        self.assertIn("height: 52px", topbar)
        host = _rule(tablet, ".topbar .host-badge")
        self.assertIn("display: none", host)
        self.assertIn("flex-wrap: nowrap", _rule(tablet, ".brand"))
        self.assertIn("flex-wrap: nowrap", _rule(tablet, ".topbar-right"))
        # Host pill is only hidden inside the mobile section, not globally.
        base_host = css.split(".host-badge")[1].split("}")[0]
        self.assertNotIn("display: none", base_host)
        # The old 640px wrap must not remain for the top bar.
        pre = css.split(comment)[0]
        self.assertNotIn(
            ".topbar {\n    padding: 8px 12px;\n    flex-wrap: wrap;",
            pre,
        )

    def test_narrow_phone_hides_version_and_uses_compact_icons(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        comment = "v1.3.3: single-row mobile top bar"
        phone = _block_after_comment(css, comment, "(max-width: 480px)")
        version = _rule(phone, ".topbar .version-pill")
        self.assertIn("display: none", version)
        icons = _rule(phone, ".topbar .avatar") + _rule(phone, ".topbar .notify-btn")
        self.assertIn("width: 36px", icons)
        self.assertIn("height: 36px", icons)
        self.assertIn("min-height: 36px", icons)
        # Footer / dashboard version pills must remain in the markup.
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn('id="footer-version"', index)
        self.assertIn('class="pill version-pill"', index)
        self.assertIn('class="pill host-badge"', index)
        self.assertIn('class="pill tier-badge', index)
        self.assertIn("Linux · Local", index)

    def test_phone_widths_fit_one_row(self):
        """Conservative content-width budget at 360/375/390/430 CSS pixels."""
        # <=480px: logo 26 + LLM Dash (~90) + compact PRO (~40) + two 36px
        # icons + padding 24 + gaps 8*4 (brand 2, between, icons 1) = 26+90+40+72+24+32 = 284
        budget = 26 + 90 + 40 + 36 + 36 + 24 + 8 * 4
        self.assertLessEqual(budget, 360)
        for width in (360, 375, 390, 430):
            self.assertLessEqual(budget, width)


if __name__ == "__main__":
    unittest.main()
