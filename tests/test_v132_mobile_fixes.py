"""v1.3.6 mobile display fixes: notify badge, popover stacking, folders, marketplace."""

from __future__ import annotations

import unittest
from pathlib import Path
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]


class MobileDisplayFixTests(unittest.TestCase):
    def test_version_is_1_3_6(self):
        init = (ROOT / "backend/__init__.py").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        pyproject = (ROOT / "pyproject.toml").read_text()
        self.assertIn(f'__version__ = "{__version__}"', init)
        self.assertIn(f'version = "{__version__}"', pyproject)
        self.assertIn(f"v{__version__}", index)

    def test_notify_badge_hidden_is_not_overridden(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        js = (ROOT / "frontend/js/notifications.js").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn(".notify-badge[hidden]", css)
        self.assertIn("display: none !important", css)
        hidden_block = css.split(".notify-badge[hidden]")[1].split("}")[0]
        self.assertIn("display: none", hidden_block)
        self.assertIn("badge.hidden = true", js)
        self.assertIn('id="notify-badge" hidden', index)

    def test_notify_popover_escapes_topbar_stacking(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        js = (ROOT / "frontend/js/notifications.js").read_text()
        self.assertIn("function mountPopover()", js)
        self.assertIn("document.body.append(pop)", js)
        self.assertIn("#notify-wrap, #notify-popover", js)
        self.assertIn("z-index: 200", css)
        self.assertIn("@media (max-width: 768px)", css)
        mobile_rules = "".join(css.split("@media (max-width: 768px)")[1:])
        notify = mobile_rules.split(".notify-popover")[1].split("}")[0]
        self.assertIn("left: 12px", notify)
        self.assertIn("right: 12px", notify)
        self.assertIn("width: auto", notify)
        self.assertIn("max-width: none", notify)

    def test_status_pills_and_folder_cards_on_mobile(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        badge = css.split(".status-badge {")[1].split("}")[0]
        self.assertIn("display: inline-flex", badge)
        self.assertIn("align-items: center", badge)
        self.assertIn("white-space: nowrap", badge)
        self.assertIn("folder-table-wrap", index)
        self.assertIn("folder-table", index)
        self.assertIn('dataset.label = "Path"', app)
        self.assertIn('dataset.label = "Status"', app)
        self.assertIn('dataset.label = "Actions"', app)
        self.assertIn(".folder-table thead", css)
        self.assertIn("-webkit-overflow-scrolling: touch", css)

    def test_marketplace_toolbar_stacks_full_width_on_mobile(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        blocks = css.split("@media (max-width: 768px)")
        market_blocks = [block for block in blocks if ".market-toolbar" in block and "flex-direction: column" in block]
        self.assertTrue(market_blocks, "expected a 768px market-toolbar column rule")
        block = market_blocks[0]
        self.assertIn("flex-direction: column", block)
        self.assertIn("align-items: stretch", block)
        self.assertIn("gap: 12px", block)
        self.assertIn("width: 100%", block)
        self.assertIn("flex: 0 0 auto", block)

    def test_marketplace_toolbar_aligns_controls_on_desktop(self):
        index = (ROOT / "frontend/index.html").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        self.assertIn('class="market-toolbar-fields"', index)
        form = index.split('id="market-search-form"')[1].split("</form>")[0]
        self.assertLess(form.find("market-toolbar-fields"), form.find('id="market-chips"'))
        self.assertIn('id="market-chips"', form.split("market-toolbar-fields")[1])
        self.assertIn(".market-toolbar-fields", css)
        fields = css.split(".market-toolbar-fields")[1].split("}")[0]
        self.assertIn("align-items: flex-end", fields)
        marker = ".market-toolbar input[type=\"search\"]"
        self.assertIn(marker, css)
        block = css.split(marker)[1]
        block = block.split("::-webkit")[0]
        self.assertIn("height: 38px", block)
        self.assertIn("border-radius: var(--radius-sm)", block)
        self.assertIn(".market-toolbar select", css)

    def test_standalone_ports_do_not_use_leading_colon(self):
        app = (ROOT / "frontend/js/app.js").read_text()
        self.assertIn("return `${server.name} (Port ${server.port})`;", app)
        self.assertIn("port.textContent = `Port ${server.port}`;", app)
        self.assertIn("portTag.textContent = `(Port ${server.port})`;", app)
        self.assertNotIn("(:${server.port})", app)
        self.assertNotIn("`:${server.port}`", app)




if __name__ == "__main__":
    unittest.main()
