"""v1.3.6 telemetry header spacing and marketplace sources form alignment."""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]
COMMENT = "v1.3.5: telemetry header spacing and sources form alignment"


def _block_after_comment(css: str, comment: str, query: str | None = None) -> str:
    section = css.split(comment, 1)
    if len(section) < 2:
        raise AssertionError(f"missing comment {comment!r}")
    body = section[1]
    if query:
        parts = body.split(f"@media {query}")
        if len(parts) < 2:
            raise AssertionError(f"missing {query} after {comment}")
        body = parts[1]
    start = body.find("{")
    if start < 0:
        raise AssertionError("unopened block")
    depth = 0
    for i, ch in enumerate(body[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return body[start + 1 : i]
    raise AssertionError("unclosed block")


def _rule(block: str, selector: str) -> str:
    chunks = re.split(r"(?<=\})\s*", block)
    exact, grouped = [], []
    for chunk in chunks:
        if "{" not in chunk:
            continue
        sel, body = chunk.split("{", 1)
        # Drop a leading CSS comment so the first rule in a section still matches.
        if "*/" in sel:
            sel = sel.split("*/", 1)[1]
        names = [part.strip() for part in sel.split(",") if part.strip()]
        if names == [selector]:
            exact.append(body)
        elif selector in names:
            grouped.append(body)
    if exact:
        return exact[-1]
    if grouped:
        return grouped[-1]
    raise AssertionError(f"missing rule {selector!r}")


class TelemetryHeaderTests(unittest.TestCase):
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

    def test_telemetry_header_is_tight_and_tools_stay_on_one_row(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn(COMMENT, css)
        self.assertIn('class="card telemetry-card"', index)
        self.assertIn('class="telemetry-tools"', index)
        self.assertIn('id="telemetry-emulated-badge"', index)
        self.assertIn('id="telemetry-status"', index)
        self.assertIn('class="metrics"', index)

        section = css.split(COMMENT, 1)[1]
        head = _rule(section.split("@media")[0], ".telemetry-card .card-head")
        self.assertIn("margin-bottom: 14px", head)
        self.assertIn("flex-wrap: nowrap", head)

        tools = _rule(section.split("@media")[0], ".telemetry-card .telemetry-tools")
        self.assertIn("flex-wrap: nowrap", tools)
        self.assertIn("align-items: flex-end", tools)

        pills = _rule(section.split("@media")[0], ".telemetry-card .telemetry-tools .pill")
        self.assertIn("white-space: nowrap", pills)
        self.assertIn("flex: 0 0 auto", pills)

        metrics = _rule(section.split("@media")[0], ".telemetry-card .metrics")
        self.assertIn("align-content: start", metrics)
        self.assertIn("grid-template-rows: repeat(4, auto)", metrics)
        metric = _rule(section.split("@media")[0], ".telemetry-card .metric")
        self.assertIn("justify-content: flex-start", metric)

        desktop = _block_after_comment(css, COMMENT, "(min-width: 641px)")
        self.assertIn("flex-direction: row", _rule(desktop, ".telemetry-card .card-head"))
        self.assertIn("flex-wrap: nowrap", _rule(desktop, ".telemetry-card .telemetry-tools"))

        mobile = _block_after_comment(css, COMMENT, "(max-width: 640px)")
        self.assertIn("flex-wrap: wrap", _rule(mobile, ".telemetry-card .telemetry-tools"))
        self.assertIn("flex-direction: column", _rule(mobile, ".telemetry-card .card-head"))

    def test_sources_form_stacks_below_list_and_aligns_controls(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn(COMMENT, css)
        drawer = index.split('id="market-sources-drawer"')[1].split("</details>")[0]
        self.assertLess(drawer.find('id="market-sources-list"'), drawer.find('id="market-source-form"'))

        section = css.split(COMMENT, 1)[1]
        body = section.split(".market-sources-drawer .drawer-body")[1].split("}")[0]
        self.assertIn("display: flex", body)
        self.assertIn("flex-direction: column", body)
        self.assertIn("align-items: stretch", body)
        self.assertNotIn("1fr 1fr", body)

        # First standalone form rule (desktop), before the mobile override.
        form = section.split(".market-sources-drawer .market-source-form {")[1].split("}")[0]
        self.assertIn("align-items: flex-end", form)
        self.assertIn("flex-wrap: nowrap", form)

        controls = section.split('.market-sources-drawer .market-source-form input[type="text"]')[1]
        controls = controls.split("}")[0]
        self.assertIn("height: 38px", controls)
        self.assertIn("min-height: 38px", controls)
        self.assertIn(".market-sources-drawer .market-source-form .btn", section.split('.market-sources-drawer .market-source-form input[type="text"]')[0] + controls)

        url = section.split(".market-sources-drawer .market-source-form > .field-grow")[1].split("}")[0]
        self.assertIn("flex: 1 1 280px", url)

        mobile = _block_after_comment(css, COMMENT, "(max-width: 768px)")
        self.assertIn("flex-direction: column", _rule(mobile, ".market-sources-drawer .market-source-form"))



if __name__ == "__main__":
    unittest.main()
