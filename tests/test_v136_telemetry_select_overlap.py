"""v1.3.6: GPU select must not overflow into the EMULATED / LIVE pills."""

from __future__ import annotations

import unittest
from pathlib import Path
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]
COMMENT = "v1.3.6: prevent GPU select from overflowing into EMULATED/LIVE"


class TelemetrySelectOverlapTests(unittest.TestCase):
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

    def test_gpu_select_is_constrained_and_pills_do_not_shrink(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn(COMMENT, css)
        self.assertIn('class="telemetry-tool-pills"', index)
        self.assertIn('id="telemetry-gpu"', index)
        self.assertIn('id="telemetry-emulated-badge"', index)
        self.assertIn('id="telemetry-status"', index)
        # Pills stay after the GPU field, grouped so they cannot sit under an overflowing select.
        tools = index.split('class="telemetry-tools"')[1].split("</header>")[0]
        self.assertLess(tools.find('id="telemetry-gpu-field"'), tools.find("telemetry-tool-pills"))
        self.assertLess(tools.find("telemetry-tool-pills"), tools.find("telemetry-emulated"))

        section = css.split(COMMENT, 1)[1]
        select = section.split(".telemetry-card .telemetry-tools #telemetry-gpu {")[1].split("}")[0]
        self.assertIn("width: 100%", select)
        self.assertIn("max-width: 100%", select)
        self.assertIn("min-width: 0", select)
        self.assertIn("box-sizing: border-box", select)
        self.assertNotIn("min-width: 180px", select)
        self.assertNotIn("width: auto", select)

        wrapper = section.split(".telemetry-card .telemetry-tools .select-with-badge")[1].split("}")[0]
        self.assertIn("width: 100%", wrapper)
        self.assertIn("max-width: 100%", wrapper)
        self.assertIn("min-width: 0", wrapper)
        self.assertIn("display: block", wrapper)

        pills = section.split(".telemetry-tool-pills {")[1].split("}")[0]
        self.assertIn("flex-shrink: 0", section.split(".telemetry-tool-pills .pill")[1].split("}")[0] + section.split(".telemetry-card .telemetry-tools .pill")[1].split("}")[0])
        self.assertIn("gap: 8px", pills)
        self.assertIn("align-items: center", pills)

        hidden = section.split("#telemetry-gpu-field[hidden]")[1].split("}")[0]
        self.assertIn("display: none !important", hidden)

        head = section.split(".telemetry-card .card-head {")[1].split("}")[0]
        self.assertIn("flex-wrap: wrap", head)

        # The later v1.3.6 block must win over the 180px min-width and v1.3.5 width:auto.
        self.assertGreater(css.rfind(COMMENT), css.rfind("#telemetry-gpu,\n.library-search input"))
        self.assertGreater(css.rfind(".telemetry-card .telemetry-tools #telemetry-gpu"), css.rfind("min-width: 180px"))


if __name__ == "__main__":
    unittest.main()
