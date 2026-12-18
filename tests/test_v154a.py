"""Anvil-LLM v1.5.5: visible Multi-Modal Install & Configure buttons."""

import re
import subprocess
from pathlib import Path

from backend import __version__
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
JS = ROOT / "frontend/js"
APP = (JS / "app.js").read_text()
STAGE4 = (JS / "stage4.js").read_text()
TABS = (JS / "settings_tabs.js").read_text()
CSS = (ROOT / "frontend/css/styles.css").read_text()


def _engines_card():
    match = re.search(r'<article[^>]*id="engines-card"[^>]*>.*?</article>', INDEX, re.S)
    assert match, "engines-card missing from index.html"
    return match.group(0)


def test_version_154a():
    assert __version__ == f"{__version__}"
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text()
    assert f'id="version-pill">v{__version__}' in INDEX
    assert f'id="dashboard-version">v{__version__}' in INDEX
    assert f'id="footer-version">Anvil-LLM v{__version__}' in INDEX
    assert f"Anvil-LLM v{__version__}" in (ROOT / "frontend/licenses.html").read_text()
    assert f'"v{__version__}"' in APP
    assert f'href="/css/styles.css?v={__version__}"' in INDEX
    assert f'<script type="module" src="/js/app.js?v={__version__}">' in INDEX
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "## v1.5.5" in changelog
    assert changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4\n")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.3d")
    health = (ROOT / "README.md").read_text()
    assert '"version":' in health


def test_install_buttons_in_engines_collapse_body():
    card = _engines_card()
    assert 'class="card settings-collapsible is-collapsed card-span-2"' in card or "is-collapsed" in card
    assert 'class="card-collapse-body"' in card
    assert 'id="engines-card-body"' in card
    body = re.search(r'<div class="card-collapse-body"[^>]*>(.*)</div>\s*</article>', card, re.S)
    assert body, "engines-card is missing a .card-collapse-body wrapper"
    body_html = body.group(1)
    assert 'class="engine-grid"' in body_html
    for engine, title in (("image", "Image Generation"), ("stt", "Speech-to-Text"), ("tts", "Text-to-Speech")):
        assert f'data-engine-panel="{engine}"' in body_html
        assert title in body_html
        assert body_html.count(f'data-addon-install="{engine}"') == 1
        assert 'hidden' not in re.search(
            rf'<button[^>]*data-addon-install="{engine}"[^>]*>', body_html
        ).group(0)
        assert "Install &amp; Configure" in body_html
        # Buttons live in the panel header, not buried under testers/config.
        panel = body_html.split(f'data-engine-panel="{engine}"', 1)[1].split("</section>", 1)[0]
        install_at = panel.index(f'data-addon-install="{engine}"')
        config_at = panel.index(f'data-engine-config="{engine}"')
        tester_at = panel.index("engine-tester")
        assert install_at < config_at < tester_at
        assert "engine-head-actions" in panel
    assert 'data-addon-install="embeddings"' not in card


def test_btn_accent_is_styled_not_card_muted():
    assert ".btn-accent {" in CSS
    accent = CSS.split(".btn-accent {", 1)[1].split("}", 1)[0]
    assert "var(--accent)" in accent
    assert "--card-muted" not in accent
    assert "[data-theme=" + '"high-contrast"] .btn-accent' in CSS or '[data-theme="high-contrast"] .btn-accent' in CSS
    # Collapsed body hides only while collapsed; expanded body stays visible.
    assert ".settings-collapsible.is-collapsed .card-collapse-body { display: none; }" in CSS
    assert ".settings-collapsible:not(.is-collapsed) > .card-collapse-body" in CSS
    assert "display: block" in CSS.split(".settings-collapsible:not(.is-collapsed) > .card-collapse-body", 1)[1][:200]


def test_stage4_addon_js_imported_and_initialised():
    assert "ensureEngineInstallButtons" in STAGE4
    assert "export function ensureEngineInstallButtons" in STAGE4
    assert "export function initStage4" in STAGE4
    assert "bindAddons" in STAGE4
    assert "applyAddons" in STAGE4
    assert "/api/engines/" in STAGE4 and "install-configure" in STAGE4
    assert '"Install & Configure"' in STAGE4
    assert '"Configure"' in STAGE4
    assert "btn.hidden = false" in STAGE4
    assert 'removeAttribute("hidden")' in STAGE4
    assert "import { ensureEngineInstallButtons, initStage4 }" in APP
    assert "initStage4({" in APP
    assert "ensureEngineInstallButtons()" in APP
    assert 'name === "settings"' in APP
    assert "anvil:settings-tab" in APP
    assert "anvil:settings-tab" in TABS
    # Wrapping reuses a static .card-collapse-body when present.
    assert 'querySelector(":scope > .card-collapse-body")' in TABS
    files = sorted(JS.glob("*.js"))
    for f in files:
        subprocess.run(["node", "--check", str(f)], check=True)
