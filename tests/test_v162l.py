"""v1.6.2l: MCP tools panel Edit / Reconnect / Remove buttons are not swallowed by the plugin card."""

from __future__ import annotations

from pathlib import Path

import backend

ROOT = Path(__file__).resolve().parents[1]


def test_version_162l():
    assert backend.__version__ == "1.6.2l"
    assert 'version = "1.6.2l"' in (ROOT / "pyproject.toml").read_text()
    assert "## v1.6.2l" in (ROOT / "CHANGELOG.md").read_text()
    html = (ROOT / "frontend" / "index.html").read_text()
    assert "app.js?v=1.6.2l" in html and "styles.css?v=1.6.2l" in html
    assert '"version": "1.6.2l"' in (ROOT / "README.md").read_text()
    assert '"version": "1.6.2l"' in (ROOT / "backend" / "builtin_plugins" / "mcp" / "backend.py").read_text()


def test_plugin_panel_clicks_not_handled_by_card():
    js = (ROOT / "frontend" / "js" / "plugins.js").read_text()
    handler = js.split("async function onInstalledClick(event) {", 1)[1].split("\n}\n", 1)[0]
    guard = 'if (btn.closest(".plugin-panel")) return;'
    assert guard in handler
    # The guard runs before the card looks up the plugin and opens / replaces the extra box.
    assert handler.index(guard) < handler.index('btn.closest("[data-plugin]")')
    assert handler.index(guard) < handler.index('box.textContent = "Loading…"')
    # Defence: the "Loading…" fallthrough only runs for the card's own box buttons.
    known = 'if (!["settings", "panel", "logs", "requirements"].includes(act)) return;'
    assert known in handler
    assert handler.index(known) < handler.index('box.textContent = "Loading…"')
    # showPanel still wraps plugin UI in .plugin-panel.
    assert "wrap.className = `plugin-${p.id} plugin-panel`;" in js
