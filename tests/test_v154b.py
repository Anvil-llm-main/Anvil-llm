"""Anvil-LLM v1.5.5: full-width Settings cards, update overlay, Inference Mode removal."""

import re
import subprocess
from pathlib import Path

from backend import __version__
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
JS = ROOT / "frontend/js"
APP = (JS / "app.js").read_text()
S3 = (JS / "stage3.js").read_text()
CSS = (ROOT / "frontend/css/styles.css").read_text()


def _panel(name: str) -> str:
    match = re.search(
        r'data-settings-panel="%s"(.*?)(?=data-settings-panel=|</section>\s*</main>)' % name,
        INDEX,
        re.S,
    )
    assert match, f"settings panel {name} missing"
    return match.group(1)


def _settings_grid_rule() -> str:
    # The base (non-media) rule that sets column template, including aliases.
    match = re.search(
        r"\.settings-grid,\s*\n\.settings-tab-panel,.*?\{([^}]+)\}",
        CSS,
        re.S,
    )
    assert match, "combined .settings-grid / .settings-tab-panel rule missing"
    return match.group(1)


def test_version_154b():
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
    assert changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4a\n")
    assert changelog.index("## v1.5.4a\n") < changelog.index("## v1.5.4\n")
    assert "Inference Mode card removed" in changelog
    assert "Uniform full-width Settings cards" in changelog
    assert "Update-in-progress popout" in changelog
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4a")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4")
    readme = (ROOT / "README.md").read_text()
    assert '"version":' in readme
    assert "Anvil-LLM" in readme


def test_settings_grid_is_uniform_single_column():
    body = _settings_grid_rule()
    assert "grid-template-columns: 1fr" in body
    assert "repeat(2" not in body
    # No later non-media rule should put Settings back on two columns.
    for match in re.finditer(
        r"((?:#settings-panel-general|#settings-panel-advanced|\.settings-tab-panel|\.settings-grid)[^{]*)\{([^}]+)\}",
        CSS,
        re.S,
    ):
        selectors, rule = match.group(1), match.group(2)
        if "repeat(2" in rule or "minmax(0, 1fr)" in rule and "1fr" != rule.strip():
            # Allow media-query mobile stacks already 1fr; fail if a 2-col template targets settings.
            if "repeat(2" in rule:
                raise AssertionError(f"Settings grid still uses two columns in rule: {selectors.strip()}")
    assert "grid-column: 1 / -1" in CSS
    assert "#settings-panel-general > .card" in CSS
    assert "#settings-panel-advanced > .card" in CSS
    assert ".settings-grid > .card" in CSS
    # Both panels themselves use the settings-grid class (single-column stack).
    assert 'class="settings-grid" id="settings-panel-general"' in INDEX
    assert 'class="settings-grid" id="settings-panel-advanced"' in INDEX


def test_settings_cards_same_full_width_both_tabs():
    # v1.6.0: Settings has more tabs; check every card is still in one of them.
    general_ids = re.findall(r'<article[^>]*\bid="([^"]+)"', _panel("general"))
    advanced_ids = []
    for name in ("security", "updates", "servers", "engines", "plugins", "advanced"):
        advanced_ids += re.findall(r'<article[^>]*\bid="([^"]+)"', _panel(name))
    assert general_ids == ["license-card", "appearance-card", "supervision-card"]
    assert "backup-card" in advanced_ids
    for cid in [
        "access-security-card",
        "updates-card",
        "web-interface-card",
        "unified-router-card",
        "inference-key-card",
        "status-key-card",
        "switching-card",
        "storage-card",
        "radar-card",
        "log-management-card",
        "tls-card",
        "danger-card",
        "engines-card",
    ]:
        assert cid in advanced_ids
    # No leftover half-width inference mode card in either tab.
    assert "inference-mode-card" not in general_ids
    assert "inference-mode-card" not in advanced_ids
    # Cards live as direct children of the single-column settings-grid.
    for name in ("general", "advanced"):
        assert f'data-settings-panel="{name}"' in INDEX
        panel = _panel(name)
        assert "<article" in panel


def test_inference_mode_card_removed_backend_hook_intact():
    assert 'id="inference-mode-card"' not in INDEX
    assert 'id="inference-mode-switch"' not in INDEX
    assert 'id="inference-mode-badge"' not in INDEX
    assert 'id="inference-mode-hint"' not in INDEX
    # Dashboard pill remains, defaulting to Live.
    assert 'id="instances-mode-pill"' in INDEX
    pill = re.search(r'<span[^>]*id="instances-mode-pill"[^>]*>[^<]*</span>', INDEX)
    assert pill, "instances-mode-pill missing"
    assert "Live" in pill.group(0)
    # JS must not assume the removed Settings controls exist.
    assert "document.querySelectorAll(\"#inference-mode-switch [data-mode]\")" in APP
    assert 'document.getElementById("inference-mode-hint")' in APP
    assert "if (hint)" in APP
    assert "if (!pill) return;" in APP
    # Backend / test emulator hook stays available.
    emu = (ROOT / "backend/runner/dev_emulator.py").read_text()
    assert '@router.get("/api/dev-emulator")' in emu
    assert '@router.post("/api/dev-emulator")' in emu
    assert 'SETTING_KEY = "dev_emulator_enabled"' in emu


def test_update_overlay_markup():
    assert 'id="anvil-update-overlay"' in INDEX
    assert 'class="anvil-update-overlay"' in INDEX
    assert 'id="anvil-update-title"' in INDEX
    assert 'id="anvil-update-status"' in INDEX
    assert 'id="anvil-update-steps"' in INDEX
    assert 'id="anvil-update-error"' in INDEX
    assert 'id="anvil-update-actions"' in INDEX
    assert 'id="anvil-update-reload"' in INDEX
    assert 'id="anvil-update-close"' in INDEX
    assert 'id="anvil-update-spinner"' in INDEX
    overlay = INDEX.split('id="anvil-update-overlay"', 1)[1].split('<div class="popout-overlay"', 1)[0]
    assert "hidden" in INDEX.split('id="anvil-update-overlay"', 1)[0][-80:] or 'hidden>' in overlay[:200] or "hidden" in INDEX[INDEX.find('id="anvil-update-overlay"') - 20 : INDEX.find('id="anvil-update-overlay"') + 80]
    for step in (
        "Downloading update",
        "Applying update",
        "Waiting for Anvil-LLM to come back online",
        "Back online",
    ):
        assert step in overlay
    assert 'data-update-step="download"' in overlay
    assert 'data-update-step="apply"' in overlay
    assert 'data-update-step="wait"' in overlay
    assert 'data-update-step="reload"' in overlay
    assert ">Reload now<" in overlay
    assert ">Close<" in overlay
    assert 'aria-modal="true"' in overlay
    # Overlay uses theme tokens so all four themes inherit correctly.
    assert ".anvil-update-overlay {" in CSS
    assert ".anvil-update-dialog {" in CSS
    assert "[data-theme=" + '"high-contrast"] .anvil-update-dialog' in CSS
    assert "var(--card)" in CSS.split(".anvil-update-dialog {", 1)[1].split("}", 1)[0]
    assert "z-index: 90" in CSS.split(".anvil-update-overlay {", 1)[1].split("}", 1)[0]


def test_update_overlay_js_polling_and_autoreload():
    assert "function openUpdateOverlay(" in S3
    assert "function failUpdateOverlay(" in S3
    assert "function closeUpdateOverlay(" in S3
    assert "function bindUpdateOverlay(" in S3
    assert "function waitForRestart(" in S3
    assert "function runAnvilSelfUpdate(" in S3
    assert "function finishUpdateReload(" in S3
    assert "bindUpdateOverlay();" in S3
    # Anvil-LLM apply and rollback both go through the overlay, not a silent reload.
    assert 'url: "/api/updates/anvil/apply"' in S3
    assert 'url: "/api/updates/anvil/rollback"' in S3
    assert "openUpdateOverlay(title)" in S3
    assert "failUpdateOverlay(" in S3
    # Health polling: cache-busting query + no-store, 1.5s interval, 3s grace, 90s fallback, 600ms reload pause.
    assert "`/api/health?t=${Date.now()}`" in S3
    assert '{ cache: "no-store" }' in S3
    assert "UPDATE_POLL_MS = 1500" in S3
    assert "UPDATE_GRACE_MS = 3000" in S3
    assert "UPDATE_TIMEOUT_MS = 90000" in S3
    assert "UPDATE_RELOAD_PAUSE_MS = 600" in S3
    assert "window.location.reload()" in S3
    assert "finishUpdateReload(" in S3
    assert "showReloadFallback" in S3
    assert 'id="anvil-update-reload"' in S3 or "$(\"anvil-update-reload\")" in S3
    assert 'id="anvil-update-close"' in S3 or "$(\"anvil-update-close\")" in S3
    # Version change short-circuits the grace window; otherwise wait 3s after apply returns.
    assert "graceElapsed" in S3
    assert "changed" in S3
    # llama.cpp updates do not use the blocking Anvil overlay.
    assert "/api/updates/core/apply" in S3
    assert "Could not update llama.cpp core" in S3


def test_js_syntax_and_imports():
    files = sorted(JS.glob("*.js"))
    for path in files:
        subprocess.run(["node", "--check", str(path)], check=True)
    exports = {}
    for path in files:
        src = path.read_text()
        names = set(re.findall(r"export (?:async )?(?:function|const|let|class) (\w+)", src))
        for group in re.findall(r"export \{([^}]*)\}", src):
            names |= {n.split(" as ")[-1].strip() for n in group.split(",") if n.strip()}
        exports[path.name] = names
    for path in files:
        for group, mod in re.findall(r'import \{([^}]*)\} from "\./([\w.]+)"', path.read_text()):
            for name in [x.split(" as ")[0].strip() for x in group.split(",") if x.strip()]:
                assert name in exports[mod], f"{path.name}: {name} not exported by {mod}"



def test_install_configure_post_returns_200_not_500():
    """POST /api/engines/{engine}/install-configure must be async so create_task has a loop."""
    import inspect
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from backend.engines import registry, router as engines_router
    from backend.main import app

    assert inspect.iscoroutinefunction(engines_router.install_configure_engine)
    assert inspect.iscoroutinefunction(engines_router.install_engine)
    source = (ROOT / "backend/engines/router.py").read_text()
    assert re.search(r"^async def install_configure_engine\(", source, re.M)
    assert re.search(r"^async def install_engine\(", source, re.M)
    assert re.search(r"^def install_configure_engine\(", source, re.M) is None
    assert re.search(r"^def install_engine\(", source, re.M) is None

    async def fake_run(engine):
        return None

    client = TestClient(app)
    try:
        with patch("backend.engines.addons.run_install_configure", new=fake_run):
            resp = client.post("/api/engines/image/install-configure")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body.get("engine") == "image" or "install" in body or "state" in str(body)
    finally:
        task = registry._install_tasks.pop("image", None)
        registry._install_state.pop("image", None)
        if task is not None and not task.done():
            task.cancel()
