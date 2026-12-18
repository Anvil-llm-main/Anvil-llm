import re
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
JS = ROOT / "frontend/js"
APP = (JS / "app.js").read_text()
TABS = (JS / "settings_tabs.js").read_text()
S3 = (JS / "stage3.js").read_text()
CSS = (ROOT / "frontend/css/styles.css").read_text()


def panel(name):
    m = re.search(r'data-settings-panel="%s"(.*?)(?=data-settings-panel=|</section>\s*</main>)' % name, INDEX, re.S)
    return m.group(1)


def card_ids(html):
    return re.findall(r'<article[^>]*\bid="([^"]+)"', html)


def test_version():
    assert f'__version__ = "{__version__}"' in (ROOT / "backend/__init__.py").read_text()
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text()
    assert f"v{__version__}" in INDEX and f'"v{__version__}"' in APP
    assert f"v{__version__}" in (ROOT / "frontend/licenses.html").read_text()
    assert "## v1.5.5" in (ROOT / "CHANGELOG.md").read_text()
    assert "## v1.5.4" in (ROOT / "CHANGELOG.md").read_text()


def test_general_advanced_split():
    # v1.6.0: Settings has more tabs; General and Advanced still exist.
    assert 'data-settings-tab="general"' in INDEX and 'data-settings-tab="advanced"' in INDEX
    assert card_ids(panel("general")) == ["license-card", "appearance-card", "supervision-card"]
    assert "backup-card" in card_ids(panel("advanced"))
    everywhere = []
    for name in ("general", "security", "updates", "servers", "engines", "plugins", "advanced"):
        everywhere += card_ids(panel(name))
    for cid in ["access-security-card", "updates-card", "web-interface-card", "unified-router-card", "inference-key-card",
                "status-key-card", "switching-card", "storage-card", "radar-card", "log-management-card",
                "tls-card", "danger-card", "engines-card", "plugins-card"]:
        assert cid in everywhere


def test_collapsible_and_deeplink():
    for cid in card_ids(panel("advanced")):
        assert re.search(r'<article[^>]*class="card[^"]*is-collapsed[^"]*"[^>]*id="%s"|<article[^>]*id="%s"[^>]*class="card[^"]*is-collapsed' % (cid, cid), INDEX)
    assert re.search(r'class="card[^"]*is-collapsed[^"]*"\s+id="updates-card"', INDEX)
    assert "openSettingsCard" in TABS and "settingsTabForCard" in TABS
    assert "anvil:open-settings-card" in TABS
    assert "openSettingsCard" in APP and "anvil:open-settings-card" in (JS / "notifications.js").read_text()


def test_github_token_ui_hidden_backend_intact():
    assert 'id="anvil-token"' not in INDEX
    assert '$("anvil-token")' in S3 and "anvil-token-save\")?." in S3
    updater = "".join(p.read_text() for p in (ROOT / "backend/updater").glob("*.py"))
    assert "github_token" in updater
    main = (ROOT / "backend/main.py").read_text() + updater
    assert "/token" in main


def test_cache_headers():
    from backend.main import app, needs_revalidation
    assert needs_revalidation("/js/app.js") and needs_revalidation("/css/styles.css") and needs_revalidation("/")
    assert not needs_revalidation("/assets/anvil-logo-1-mark.png")
    client = TestClient(app)
    for path in ("/js/app.js", "/css/styles.css", "/"):
        r = client.get(path)
        if r.status_code == 200:
            assert r.headers.get("cache-control") == "no-cache", path
    assert f'href="/css/styles.css?v={__version__}"' in INDEX
    assert f'<script type="module" src="/js/app.js?v={__version__}">' in INDEX


def test_led_pill():
    assert 'id="server-led-pill"' in INDEX and 'id="led-running-count"' in INDEX and 'id="led-stopped-count"' in INDEX
    assert INDEX.index('id="tier-badge"') < INDEX.index('id="server-led-pill"')
    assert "applyServerLeds(serverRuntimes, servers)" in APP
    assert "startRuntimeSync" in APP and "runtimeSyncTick" in APP
    assert "led-green" in CSS and "led-red" in CSS


def test_active_requests_accordion():
    assert 'class="inflight-accordion"' in INDEX
    assert 'id="inflight-toggle"' in INDEX and 'aria-expanded="false"' in INDEX
    assert 'id="throughput-active"' in INDEX and 'inflight-stat' not in INDEX
    strip_end = INDEX.index("</section>", INDEX.index('id="throughput-strip"'))
    assert strip_end < INDEX.index('class="inflight-accordion"') < INDEX.index('id="inflight-panel"')


def test_js_syntax_and_imports():
    files = sorted(JS.glob("*.js"))
    for f in files:
        subprocess.run(["node", "--check", str(f)], check=True)
    exports = {}
    for f in files:
        src = f.read_text()
        names = set(re.findall(r"export (?:async )?(?:function|const|let|class) (\w+)", src))
        for grp in re.findall(r"export \{([^}]*)\}", src):
            names |= {n.split(" as ")[-1].strip() for n in grp.split(",") if n.strip()}
        exports[f.name] = names
    for f in files:
        for grp, mod in re.findall(r'import \{([^}]*)\} from "\./([\w.]+)"', f.read_text()):
            for n in [x.split(" as ")[0].strip() for x in grp.split(",") if x.strip()]:
                assert n in exports[mod], f"{f.name}: {n} not exported by {mod}"


def test_engine_install_buttons():
    """Image / STT / TTS always expose a visible Install & Configure (or Configure) button."""
    stage4 = (JS / "stage4.js").read_text()
    for engine, title in (("image", "Image Generation"), ("stt", "Speech-to-Text"), ("tts", "Text-to-Speech")):
        assert f'data-engine-panel="{engine}"' in INDEX
        assert title in INDEX
        assert INDEX.count(f'data-addon-install="{engine}"') == 1
        panel = INDEX.split(f'data-engine-panel="{engine}"', 1)[1].split("</section>", 1)[0]
        assert f'data-addon-install="{engine}"' in panel
        assert "engine-head-actions" in panel
        assert "hidden" not in panel.split(f'data-addon-install="{engine}"')[0][-80:]
        assert "Install &amp; Configure" in panel
    assert ".btn-accent {" in CSS
    assert "background: var(--accent)" in CSS
    # The previous bug: .btn filled with --card-muted, same as .engine-panel.
    accent = CSS.split(".btn-accent {", 1)[1].split("}", 1)[0]
    assert "--accent" in accent
    assert "--card-muted" not in accent
    assert "btn.hidden = false" in stage4
    assert "removeAttribute(\"hidden\")" in stage4
    assert 'btn.textContent = label' in stage4
    assert '"Configure"' in stage4 and '"Install & Configure"' in stage4
    assert "ensureEngineInstallButtons" in stage4
    assert "ensureEngineInstallButtons" in APP
    assert "/api/engines/${engine}/install-configure" in stage4 or "/api/engines/" in stage4
    assert "bindAddons" in stage4
    assert 'data-addon-install="embeddings"' not in INDEX
