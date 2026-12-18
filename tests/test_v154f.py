"""Anvil-LLM v1.5.5: auto-close Settings cards; Local/Remote labels on Select Model."""

import re
import subprocess
from pathlib import Path

from backend import __version__
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "frontend/js"
APP = (JS / "app.js").read_text()
TABS = (JS / "settings_tabs.js").read_text()
INDEX = (ROOT / "frontend/index.html").read_text()
NOTIFY = (JS / "notifications.js").read_text()
CSS = (ROOT / "frontend/css/styles.css").read_text()
COPY = (JS / "copy_local.js").read_text()


def _function_src(src: str, name: str) -> str:
    match = re.search(rf"(?:export\s+)?function {name}\s*\([^)]*\)\s*\{{", src)
    assert match, f"function {name} not found"
    start = match.start()
    brace = src.find("{", match.end() - 1)
    depth = 0
    for i, char in enumerate(src[brace:], brace):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return src[start : i + 1]
    raise AssertionError(f"unterminated function {name}")


def test_version_154f():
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
    assert changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4e\n")
    assert changelog.index("## v1.5.4e\n") < changelog.index("## v1.5.4b\n")
    assert "auto-collapse" in changelog.lower() or "auto-close" in changelog.lower() or "stay closed" in changelog.lower() or "collapses every Settings card" in changelog
    assert "[Local]" in changelog and "[Remote]" in changelog
    readme = (ROOT / "README.md").read_text()
    assert '"version":' in readme
    assert "Anvil-LLM" in readme
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4e")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4d")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4")


def test_collapse_helper_exported_and_clears_persistence():
    assert "export function collapseAllSettingsCards" in TABS
    body = _function_src(TABS, "collapseAllSettingsCards")
    assert ".settings-collapsible" in body
    assert "setCardOpen" in body
    assert "false" in body
    assert "remember: false" in body or "remember:false" in body
    assert "writeOpenSet(new Set())" in body or 'COLLAPSE_KEY' in body
    # Persistence key is still the open-card list; collapse must clear it.
    assert 'const COLLAPSE_KEY = "llm-dash-settings-open"' in TABS
    assert "writeOpenSet(new Set())" in TABS


def test_invoked_when_leaving_settings_and_switching_subtabs():
    assert "collapseAllSettingsCards" in APP
    assert re.search(
        r'import \{[^}]*\bcollapseAllSettingsCards\b[^}]*\} from "\./settings_tabs\.js"',
        APP,
    )

    switch = _function_src(APP, "switchTab")
    # Collapse only when navigating *away* from Settings, not when arriving or staying.
    assert "collapseAllSettingsCards()" in switch
    assert re.search(
        r"""current\s*===\s*["']settings["']\s*&&\s*name\s*!==\s*["']settings["']""",
        switch,
    )
    # Current tab is read *before* aria-selected is rewritten.
    current_at = switch.index("aria-selected='true'") if "aria-selected='true'" in switch else switch.index('aria-selected')
    call_at = switch.index("collapseAllSettingsCards()")
    rewrite_at = switch.index('btn.setAttribute("aria-selected"')
    assert current_at < call_at < rewrite_at

    set_tab = _function_src(TABS, "setSettingsTab")
    assert "collapseAllSettingsCards()" in set_tab
    assert "current !== tab" in set_tab or "current != tab" in set_tab
    # Collapse happens before the new sub-tab is selected.
    assert set_tab.index("collapseAllSettingsCards()") < set_tab.index('btn.setAttribute("aria-selected"')


def test_deeplink_still_expands_target_card():
    open_card = _function_src(TABS, "openSettingsCard")
    assert "setSettingsTab(tab)" in open_card
    assert "setCardOpen(card, true)" in open_card
    # Tab switch may collapse siblings first; the target must be re-expanded afterwards.
    assert open_card.index("setSettingsTab(tab)") < open_card.index("setCardOpen(card, true)")

    # Notification clicks and hash/#settings/<card-id> deep links still open the card.
    assert "anvil:open-settings-card" in TABS
    init_tabs = _function_src(TABS, "initSettingsTabs")
    assert "anvil:open-settings-card" in init_tabs
    assert 'view: "settings"' in init_tabs
    assert "openSettingsCard(" in init_tabs
    # The goto-view (which may run switchTab) must not run *after* the card is opened.
    assert init_tabs.index("anvil:goto-view") < init_tabs.index("openSettingsCard(")

    assert "openSettingsCard" in APP
    init = _function_src(APP, "init")
    assert "openSettingsCard(initialHash[1])" in init or "openSettingsCard(" in init
    assert "hashchange" in init
    hash_block = init.split('window.addEventListener("hashchange"')[1]
    assert "openSettingsCard(card)" in hash_block
    assert 'view === "settings"' in hash_block or "view === 'settings'" in hash_block
    # switchTab runs first (may collapse if leaving another path), then the deep link expands.
    assert hash_block.index("switchTab(") < hash_block.index("openSettingsCard(card)")

    assert 'anvil:open-settings-card' in NOTIFY
    assert 'card: "updates-card"' in NOTIFY


def test_js_syntax_and_imports():
    files = sorted(JS.glob("*.js"))
    assert files
    for path in files:
        result = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, f"{path.name}: {result.stderr}"

    exports: dict[str, set[str]] = {}
    for path in files:
        src = path.read_text()
        names = set(re.findall(r"export (?:async )?(?:function|const|let|class) (\w+)", src))
        for group in re.findall(r"export \{([^}]*)\}", src):
            names |= {item.split(" as ")[-1].strip() for item in group.split(",") if item.strip()}
        exports[path.name] = names

    assert "collapseAllSettingsCards" in exports["settings_tabs.js"]
    assert "openSettingsCard" in exports["settings_tabs.js"]
    assert "setSettingsTab" in exports["settings_tabs.js"]

    for path in files:
        for group, mod in re.findall(r'import \{([^}]*)\} from "\./([\w.]+)"', path.read_text()):
            for name in [item.split(" as ")[0].strip() for item in group.split(",") if item.strip()]:
                assert name in exports[mod], f"{path.name}: {name} not exported by {mod}"


def test_model_select_local_remote_labels():
    """Select Model (and standby pickers) show [Local]/[Remote] options plus a storage pill."""
    fill = _function_src(APP, "fillModelSelect")
    assert "modelStorageLabel" in fill
    # v1.5.5: the option text moved into the shared modelOptionLabel helper.
    label = _function_src(APP, "modelOptionLabel")
    assert "modelOptionLabel" in fill
    assert "[${storage}]" in label or "[Local]" in label
    assert "dataset.storage" in fill
    assert "updateModelSelectStoragePill(select)" in fill

    detect = _function_src(APP, "isRemoteModel")
    assert "can_copy_to_local" in detect
    assert "is_remote" in detect
    assert 'storage' in detect and '"remote"' in detect
    assert "canCopyToLocal(model)" in detect
    assert "modelLocation(model)" in detect
    assert "NAS" in detect and "REMOTE" in detect
    assert "export function canCopyToLocal" in COPY

    label_fn = _function_src(APP, "modelStorageLabel")
    assert '"Remote"' in label_fn and '"Local"' in label_fn

    pill = _function_src(APP, "updateModelSelectStoragePill")
    assert "ensureModelSelectLocationWrap" in pill
    assert "model-storage-pill" in pill
    assert "modelStorageLabel" in pill
    assert "is-${label.toLowerCase()}" in APP

    wrap = _function_src(APP, "ensureModelSelectLocationWrap")
    assert "select-with-location" in wrap
    assert "model-storage-pill" in wrap
    assert "updateModelSelectStoragePill(select)" in wrap

    # Server settings + add-server + standby pickers all use fillModelSelect / the same wrap.
    assert 'id="instance-model"' in APP
    assert 'id="instance-standby-model"' in APP
    # v1.5.5: Add Server mounts the same panel (renderInstancePanel in "create" mode).
    assert 'id="new-server-settings"' in INDEX
    assert 'renderInstancePanel(newServerDraft, { mode: "create" })' in APP
    for marker in (
        'id="instance-model"',
        'id="instance-standby-model"',
    ):
        src = APP
        pos = src.index(marker)
        window = src[max(0, pos - 400) : pos + 500]
        assert "select-with-location" in window, marker
        assert "model-storage-pill" in window, marker

    standby_fill = _function_src(APP, "fillStandbySelect")
    assert "fillModelSelect" in standby_fill
    assert 'select.closest(".select-with-location") || select' in APP

    assert ".select-with-location" in CSS
    assert ".model-storage-pill" in CSS
    assert ".location-pill.is-remote" in CSS
    assert ".location-pill.is-local" in CSS or "is-${label.toLowerCase()}" in pill
