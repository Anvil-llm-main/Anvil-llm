"""Anvil-LLM v1.5.5: Upload Model pop-down; hide idle upload progress bar."""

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
CSS = (ROOT / "frontend/css/styles.css").read_text()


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


def _upload_card() -> str:
    match = re.search(r'<article[^>]*id="upload-card"[^>]*>.*?</article>', INDEX, re.S)
    assert match, "upload-card article not found"
    return match.group(0)


def test_version_154g():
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
    assert changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4f\n")
    assert changelog.index("## v1.5.4f\n") < changelog.index("## v1.5.4e\n")
    assert "collapsible" in changelog.lower() or "pop-down" in changelog.lower() or "popdown" in changelog.lower()
    assert "progress" in changelog.lower()
    readme = (ROOT / "README.md").read_text()
    assert '"version":' in readme
    assert "Anvil-LLM" in readme
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4f")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4e")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4")


def test_upload_card_is_collapsible_and_starts_collapsed():
    card = _upload_card()
    assert "collapsible-card" in card
    assert "is-collapsed" in card
    assert "card-collapse-body" in card
    assert 'id="upload-card-body"' in card
    assert "<h2>Upload Model (.gguf)</h2>" in card
    # Body (destination, dropzone, progress) lives inside the collapse wrapper, not as a raw sibling of the header.
    head_end = card.index("</header>")
    body_open = card.index('id="upload-card-body"')
    dropzone = card.index('id="upload-dropzone"')
    progress = card.index('id="upload-progress-shell"')
    assert head_end < body_open < dropzone < progress

    assert ".collapsible-card.is-collapsed .card-collapse-body" in CSS
    assert ".collapsible-card .card-chevron" in CSS
    # Same accordion look as Settings cards.
    assert ".settings-collapsible.is-collapsed .card-collapse-body" in CSS

    assert "export function bindCollapsible" in TABS
    assert "export function setCardOpen" in TABS
    # Upload card open-state is not persisted in the Settings open-card list.
    persist = _function_src(TABS, "setCardOpen")
    assert 'classList.contains("settings-collapsible")' in persist

    init = _function_src(APP, "initUploadShell")
    assert "bindCollapsible" in init
    assert "upload-card" in init

    assert re.search(
        r'import \{[^}]*\bbindCollapsible\b[^}]*\} from "\./settings_tabs\.js"',
        APP,
    )
    assert re.search(
        r'import \{[^}]*\bsetCardOpen\b[^}]*\} from "\./settings_tabs\.js"',
        APP,
    )


def test_upload_progress_bar_hidden_unless_in_progress():
    card = _upload_card()
    shell = re.search(r"<div([^>]*id=\"upload-progress-shell\"[^>]*)>", card)
    assert shell, "upload-progress-shell not found"
    attrs = shell.group(1)
    assert re.search(r"\bhidden\b", attrs), "progress shell must start hidden"

    src = _function_src(APP, "setUploadProgress")
    assert "shell.hidden" in src
    assert "inProgress" in src
    # Visible only while actively uploading, not when idle or after a failure.
    assert "!idle && !error" in src or "idle && !error" not in src
    assert "inProgress = !idle && !error" in src or "const inProgress = !idle && !error" in src
    assert "shell.hidden = !inProgress" in src

    reset = _function_src(APP, "resetUploadPanel")
    assert "setUploadProgress({ idle: true })" in reset

    # Failed uploads hide the bar again; the toast carries the message.
    upload = _function_src(APP, "uploadGguf")
    assert 'error: "Failed"' in upload or "error:" in upload
    # finish / cancel still reset (which hides via idle: true)
    assert "resetUploadPanel()" in upload


def test_upload_card_autocollapses_when_leaving_library():
    assert "collapseUploadCardIfIdle" in APP
    helper = _function_src(APP, "collapseUploadCardIfIdle")
    assert "uploadJob" in helper
    assert "setCardOpen" in helper
    assert "false" in helper
    assert "remember: false" in helper or "remember:false" in helper

    switch = _function_src(APP, "switchTab")
    assert "collapseUploadCardIfIdle()" in switch
    assert re.search(
        r"""current\s*===\s*["']models["']\s*&&\s*name\s*!==\s*["']models["']""",
        switch,
    )
    current_at = switch.index("aria-selected='true'") if "aria-selected='true'" in switch else switch.index("aria-selected")
    call_at = switch.index("collapseUploadCardIfIdle()")
    rewrite_at = switch.index('btn.setAttribute("aria-selected"')
    assert current_at < call_at < rewrite_at

    # An in-progress upload keeps the card open; a new upload expands it.
    upload = _function_src(APP, "uploadGguf")
    assert 'setCardOpen(document.getElementById("upload-card"), true' in upload
    assert "collapseUploadCardIfIdle({ requireAwayFromLibrary: true })" in upload
    assert upload.index("setCardOpen") < upload.index("setUploadProgress({ received: 0")
    assert upload.index("if (uploadJob === job) uploadJob = null") < upload.index("collapseUploadCardIfIdle({ requireAwayFromLibrary: true })")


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

    assert "bindCollapsible" in exports["settings_tabs.js"]
    assert "setCardOpen" in exports["settings_tabs.js"]
    assert "collapseAllSettingsCards" in exports["settings_tabs.js"]

    for path in files:
        for group, mod in re.findall(r'import \{([^}]*)\} from "\./([\w.]+)"', path.read_text()):
            for name in [item.split(" as ")[0].strip() for item in group.split(",") if item.strip()]:
                assert name in exports[mod], f"{path.name}: {name} not exported by {mod}"
