"""Anvil-LLM v1.5.5: reject Ubuntu/glibc-incompatible engine builds and fall back to a compatible release."""

from __future__ import annotations

from pathlib import Path

from backend import __version__
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
APP = (ROOT / "frontend/js/app.js").read_text()


def test_version_strings():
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
    assert changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4i\n")
    assert changelog.index("## v1.5.4i\n") < changelog.index("## v1.5.4h\n")
    assert "GLIBC_2.43" in changelog
    assert "/releases?per_page=30" in changelog
    assert "sd-cli --help" in changelog

    readme = (ROOT / "README.md").read_text()
    assert '"version":' in readme
    assert "Anvil-LLM" in readme
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4i")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4h")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4")
