"""Anvil-LLM v1.5.4m: reject Ubuntu/glibc-incompatible engine builds and fall back to a compatible release."""

from __future__ import annotations

from pathlib import Path

from backend import __version__
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
APP = (ROOT / "frontend/js/app.js").read_text()


def test_version_strings():
    assert __version__ == "1.5.4m"
    assert 'version = "1.5.4m"' in (ROOT / "pyproject.toml").read_text()
    assert 'id="version-pill">v1.5.4m' in INDEX
    assert 'id="dashboard-version">v1.5.4m' in INDEX
    assert 'id="footer-version">Anvil-LLM v1.5.4m' in INDEX
    assert "Anvil-LLM v1.5.4m" in (ROOT / "frontend/licenses.html").read_text()
    assert '"v1.5.4m"' in APP
    assert 'href="/css/styles.css?v=1.5.4m"' in INDEX
    assert '<script type="module" src="/js/app.js?v=1.5.4m">' in INDEX

    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "## v1.5.4m" in changelog
    assert changelog.index("## v1.5.4m\n") < changelog.index("## v1.5.4i\n")
    assert changelog.index("## v1.5.4i\n") < changelog.index("## v1.5.4h\n")
    assert "GLIBC_2.43" in changelog
    assert "/releases?per_page=30" in changelog
    assert "sd-cli --help" in changelog

    readme = (ROOT / "README.md").read_text()
    assert '"version": "1.5.4m"' in readme
    assert "## v1.5.4m highlights" in readme
    assert anvil.parse_version("1.5.4m") > anvil.parse_version("1.5.4i")
    assert anvil.parse_version("1.5.4m") > anvil.parse_version("1.5.4h")
    assert anvil.parse_version("1.5.4m") > anvil.parse_version("1.5.4")
