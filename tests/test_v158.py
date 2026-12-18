"""Anvil-LLM v1.5.8: licensing merged; media features stay Free; version bump is consistent."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import __version__, licensing  # noqa: E402


def test_version_everywhere():
    assert __version__ == f"{__version__}"
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text()
    index = (ROOT / "frontend/index.html").read_text()
    assert f'id="version-pill">v{__version__}' in index
    assert f'id="dashboard-version">v{__version__}' in index
    assert f'id="footer-version">Anvil-LLM v{__version__}' in index
    assert f"?v={__version__}" in index
    assert f"Anvil-LLM v{__version__}" in (ROOT / "frontend/licenses.html").read_text()
    assert f'"v{__version__}"' in (ROOT / "frontend/js/app.js").read_text()
    readme = (ROOT / "README.md").read_text()
    assert "Anvil-LLM" in readme
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert changelog.index("## v1.5.9\n") < changelog.index("## v1.5.7\n") < changelog.index("## v1.5.6a\n")


def test_media_features_are_not_gated():
    assert not any("media" in name or "image" in name or "voice" in name for name in licensing.FEATURES)
    for path in list((ROOT / "backend/media").glob("*.py")) + [ROOT / "backend/engines/voice_upload.py"]:
        text = path.read_text(encoding="utf-8")
        assert "licensing" not in text and "feature_allowed" not in text and "require_feature" not in text, path


def test_free_install_runs_media_endpoints_without_a_key(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend import config
    from backend.main import app

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "llm_dash.db")
    config.ensure_layout()
    client = TestClient(app)
    assert client.get("/api/license").json()["tier"] == "free"
    assert client.get("/api/media/settings").status_code == 200
    assert client.get("/api/media/image-models").status_code == 200
