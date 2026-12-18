"""Anvil-LLM v1.5.5: Piper 1.2.0-compatible voice configs and backend switch."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend import __version__, config
from backend.engines import addons, registry
from backend.engines.voices import HF_VOICES, PIPER_VOICES, _sanitize_piper_config
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
APP = (ROOT / "frontend/js/app.js").read_text()


def test_version_154l():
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
    assert "## v1.5.7" in changelog
    assert changelog.index("## v1.5.7\n") < changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4k\n")
    assert changelog.index("## v1.5.4k\n") < changelog.index("## v1.5.4j\n")
    assert "Phonemes must be one codepoint" in changelog
    assert "v1.0.0" in changelog
    assert "phoneme_id_map" in changelog
    assert 'backend' in changelog and "piper" in changelog
    readme = (ROOT / "README.md").read_text()
    assert '"version":' in readme
    assert "Anvil-LLM" in readme
    assert anvil.parse_version("1.5.7") > anvil.parse_version("1.5.4k")
    assert anvil.parse_version("1.5.7") > anvil.parse_version("1.5.4j")
    assert anvil.parse_version("1.5.7") > anvil.parse_version("1.5.4")


def test_piper_voice_urls_use_v100_not_main():
    assert HF_VOICES == "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
    assert "/resolve/main" not in HF_VOICES
    assert len(PIPER_VOICES) >= 8
    for voice in PIPER_VOICES:
        assert "/resolve/v1.0.0/" in voice.url, voice.id
        assert "/resolve/main/" not in voice.url, voice.id
        assert "/resolve/v1.0.0/" in voice.config_url, voice.id
        assert "/resolve/main/" not in voice.config_url, voice.id
        assert voice.config_url == f"{voice.url}.json"
        assert "rhasspy/piper-voices" in voice.url
    voices_src = (ROOT / "backend/engines/voices.py").read_text()
    addons_src = (ROOT / "backend/engines/addons.py").read_text()
    registry_src = (ROOT / "backend/engines/registry.py").read_text()
    assert "rhasspy/piper-voices/resolve/main" not in voices_src
    assert "rhasspy/piper-voices/resolve/main" not in addons_src
    assert "rhasspy/piper-voices/resolve/main" not in registry_src
    for asset in addons.ADDONS["piper"].starter_assets:
        assert "/resolve/v1.0.0/" in asset.url
        assert "/resolve/main/" not in asset.url
    for item in registry.MODEL_DOWNLOADS["tts"]:
        assert "/resolve/v1.0.0/" in item["url"]
        assert "/resolve/main/" not in item["url"]


def test_sanitize_piper_config_strips_multi_codepoint_keys(tmp_path):
    path = tmp_path / "en_GB-alan-medium.onnx.json"
    payload = {
        "audio": {"sample_rate": 22050},
        "phoneme_type": "espeak",
        "phoneme_id_map": {
            "_": [0],
            "a": [1],
            "ɪ": [2],
            "aɪ": [23, 24],
            "aʊ": [25],
            "eɪ": [26, 27],
        },
        "keep": "yes",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    mtime = path.stat().st_mtime
    assert _sanitize_piper_config(path) is True
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["keep"] == "yes"
    assert data["phoneme_type"] == "espeak"
    assert data["phoneme_id_map"] == {"_": [0], "a": [1], "ɪ": [2]}
    assert "aɪ" not in data["phoneme_id_map"]
    assert "aʊ" not in data["phoneme_id_map"]
    assert "eɪ" not in data["phoneme_id_map"]
    # Already clean: do not rewrite.
    before = path.read_text(encoding="utf-8")
    assert _sanitize_piper_config(path) is False
    assert path.read_text(encoding="utf-8") == before
    # Missing / invalid files are a no-op.
    assert _sanitize_piper_config(tmp_path / "missing.onnx.json") is False
    bad = tmp_path / "broken.onnx.json"
    bad.write_text("not-json", encoding="utf-8")
    assert _sanitize_piper_config(bad) is False
    assert bad.read_text(encoding="utf-8") == "not-json"
    assert mtime != 0


class _Isolated:
    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.models = self.root / "models"
        self.models.mkdir()
        self._patches = [
            mock.patch.object(config, "DATA_DIR", self.data),
            mock.patch.object(config, "DB_PATH", self.data / "llm_dash.db"),
            mock.patch.object(config, "default_models_dir", lambda: self.models),
            mock.patch.dict(os.environ, {
                "LLM_DASH_DATA_DIR": str(self.data),
                "LLM_DASH_ENGINES_DIR": str(self.root / "engines"),
                "LLM_DASH_GITHUB_API": "http://127.0.0.1:9",
                "LLM_DASH_UPDATE_SCHEDULER": "0",
                "LLM_DASH_NO_SELF_RESTART": "1",
            }),
        ]
        for patch in self._patches:
            patch.start()
        config.ensure_layout()
        from backend.main import app

        self.client = TestClient(app)
        return self

    def __exit__(self, *exc):
        for engine in list(registry._install_tasks):
            task = registry._install_tasks.pop(engine, None)
            if task is not None and not task.done():
                task.cancel()
        registry._install_state.clear()
        for patch in reversed(self._patches):
            patch.stop()
        self.tmp.cleanup()


def test_selecting_piper_voice_sets_backend_to_piper():
    with _Isolated() as ctx:
        folder = ctx.root / "engines" / "tts" / "models"
        folder.mkdir(parents=True)
        alan = folder / "en_GB-alan-medium.onnx"
        alan.write_bytes(b"alan")
        (folder / "en_GB-alan-medium.onnx.json").write_text("{}", encoding="utf-8")
        registry.set_config("tts", {"backend": "kokoro"})
        assert registry.get_config("tts")["backend"] == "kokoro"

        resp = ctx.client.post("/api/engines/tts/voice", json={"voice_id": "en_GB-alan-medium"})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["status"] == "ready"
        assert data["voice_id"] == "en_GB-alan-medium"
        cfg = registry.get_config("tts")
        assert cfg["backend"] == "piper"
        assert cfg["model"].endswith("en_GB-alan-medium.onnx")
        assert Path(cfg["model"]).read_bytes() == b"alan"
