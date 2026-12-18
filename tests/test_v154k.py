"""Anvil-LLM v1.5.5: selectable Piper TTS voice dropdown."""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend import __version__, config
from backend.engines import registry, runners
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
STAGE4 = (ROOT / "frontend/js/stage4.js").read_text()
CSS = (ROOT / "frontend/css/styles.css").read_text()
APP = (ROOT / "frontend/js/app.js").read_text()


def _run(coro):
    return asyncio.run(coro)


def test_version_154k():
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
    assert changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4j\n")
    assert changelog.index("## v1.5.4j\n") < changelog.index("## v1.5.4i\n")
    assert changelog.index("## v1.5.4i\n") < changelog.index("## v1.5.4h\n")
    assert "voice" in changelog.lower() and "piper" in changelog.lower()
    assert "/api/engines/tts/voice" in changelog
    readme = (ROOT / "README.md").read_text()
    assert '"version":' in readme
    assert "Anvil-LLM" in readme
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4j")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4i")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4")


def test_frontend_has_tts_voice_dropdown():
    assert 'id="tts-voice-select"' in INDEX
    assert 'id="tts-voice-apply"' in INDEX
    assert 'id="tts-voice-status"' in INDEX
    assert "data-tts-voice-picker" in INDEX
    assert "Voice" in INDEX
    assert "Download &amp; Use" in INDEX or "Use Voice" in INDEX
    assert "applyTtsVoices" in STAGE4
    assert "bindTtsVoices" in STAGE4
    assert "/api/engines/tts/voice" in STAGE4
    assert "Download & Use" in STAGE4
    assert "Use Voice" in STAGE4
    assert "tts-voice-picker" in CSS
    assert "tts-voice-select" in STAGE4 or "tts-voice-select" in INDEX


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
        from backend.engines import voices
        from backend.main import app

        self.voices = voices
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


REQUIRED_IDS = (
    "en_GB-alan-medium",
    "en_GB-northern_english_male-medium",
    "en_GB-alba-medium",
    "en_GB-jenny_dioco-medium",
    "en_US-lessac-medium",
    "en_US-amy-medium",
    "en_US-ryan-medium",
    "en_US-joe-medium",
)


def _assert_voice(item):
    for key in ("id", "label", "locale", "quality", "size_hint", "filename", "url", "config_filename", "config_url", "installed", "active"):
        assert key in item, key
    assert item["filename"].endswith(".onnx")
    assert item["config_filename"] == f"{item['filename']}.json"
    if not item.get("local"):
        assert item["url"].startswith("https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/")
        assert item["config_url"] == f"{item['url']}.json"
        assert "/en/" in item["url"]
        assert item["size_hint"]


def test_piper_voice_catalog_on_engines_and_endpoint():
    with _Isolated() as ctx:
        engines = ctx.client.get("/api/engines").json()
        voices = engines["tts"]["voices"]
        ids = [item["id"] for item in voices]
        for voice_id in REQUIRED_IDS:
            assert voice_id in ids, voice_id
        assert "en_US-lessac-medium" in ids
        lessac = next(item for item in voices if item["id"] == "en_US-lessac-medium")
        assert lessac["default"] is True
        assert lessac["installed"] is False
        assert lessac["active"] is False
        assert "US Female" in lessac["label"]
        alan = next(item for item in voices if item["id"] == "en_GB-alan-medium")
        assert "UK Male" in alan["label"]
        alba = next(item for item in voices if item["id"] == "en_GB-alba-medium")
        assert "UK Female" in alba["label"]
        for item in voices:
            _assert_voice(item)
        listed = ctx.client.get("/api/engines/tts/voices").json()
        assert listed["default"] == "en_US-lessac-medium"
        assert [item["id"] for item in listed["voices"]] == ids
        assert listed["active"] is None


def test_catalog_marks_installed_and_local_voices():
    with _Isolated() as ctx:
        folder = ctx.root / "engines" / "tts" / "models"
        folder.mkdir(parents=True)
        (folder / "en_GB-alan-medium.onnx").write_bytes(b"alan-onnx")
        (folder / "en_GB-alan-medium.onnx.json").write_text("{}")
        (folder / "my-custom-voice.onnx").write_bytes(b"custom")
        registry.set_config("tts", {"model": str(folder / "en_GB-alan-medium.onnx"), "backend": "piper"})
        voices = ctx.client.get("/api/engines/tts/voices").json()["voices"]
        alan = next(item for item in voices if item["id"] == "en_GB-alan-medium")
        assert alan["installed"] is True
        assert alan["active"] is True
        custom = next(item for item in voices if item["id"] == "my-custom-voice")
        assert custom["installed"] is True
        assert custom["local"] is True
        assert custom["active"] is False
        lessac = next(item for item in voices if item["id"] == "en_US-lessac-medium")
        assert lessac["installed"] is False
        assert lessac["active"] is False


def test_switch_to_installed_voice_is_immediate():
    with _Isolated() as ctx:
        folder = ctx.root / "engines" / "tts" / "models"
        folder.mkdir(parents=True)
        lessac = folder / "en_US-lessac-medium.onnx"
        alan = folder / "en_GB-alan-medium.onnx"
        lessac.write_bytes(b"lessac")
        (folder / "en_US-lessac-medium.onnx.json").write_text("{}")
        alan.write_bytes(b"alan")
        (folder / "en_GB-alan-medium.onnx.json").write_text("{}")
        registry.set_config("tts", {"model": str(lessac), "backend": "piper"})

        resp = ctx.client.post("/api/engines/tts/voice", json={"voice_id": "en_GB-alan-medium"})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["status"] == "ready"
        assert data["voice_id"] == "en_GB-alan-medium"
        assert data["model_path"].endswith("en_GB-alan-medium.onnx")
        assert Path(data["model_path"]).read_bytes() == b"alan"
        assert registry.get_config("tts")["model"].endswith("en_GB-alan-medium.onnx")
        voices = data["voices"]
        assert next(item for item in voices if item["id"] == "en_GB-alan-medium")["active"] is True
        assert next(item for item in voices if item["id"] == "en_US-lessac-medium")["active"] is False


def test_unknown_voice_is_rejected():
    with _Isolated() as ctx:
        resp = ctx.client.post("/api/engines/tts/voice", json={"voice_id": "not-a-real-voice"})
        assert resp.status_code == 400
        assert "Unknown" in resp.json()["detail"]


def test_download_new_voice_mocked_http():
    downloaded: list[tuple[str, str]] = []

    async def fake_download(client, url, dest, engine):
        downloaded.append((url, dest.name, engine))
        dest.write_bytes(b"onnx:" + dest.name.encode())

    with _Isolated() as ctx:
        with mock.patch.object(registry, "_download", fake_download):
            started = ctx.client.post("/api/engines/tts/voice", json={"voice_id": "en_GB-alba-medium"})
            assert started.status_code == 200, started.text
            body = started.json()
            assert body["status"] in {"downloading", "ready"}
            assert body["voice_id"] == "en_GB-alba-medium"
            if body["status"] == "downloading":
                task = registry._install_tasks.pop("tts", None)
                if task is not None and not task.done():
                    task.cancel()
                result = _run(ctx.voices.download_and_activate("en_GB-alba-medium"))
                assert result["status"] == "ready"
        names = {name for _, name, _ in downloaded}
        assert "en_GB-alba-medium.onnx" in names
        assert "en_GB-alba-medium.onnx.json" in names
        assert all(url.startswith("https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/") for url, _, _ in downloaded)
        dest = ctx.root / "engines" / "tts" / "models" / "en_GB-alba-medium.onnx"
        assert dest.is_file()
        assert registry.get_config("tts")["model"] == str(dest)
        listed = ctx.client.get("/api/engines/tts/voices").json()
        alba = next(item for item in listed["voices"] if item["id"] == "en_GB-alba-medium")
        assert alba["installed"] is True
        assert alba["active"] is True
        assert listed["active"] == "en_GB-alba-medium"


def test_download_and_activate_helper_writes_both_assets():
    downloaded: list[str] = []

    async def fake_download(client, url, dest, engine):
        downloaded.append(dest.name)
        dest.write_bytes(b"ok")

    with _Isolated():
        from backend.engines import voices

        with mock.patch.object(registry, "_download", fake_download):
            result = _run(voices.download_and_activate("en_US-ryan-medium"))
        assert result["status"] == "ready"
        assert result["voice_id"] == "en_US-ryan-medium"
        assert downloaded == ["en_US-ryan-medium.onnx", "en_US-ryan-medium.onnx.json"]
        assert Path(result["model_path"]).name == "en_US-ryan-medium.onnx"


def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env python3\n" + body)
    path.chmod(0o755)
    return path


def test_speech_route_honours_installed_voice_parameter():
    with _Isolated() as ctx:
        folder = ctx.root / "engines" / "tts" / "models"
        folder.mkdir(parents=True)
        default = folder / "en_US-lessac-medium.onnx"
        alan = folder / "en_GB-alan-medium.onnx"
        default.write_bytes(b"lessac")
        alan.write_bytes(b"alan")
        (folder / "en_US-lessac-medium.onnx.json").write_text("{}")
        (folder / "en_GB-alan-medium.onnx.json").write_text("{}")
        piper = _script(ctx.root / "bin" / "piper", """
import json, pathlib, sys
args = sys.argv[1:]
text = sys.stdin.read()
out = args[args.index("--output_file") + 1]
model = args[args.index("--model") + 1]
pathlib.Path(out).write_bytes(b"RIFF" + pathlib.Path(model).name.encode() + b"|" + text.encode())
pathlib.Path(out + ".args.json").write_text(json.dumps(args))
""")
        registry.set_config("tts", {"binary": str(piper), "model": str(default), "backend": "piper"})
        ctx.client.post("/api/settings", json={"unified_router_enabled": True})

        defaulted = ctx.client.post("/v1/audio/speech", json={"model": "tts-1", "input": "Hello Ben", "voice": "alloy"})
        assert defaulted.status_code == 200, defaulted.text
        assert defaulted.content == b"RIFF" + b"en_US-lessac-medium.onnx|Hello Ben"

        chosen = ctx.client.post("/v1/audio/speech", json={"model": "tts-1", "input": "Hello Ben", "voice": "en_GB-alan-medium"})
        assert chosen.status_code == 200, chosen.text
        assert chosen.content == b"RIFF" + b"en_GB-alan-medium.onnx|Hello Ben"

        by_file = ctx.client.post("/v1/audio/speech", json={"input": "Hi", "voice": "en_GB-alan-medium.onnx"})
        assert by_file.status_code == 200, by_file.text
        assert by_file.content == b"RIFF" + b"en_GB-alan-medium.onnx|Hi"

        # Not installed — fall back to the configured active voice.
        missing = ctx.client.post("/v1/audio/speech", json={"input": "Hi", "voice": "en_US-ryan-medium"})
        assert missing.status_code == 200, missing.text
        assert missing.content == b"RIFF" + b"en_US-lessac-medium.onnx|Hi"
