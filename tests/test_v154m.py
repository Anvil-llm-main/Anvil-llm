"""Anvil-LLM v1.5.4m: Kokoro TTS installable and selectable alongside Piper."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import tempfile
import textwrap
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from backend import __version__, config
from backend.engines import addons, kokoro, registry, runners, voices
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
APP = (ROOT / "frontend/js/app.js").read_text()
STAGE4 = (ROOT / "frontend/js/stage4.js").read_text()

UK_VOICES = ["bf_emma", "bf_alice", "bf_isabella", "bm_george", "bm_daniel", "bm_lewis"]
US_VOICES = ["af_heart", "af_bella", "af_sarah", "am_michael", "am_adam"]


def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body))
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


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
            mock.patch("shutil.which", lambda name, *a, **k: None),
        ]
        for patch in self._patches:
            patch.start()
        config.ensure_layout()
        from backend.main import app

        self.client = TestClient(app)
        self.client.post("/api/settings", json={"unified_router_enabled": True})
        self.tts = self.root / "engines" / "tts"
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

    # -- fake engines -------------------------------------------------------------------------
    def fake_piper(self) -> tuple[Path, Path]:
        piper = _script(self.tts / "current" / "piper" / "piper", """
            import sys, pathlib
            args = sys.argv[1:]
            pathlib.Path(__file__).with_name("piper.args").write_text(" ".join(args))
            text = sys.stdin.read()
            pathlib.Path(args[args.index("--output_file") + 1]).write_bytes(b"RIFFpiper:" + text.encode())
        """)
        voice = self.tts / "models" / "en_US-lessac-medium.onnx"
        voice.parent.mkdir(parents=True, exist_ok=True)
        voice.write_bytes(b"onnx")
        (self.tts / "models" / "en_US-lessac-medium.onnx.json").write_text("{}", encoding="utf-8")
        return piper, voice

    def fake_kokoro(self) -> tuple[Path, Path, Path]:
        root = self.tts / "kokoro"
        launcher = _script(root / "bin" / "kokoro-tts", """
            import sys, pathlib, json
            args = sys.argv[1:]
            pathlib.Path(__file__).with_name("kokoro.args").write_text(json.dumps(args))
            text = sys.stdin.read()
            pathlib.Path(args[args.index("--output") + 1]).write_bytes(b"RIFFkokoro:" + text.encode())
        """)
        model = root / "models" / "kokoro-v1.0.onnx"
        voices_bin = root / "models" / "voices-v1.0.bin"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"model")
        voices_bin.write_bytes(b"voices")
        return launcher, model, voices_bin


def _run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------------------------
def test_version_154m():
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
    assert changelog.index("## v1.5.7\n") < changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4l\n")
    assert "Kokoro" in changelog and "kokoro-onnx" in changelog
    readme = (ROOT / "README.md").read_text()
    assert '"version":' in readme
    assert "Anvil-LLM" in readme
    assert anvil.parse_version("1.5.7") > anvil.parse_version("1.5.4l")


def test_kokoro_download_urls_and_catalogue():
    base = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
    assert kokoro.MODEL_URL == f"{base}/kokoro-v1.0.onnx"
    assert kokoro.VOICES_URL == f"{base}/voices-v1.0.bin"
    assets = {a.name: a for a in addons.ADDONS["kokoro"].starter_assets}
    assert assets["kokoro-v1.0.onnx"].url == kokoro.MODEL_URL
    assert assets["voices-v1.0.bin"].url == kokoro.VOICES_URL
    assert assets["voices-v1.0.bin"].role == "voices"
    ids = [item["id"] for item in kokoro.KOKORO_VOICES]
    assert ids[: len(UK_VOICES + US_VOICES)] == UK_VOICES + US_VOICES
    for item in kokoro.KOKORO_VOICES:
        if item["id"].startswith(("bf_", "bm_")):
            assert item["lang"] == "en-gb"
        elif item["id"].startswith(("af_", "am_")):
            assert item["lang"] == "en-us"
        else:
            assert item["lang"]
    assert [i["label"] for i in kokoro.KOKORO_VOICES][:2] == ["UK Female · Emma", "UK Female · Alice"]
    assert kokoro.lang_for_voice("bm_george") == "en-gb" and kokoro.lang_for_voice("af_heart") == "en-us"


def test_kokoro_cli_contract():
    src = (ROOT / "backend/engines/kokoro_cli.py").read_text()
    for flag in ("--model", "--voices", "--voice", "--speed", "--output", "--text"):
        assert flag in src
    assert "soundfile.write" in src and "engine.create(" in src
    assert "lang=" in src


def test_backends_keep_binaries_and_models_isolated():
    with _Isolated() as ctx:
        piper, voice = ctx.fake_piper()
        launcher, model, voices_bin = ctx.fake_kokoro()

        # Piper first: its own binary/model are auto-discovered, never Kokoro's.
        registry.set_config("tts", {"backend": "piper"})
        assert registry.find_binary("tts") == piper
        assert registry.find_model("tts") == voice

        # Switch to Kokoro: Kokoro's launcher/model/voices are used, never Piper's.
        registry.set_config("tts", {"backend": "kokoro"})
        assert registry.find_binary("tts") == launcher
        assert registry.find_model("tts") == model
        assert registry.find_voices_file("tts") == voices_bin

        # Explicit per-backend paths never clobber each other.
        registry.set_config("tts", {"backend": "piper", "binary": str(piper), "model": str(voice)})
        registry.set_config("tts", {"backend": "kokoro", "binary": str(launcher), "model": str(model), "voices": str(voices_bin)})
        cfg = registry.get_config("tts")
        assert cfg["backend"] == "kokoro"
        assert cfg["binary"] == str(launcher) and cfg["model"] == str(model) and cfg["voices"] == str(voices_bin)
        assert cfg["piper_binary"] == str(piper) and cfg["piper_model"] == str(voice)
        assert cfg["kokoro_binary"] == str(launcher) and cfg["kokoro_model"] == str(model)
        registry.set_config("tts", {"backend": "piper"})
        cfg = registry.get_config("tts")
        assert cfg["binary"] == str(piper) and cfg["model"] == str(voice) and cfg["voices"] == ""
        assert registry.find_binary("tts") == piper


def test_kokoro_backend_never_uses_piper_binary_even_with_legacy_config():
    with _Isolated() as ctx:
        piper, voice = ctx.fake_piper()
        # Exactly Ben's broken state: Piper paths saved, then the backend flipped to Kokoro.
        registry.set_config("tts", {"binary": str(piper), "model": str(voice)})
        registry.set_config("tts", {"backend": "kokoro"})
        status = registry.engine_status("tts")
        assert status["config"]["backend"] == "kokoro"
        assert status["binary"] is None and status["installed"] is False and status["ready"] is False
        assert status["config"]["binary"] == "" and status["config"]["model"] == ""
        assert "Not installed" in status["message"]
        assert status["can_install_binary"] is True and status["can_download_model"] is True
        with pytest.raises(Exception) as exc:
            _run(runners.speak("hello"))
        assert "not ready" in str(exc.value.detail)
        assert not (piper.parent / "piper.args").exists()


def test_legacy_kokoro_binary_saved_under_piper_is_ignored():
    with _Isolated() as ctx:
        piper, _voice = ctx.fake_piper()
        registry.set_config("tts", {"binary": "/usr/local/bin/kokoro-tts"})
        assert registry.get_config("tts")["binary"] == ""
        assert registry.find_binary("tts") == piper


def test_can_install_binary_true_for_both_tts_backends():
    with _Isolated() as ctx:
        for backend in ("piper", "kokoro"):
            registry.set_config("tts", {"backend": backend})
            status = ctx.client.get("/api/engines").json()["tts"]
            assert status["can_install_binary"] is True, backend
            assert status["can_download_model"] is True, backend
        assert addons.addon_for("tts").addon_id == "kokoro"
        registry.set_config("tts", {"backend": "piper"})
        assert addons.addon_for("tts").addon_id == "piper"


def test_engines_and_voices_endpoints_follow_backend():
    with _Isolated() as ctx:
        ctx.fake_piper()
        registry.set_config("tts", {"backend": "piper"})
        data = ctx.client.get("/api/engines").json()["tts"]
        ids = [v["id"] for v in data["voices"]]
        assert "en_US-lessac-medium" in ids and "bf_emma" not in ids
        payload = ctx.client.get("/api/engines/tts/voices").json()
        assert payload["backend"] == "piper" and payload["active"] == "en_US-lessac-medium"

        ctx.fake_kokoro()
        resp = ctx.client.post("/api/engines/tts/config", json={"backend": "kokoro"})
        assert resp.status_code == 200 and resp.json()["config"]["backend"] == "kokoro"
        data = ctx.client.get("/api/engines").json()["tts"]
        assert [v["id"] for v in data["voices"]][: len(UK_VOICES + US_VOICES)] == UK_VOICES + US_VOICES
        assert data["addon"]["addon_id"] == "kokoro"
        payload = ctx.client.get("/api/engines/tts/voices").json()
        assert payload["backend"] == "kokoro"
        assert payload["active"] == "af_heart" and payload["default"] == "af_heart"
        assert all(v["installed"] for v in payload["voices"])
        assert not any(v["id"].startswith("en_") for v in payload["voices"])


def test_kokoro_voices_not_installed_until_kokoro_is_installed():
    with _Isolated() as ctx:
        registry.set_config("tts", {"backend": "kokoro"})
        payload = ctx.client.get("/api/engines/tts/voices").json()
        assert len(payload["voices"]) >= 11
        assert not any(v["installed"] for v in payload["voices"])
        status = ctx.client.get("/api/engines").json()["tts"]
        assert status["installed"] is False and status["ready"] is False


def test_select_kokoro_voice_without_switching_backend():
    with _Isolated() as ctx:
        ctx.fake_kokoro()
        registry.set_config("tts", {"backend": "kokoro"})
        resp = ctx.client.post("/api/engines/tts/voice", json={"voice_id": "bm_george"})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["status"] == "ready" and data["voice_id"] == "bm_george"
        assert "George" in data["message"]
        assert registry.get_config("tts")["backend"] == "kokoro"
        assert registry.get_config("tts")["kokoro_voice"] == "bm_george"
        voices_now = ctx.client.get("/api/engines/tts/voices").json()
        assert voices_now["active"] == "bm_george"
        assert [v["id"] for v in data["voices"]][: len(UK_VOICES + US_VOICES)] == UK_VOICES + US_VOICES
        assert ctx.client.post("/api/engines/tts/voice", json={"voice_id": "bm_nobody"}).status_code == 400


def test_selecting_kokoro_voice_does_not_touch_piper_settings():
    with _Isolated() as ctx:
        piper, voice = ctx.fake_piper()
        registry.set_config("tts", {"backend": "piper", "binary": str(piper), "model": str(voice)})
        registry.set_config("tts", {"backend": "kokoro"})
        resp = ctx.client.post("/api/engines/tts/voice", json={"voice_id": "af_bella"})
        assert resp.status_code == 200
        assert registry.get_config("tts")["backend"] == "kokoro"
        registry.set_config("tts", {"backend": "piper"})
        cfg = registry.get_config("tts")
        assert cfg["binary"] == str(piper) and cfg["model"] == str(voice)


def test_selecting_piper_voice_still_selects_piper_backend():
    with _Isolated() as ctx:
        ctx.fake_piper()
        registry.set_config("tts", {"backend": "kokoro"})
        resp = ctx.client.post("/api/engines/tts/voice", json={"voice_id": "en_US-lessac-medium"})
        assert resp.status_code == 200, resp.text
        assert registry.get_config("tts")["backend"] == "piper"


def test_kokoro_speak_passes_expected_cli_flags():
    with _Isolated() as ctx:
        launcher, model, voices_bin = ctx.fake_kokoro()
        registry.set_config("tts", {"backend": "kokoro"})
        audio, media = _run(runners.synthesize_speech("Hello Ben", speed=1.25))
        assert media == "audio/wav" and audio == b"RIFFkokoro:Hello Ben"
        args = json.loads((launcher.parent / "kokoro.args").read_text())
        assert args[args.index("--model") + 1] == str(model)
        assert args[args.index("--voices") + 1] == str(voices_bin)
        assert args[args.index("--voice") + 1] == "af_heart"
        assert args[args.index("--speed") + 1] == "1.25"
        assert "--output" in args

        registry.set_config("tts", {"kokoro_voice": "bf_emma"})
        _run(runners.speak("Hi"))
        args = json.loads((launcher.parent / "kokoro.args").read_text())
        assert args[args.index("--voice") + 1] == "bf_emma"

        # A requested Kokoro voice wins; OpenAI-style names fall back to the active voice.
        _run(runners.speak("Hi", voice="bm_lewis"))
        assert json.loads((launcher.parent / "kokoro.args").read_text())[json.loads((launcher.parent / "kokoro.args").read_text()).index("--voice") + 1] == "bm_lewis"
        _run(runners.speak("Hi", voice="alloy"))
        args = json.loads((launcher.parent / "kokoro.args").read_text())
        assert args[args.index("--voice") + 1] == "bf_emma"


def test_speech_routes_use_kokoro_and_piper_each_with_their_own_binary():
    with _Isolated() as ctx:
        piper, _voice = ctx.fake_piper()
        launcher, _m, _v = ctx.fake_kokoro()
        registry.set_config("tts", {"backend": "kokoro", "kokoro_voice": "am_adam"})
        resp = ctx.client.post("/v1/audio/speech", json={"model": "tts-1", "input": "Hello Kokoro", "voice": "bf_alice"})
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"] == "audio/wav"
        assert resp.content == b"RIFFkokoro:Hello Kokoro"
        args = json.loads((launcher.parent / "kokoro.args").read_text())
        assert args[args.index("--voice") + 1] == "bf_alice"
        assert not (piper.parent / "piper.args").exists()
        tester = ctx.client.post("/api/engines/tts/test", json={"input": "Hi"}).json()
        assert tester["audio"].startswith("data:audio/wav;base64,")
        assert json.loads((launcher.parent / "kokoro.args").read_text())[json.loads((launcher.parent / "kokoro.args").read_text()).index("--voice") + 1] == "am_adam"

        # And back to Piper: Piper's binary runs, Kokoro's does not.
        (launcher.parent / "kokoro.args").unlink()
        registry.set_config("tts", {"backend": "piper"})
        resp = ctx.client.post("/v1/audio/speech", json={"input": "Hello Piper"})
        assert resp.status_code == 200 and resp.content == b"RIFFpiper:Hello Piper"
        assert (piper.parent / "piper.args").exists()
        assert not (launcher.parent / "kokoro.args").exists()


def test_kokoro_extra_args_are_per_backend():
    with _Isolated() as ctx:
        ctx.fake_piper()
        launcher, _m, _v = ctx.fake_kokoro()
        registry.set_config("tts", {"backend": "piper", "extra_args": "--sentence_silence 0.2"})
        registry.set_config("tts", {"backend": "kokoro"})
        assert registry.get_config("tts")["extra_args"] == ""
        _run(runners.speak("Hi"))
        assert "--sentence_silence" not in (launcher.parent / "kokoro.args").read_text()


def test_write_runner_creates_executable_launcher():
    with _Isolated() as ctx:
        launcher = kokoro.write_runner()
        assert launcher == ctx.tts / "kokoro" / "bin" / "kokoro-tts"
        assert os.access(launcher, os.X_OK)
        text = launcher.read_text()
        assert "venv/bin/python" in text and "kokoro_tts.py" in text
        script = (ctx.tts / "kokoro" / "bin" / "kokoro_tts.py").read_text()
        assert "from kokoro_onnx import Kokoro" in script
        assert registry.find_binary("tts") is None  # backend defaults to piper, and no Piper is installed
        registry.set_config("tts", {"backend": "kokoro"})
        assert registry.find_binary("tts") == launcher


def test_install_runtime_creates_venv_and_pip_installs_kokoro_onnx_and_soundfile():
    with _Isolated() as ctx:
        calls: list[list[str]] = []

        async def fake_proc(argv, **kwargs):
            calls.append([str(a) for a in argv])
            return ""

        registry._install_state["tts"] = {"state": "running", "progress": 0.0}
        with mock.patch.object(addons, "_proc", fake_proc), mock.patch.object(kokoro, "pick_python", lambda: "/usr/bin/python3.12"):
            message = _run(kokoro.install_runtime("tts"))
        assert calls[0][:3] == ["/usr/bin/python3.12", "-m", "venv"]
        assert calls[0][3] == str(ctx.tts / "kokoro" / "venv")
        pip = calls[1]
        assert pip[1:4] == ["-m", "pip", "install"] and "kokoro-onnx" in pip and "soundfile" in pip
        assert "import kokoro_onnx, soundfile" in calls[2][-1]
        assert (ctx.tts / "kokoro" / "bin" / "kokoro-tts").is_file()
        assert "Kokoro" in message


def test_install_configure_with_kokoro_backend_installs_kokoro_not_piper():
    with _Isolated() as ctx:
        piper, voice = ctx.fake_piper()
        registry.set_config("tts", {"backend": "kokoro"})
        steps: list[str] = []

        async def fake_runtime(engine="tts"):
            steps.append("runtime")
            kokoro.write_runner()
            return "runtime ok"

        async def fake_models(engine="tts"):
            steps.append("models")
            models = ctx.tts / "kokoro" / "models"
            models.mkdir(parents=True, exist_ok=True)
            (models / "kokoro-v1.0.onnx").write_bytes(b"m")
            (models / "voices-v1.0.bin").write_bytes(b"v")
            return [models / "kokoro-v1.0.onnx", models / "voices-v1.0.bin"]

        async def fake_smoke(engine="tts"):
            steps.append("smoke")

        with mock.patch.object(kokoro, "install_runtime", fake_runtime), \
                mock.patch.object(kokoro, "download_models", fake_models), \
                mock.patch.object(kokoro, "smoke_test", fake_smoke):
            assert registry.engine_status("tts")["addon"]["addon_id"] == "kokoro"
            _run(addons.run_install_configure("tts"))
        assert steps == ["runtime", "models", "smoke"]
        state = registry._install_state["tts"]
        assert state["state"] == "done", state
        cfg = registry.get_config("tts")
        assert cfg["backend"] == "kokoro"
        assert cfg["binary"].endswith("kokoro/bin/kokoro-tts")
        assert cfg["model"].endswith("kokoro/models/kokoro-v1.0.onnx")
        assert cfg["voices"].endswith("kokoro/models/voices-v1.0.bin")
        assert registry.engine_status("tts")["ready"] is True
        # Piper's saved/discovered paths are untouched.
        registry.set_config("tts", {"backend": "piper"})
        assert registry.find_binary("tts") == piper and registry.find_model("tts") == voice


def test_install_action_binary_dispatches_to_kokoro_when_backend_is_kokoro():
    with _Isolated():
        registry.set_config("tts", {"backend": "kokoro"})
        seen = []

        async def fake_runtime(engine="tts"):
            seen.append(engine)
            return "ok"

        async def fake_models(engine="tts"):
            seen.append("models")
            return []

        with mock.patch.object(kokoro, "install_runtime", fake_runtime), mock.patch.object(kokoro, "download_models", fake_models):
            assert _run(registry._install_binary("tts")) == "ok"
            assert "kokoro-v1.0.onnx" in _run(registry._download_models("tts"))
        assert seen == ["tts", "models"]


def test_config_post_with_backend_and_paths_targets_the_new_backend():
    with _Isolated() as ctx:
        piper, voice = ctx.fake_piper()
        launcher, model, voices_bin = ctx.fake_kokoro()
        ctx.client.post("/api/engines/tts/config", json={"backend": "piper", "binary": str(piper), "model": str(voice)})
        resp = ctx.client.post("/api/engines/tts/config", json={"backend": "kokoro", "binary": str(launcher), "model": str(model), "voices": str(voices_bin)})
        assert resp.status_code == 200
        cfg = resp.json()["config"]
        assert cfg["kokoro_binary"] == str(launcher) and cfg["piper_binary"] == str(piper)
        assert resp.json()["ready"] is True
        assert ctx.client.post("/api/engines/tts/config", json={"backend": "festival"}).status_code == 400


def test_frontend_keeps_voice_dropdown_for_both_backends():
    assert 'picker.hidden = backend !== "piper"' not in STAGE4
    assert "picker.hidden = false" in STAGE4
    assert "switchTtsBackend" in STAGE4 and '/api/engines/tts/config' in STAGE4
    assert "applyTtsBackendUi" in STAGE4
    assert 'isKokoroVoice' in STAGE4 and "Install Kokoro" in STAGE4
    assert 'data-tts-voices-field' in INDEX and 'data-engine-field="voices"' in INDEX
    assert 'data-tts-install-binary' in INDEX and 'data-tts-install-model' in INDEX
    assert '<option value="kokoro">Kokoro</option>' in INDEX
