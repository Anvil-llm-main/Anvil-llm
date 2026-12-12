"""v1.6.2g: plugin Text-to-Speech backends (ctx.register_tts_provider).

A running plugin can register its own TTS engine. It shows up beside Piper and Kokoro, routes
/v1/audio/speech, the engine test box, ctx.tts() and ctx.tts_voices() while selected, and is removed
automatically (with a clean fallback to Piper / Kokoro) when the plugin stops or is disabled.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import struct
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend
from backend import config
from backend.engines import registry, runners, tts_providers, voices
from backend.engines import router as engines_router
from backend.plugins import bridge, manager as pm

v1 = importlib.import_module("backend.runner.router")
ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ID = "fake_voice"
KEY = "plugin:fake_voice"


def _wav(tag: bytes = b"") -> bytes:
    data = b"\x00\x01" * 32 + tag
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 22050, 44100, 2, 16) + b"data" + struct.pack("<I", len(data)) + data


PLUGIN_CODE = '''
import struct
CALLS = []

def _wav(tag):
    data = b"\\x00\\x01" * 32 + tag
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 22050, 44100, 2, 16) + b"data" + struct.pack("<I", len(data)) + data

def setup(ctx):
    def synthesize(text, voice=None, format="wav", speed=None):
        CALLS.append({"text": text, "voice": voice, "format": format, "speed": speed})
        return _wav((voice or "none").encode())

    def list_voices():
        return [{"id": "boris", "label": "Boris", "language": "en-GB"}, {"id": "ada", "label": "Ada"}, "plain"]

    ctx.register_tts_provider("Fake Voice", synthesize, list_voices=list_voices, default_voice="boris")
'''


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_PATH", data / "llm_dash.db")
    monkeypatch.setenv("LLM_DASH_ENGINES_DIR", str(tmp_path / "engines"))
    monkeypatch.setattr(pm.PluginManager, "licence_is_pro", staticmethod(lambda: True))
    tts_providers.clear()
    yield tmp_path
    tts_providers.clear()


def _plugin_folder(root: Path, perms=("speech",)) -> Path:
    folder = root / "plugins" / PLUGIN_ID
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text(json.dumps({
        "id": PLUGIN_ID, "name": "Fake Voice", "version": "1.0.0", "description": "test TTS plugin",
        "author": "tests", "anvil_min": "1.6.2", "tier": "free", "entry": "backend.py",
        "requires": [], "permissions": list(perms),
    }))
    (folder / "backend.py").write_text(PLUGIN_CODE)
    return folder


def _manager(root: Path, perms=("speech",)) -> pm.PluginManager:
    mgr = pm.PluginManager()
    rec = mgr._read_record(_plugin_folder(root, perms), "builtin")
    assert rec.manifest, rec.manifest_error
    rec.enabled = True
    mgr.records[rec.id] = rec
    return mgr


def _run(coro):
    return asyncio.run(coro)


def _calls(mgr):
    return mgr.records[PLUGIN_ID]._module.CALLS


# ------------------------------------------------------------------------------------- version
def test_version_162g():
    assert backend.__version__ == "1.6.2g"
    assert 'version = "1.6.2g"' in (ROOT / "pyproject.toml").read_text()
    assert "## v1.6.2g" in (ROOT / "CHANGELOG.md").read_text()
    assert "register_tts_provider" in (ROOT / "CHANGELOG.md").read_text()
    html = (ROOT / "frontend" / "index.html").read_text()
    assert "app.js?v=1.6.2g" in html and "styles.css?v=1.6.2g" in html
    assert '"version": "1.6.2g"' in (ROOT / "README.md").read_text()


# ------------------------------------------------------------------------------------- registry unit tests
def test_keys_never_collide_with_builtin_backends(env):
    assert tts_providers.make_key("chatterbox_tts") == "plugin:chatterbox_tts"
    assert tts_providers.make_key("chatterbox_tts", "chatterbox_tts") == "plugin:chatterbox_tts"
    assert tts_providers.make_key("x", "Second One") == "plugin:x:second_one"
    for key in ("piper", "kokoro"):
        assert not tts_providers.is_plugin_key(key)
        assert tts_providers.get(key) is None


def test_register_lists_backend_and_unregister_owner(env):
    key = tts_providers.register("p1", "One", lambda text: _wav())
    tts_providers.register("p1", "One B", lambda text: _wav(), provider_id="b")
    tts_providers.register("p2", "Two", lambda text: _wav())
    ids = [item["id"] for item in registry.tts_backends()]
    assert ids[:2] == ["piper", "kokoro"]
    assert {key, "plugin:p1:b", "plugin:p2"} <= set(ids)
    assert sorted(tts_providers.unregister_owner("p1")) == ["plugin:p1", "plugin:p1:b"]
    assert [item["id"] for item in registry.tts_backends()] == ["piper", "kokoro", "plugin:p2"]


def test_register_rejects_non_callable(env):
    with pytest.raises(TypeError):
        tts_providers.register("p", "Bad", "nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tts_providers.register("p", "Bad", lambda t: b"x", list_voices="nope")  # type: ignore[arg-type]


def test_select_plugin_backend_requires_registered_provider(env):
    with pytest.raises(ValueError):
        registry.set_config("tts", {"backend": "plugin:missing"})
    with pytest.raises(ValueError):
        registry.set_config("tts", {"backend": "espeak"})
    tts_providers.register("p", "P", lambda t: _wav())
    cfg = registry.set_config("tts", {"backend": "plugin:p"})
    assert registry.tts_backend() == "plugin:p"
    assert cfg["active_backend"] == "plugin:p"
    assert cfg["backend"] == "piper"  # built-in paths stay scoped to Piper


def test_fallback_keeps_saved_choice_and_previous_builtin(env):
    registry.set_config("tts", {"backend": "kokoro"})
    tts_providers.register("p", "P", lambda t: _wav())
    registry.set_config("tts", {"backend": "plugin:p"})
    assert registry.tts_backend() == "plugin:p"
    tts_providers.unregister_owner("p")
    assert registry.tts_backend() == "kokoro"  # falls back to the built-in backend used before
    assert registry.saved_tts_backend() == "plugin:p"  # saved choice kept for when the plugin comes back
    status = registry.engine_status("tts")
    assert status["fallback"] is True and status["plugin_backend"] is False
    assert "plugin:p" in status["message"] and "Kokoro" in status["message"]
    tts_providers.register("p", "P", lambda t: _wav())
    assert registry.tts_backend() == "plugin:p"  # re-enabled plugin is used again automatically


def test_fallback_defaults_to_piper(env):
    config.set_setting("engine_tts_backend", "plugin:gone")
    assert registry.tts_backend() == "piper"
    assert registry.get_config("tts")["backend"] == "piper"
    assert registry.engine_status("tts")["fallback"] is True


def test_engine_status_ready_for_plugin_backend_without_piper_binary(env):
    tts_providers.register("p", "Plug", lambda t: _wav(), list_voices=lambda: ["a", "b"])
    registry.set_config("tts", {"backend": "plugin:p"})
    assert registry.find_binary("tts") is None
    status = registry.engine_status("tts")
    assert status["ready"] is True and status["plugin_backend"] is True
    assert status["backend"] == "plugin:p" and status["backend_label"] == "Plug"
    assert status["can_install_binary"] is False and status["can_download_model"] is False
    assert "Plug" in status["message"]
    listing = engines_router.list_engines()["tts"]
    assert [v["id"] for v in listing["voices"]] == ["a", "b"]
    assert any(b["id"] == "plugin:p" and b["plugin"] for b in listing["backends"])


def test_voices_payload_and_select_voice(env):
    tts_providers.register("p", "Plug", lambda t: _wav(), list_voices=lambda: [{"id": "a"}, {"id": "b", "label": "Bee"}], default_voice="a")
    registry.set_config("tts", {"backend": "plugin:p"})
    payload = voices.voices_payload()
    assert payload["backend"] == "plugin:p" and payload["active"] == "a" and payload["plugin"] is True
    result = voices.start_select_voice("b")
    assert result["status"] == "ready" and result["voice_id"] == "b"
    assert voices.voices_payload()["active"] == "b"
    assert tts_providers.selected_voice("plugin:p") == "b"


def test_speak_routes_through_provider_with_kwargs_filtering(env):
    seen = {}

    def synth(text, voice=None):  # no format / speed params: must not get them
        seen.update(text=text, voice=voice)
        return _wav()

    tts_providers.register("p", "P", synth, default_voice="d1")
    registry.set_config("tts", {"backend": "plugin:p"})
    audio, media = _run(runners.speak("hello", voice="default", speed=1.2))
    assert media == "audio/wav" and audio.startswith(b"RIFF")
    assert seen == {"text": "hello", "voice": "d1"}


def test_speak_async_provider_and_tuple_result(env):
    async def synth(text, voice=None, format="wav", speed=None):
        return (b"ID3fakeaudio", "audio/mpeg")

    tts_providers.register("p", "P", synth)
    registry.set_config("tts", {"backend": "plugin:p"})
    assert _run(runners.speak("hi", response_format="mp3")) == (b"ID3fakeaudio", "audio/mpeg")


def test_provider_errors_become_502(env):
    from fastapi import HTTPException

    def boom(text, **kwargs):
        raise RuntimeError("worker crashed")

    tts_providers.register("p", "P", boom)
    registry.set_config("tts", {"backend": "plugin:p"})
    with pytest.raises(HTTPException) as err:
        _run(runners.speak("hi"))
    assert err.value.status_code == 502 and "worker crashed" in err.value.detail
    tts_providers.register("p", "P", lambda text: b"")
    with pytest.raises(HTTPException) as err:
        _run(runners.speak("hi"))
    assert err.value.status_code == 502


def test_speak_without_plugin_still_needs_builtin_engine(env):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as err:
        _run(runners.speak("hi"))
    assert err.value.status_code == 503  # unchanged Piper path, no plugin involved


def test_bad_list_voices_does_not_crash(env):
    def bad():
        raise RuntimeError("nope")

    provider = tts_providers.get(tts_providers.register("p", "P", lambda t: _wav(), list_voices=bad))
    assert tts_providers.voices(provider) == []
    assert _run(tts_providers.voices_async(provider)) == []


# ------------------------------------------------------------------------------------- full plugin lifecycle
def test_plugin_lifecycle_routes_everything_and_falls_back(env, monkeypatch):
    mgr = _manager(env)
    _run(mgr._load(PLUGIN_ID))
    rec = mgr.records[PLUGIN_ID]
    assert rec.state == "running", rec.error
    assert KEY in [b["id"] for b in registry.tts_backends()]

    registry.set_config("tts", {"backend": KEY})
    assert registry.tts_backend() == KEY

    # ctx.tts() / ctx.tts_voices() (what Telegram and other plugins use)
    ctx = rec.ctx
    audio = _run(ctx.tts("Hello Telegram"))
    assert audio.startswith(b"RIFF") and audio.endswith(b"boris")
    assert _calls(mgr)[-1]["text"] == "Hello Telegram"
    vs = _run(ctx.tts_voices())
    assert [v["id"] for v in vs] == ["boris", "ada", "plain"]
    assert vs[0]["active"] is True and vs[0]["backend"] == KEY and vs[0]["language"] == "en-GB"
    assert bridge.tts_voices()[1]["name"] == "Ada"

    # POST /v1/audio/speech
    saved = []
    monkeypatch.setattr(v1, "_require_enabled", lambda: None)
    from backend.media import service

    monkeypatch.setattr(service, "save_audio", lambda *a, **k: saved.append(k) or None)
    app = FastAPI()
    app.include_router(v1.router, prefix="/v1")
    app.dependency_overrides[v1.require_inference_key] = lambda: None
    client = TestClient(app)
    res = client.post("/v1/audio/speech", json={"input": "From the API", "voice": "ada"})
    assert res.status_code == 200, res.text
    assert res.content.endswith(b"ada") and res.headers["content-type"].startswith("audio/wav")
    assert _calls(mgr)[-1]["voice"] == "ada" and saved and saved[-1]["source"] == "api"

    # engine test box
    data = _run(engines_router.test_tts(engines_router.SpeechTestBody(input="Test box")))
    assert data["media_type"] == "audio/wav" and data["bytes"] > 44
    assert _calls(mgr)[-1]["text"] == "Test box"

    # disable: provider removed, clean fallback to Piper, no crash
    _run(mgr._unload(PLUGIN_ID))
    assert tts_providers.get(KEY) is None
    assert KEY not in [b["id"] for b in registry.tts_backends()]
    assert registry.tts_backend() == "piper"
    assert registry.saved_tts_backend() == KEY
    status = engines_router.list_engines()["tts"]
    assert status["fallback"] is True and status["ready"] is False
    res = client.post("/v1/audio/speech", json={"input": "after disable"})
    assert res.status_code == 503  # Piper isn't installed in the test box: clean 503, not a crash

    # re-enable: back in the picker and active again (saved choice kept)
    _run(mgr._load(PLUGIN_ID))
    assert registry.tts_backend() == KEY
    _run(mgr._unload(PLUGIN_ID))


def test_reload_re_registers_once(env):
    mgr = _manager(env)
    _run(mgr._load(PLUGIN_ID))
    # what PluginManager.reload() does (unload, re-read, load) without needing the real plugin roots
    _run(mgr._unload(PLUGIN_ID))
    assert tts_providers.all_providers() == []
    _run(mgr._load(PLUGIN_ID))
    _run(mgr._load(PLUGIN_ID))  # already running: no double registration
    assert [p.key for p in tts_providers.all_providers()] == [KEY]
    _run(mgr._unload(PLUGIN_ID))
    assert tts_providers.all_providers() == []


def test_failed_setup_leaves_no_provider(env):
    folder = _plugin_folder(env)
    (folder / "backend.py").write_text(PLUGIN_CODE + "\n    raise RuntimeError('setup broke')\n")
    mgr = pm.PluginManager()
    rec = mgr._read_record(folder, "builtin")
    rec.enabled = True
    mgr.records[rec.id] = rec
    _run(mgr._load(PLUGIN_ID))
    assert rec.state == "failed"
    assert tts_providers.get(KEY) is None


def test_register_needs_no_permission(env):
    mgr = _manager(env, perms=())
    _run(mgr._load(PLUGIN_ID))
    assert mgr.records[PLUGIN_ID].state == "running", mgr.records[PLUGIN_ID].error
    assert tts_providers.get(KEY) is not None
    _run(mgr._unload(PLUGIN_ID))


def test_nested_ctx_tts_inside_provider_does_not_recurse(env):
    calls = []

    async def synth(text, voice=None, format="wav", speed=None):
        calls.append(text)
        if len(calls) > 3:
            raise AssertionError("recursed")
        # a provider that (wrongly) calls back into Anvil TTS gets the built-in engine, not itself
        try:
            await runners.speak("inner")
        except Exception:  # noqa: BLE001  - Piper not installed here
            pass
        return _wav()

    tts_providers.register("p", "P", synth)
    registry.set_config("tts", {"backend": "plugin:p"})
    audio, _ = _run(runners.speak("outer"))
    assert audio.startswith(b"RIFF") and calls == ["outer"]


def test_frontend_lists_plugin_backends():
    js = (ROOT / "frontend" / "js" / "stage4.js").read_text()
    assert "applyTtsBackendChoices" in js and "isPluginBackend" in js
    assert "tts.backends" in js
