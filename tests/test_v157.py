"""Anvil-LLM v1.5.7 (Stage 4c-4 Media): image prompt modes, image model picker (Qwen-Image),
img2img (--init-img / --strength, /v1/images/edits), Piper voice uploads, generated-content
cleanup, and the parallel resumable downloads check."""

from __future__ import annotations

import base64
import json
import os
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import __version__
from tests.ggufutil import write_gguf_with_metadata
from tests.test_v155 import INDEX, NODE, ROOT, _Isolated, _run_node
from tests.test_v155_diffusion import _fake_sd, _write

MEDIA_JS = (ROOT / "frontend" / "js" / "media.js").read_text()
APP_JS = (ROOT / "frontend" / "js" / "app.js").read_text()
CSS = (ROOT / "frontend" / "css" / "styles.css").read_text()


def _png(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00" + b"\x00" * 16


def _jpeg(width: int, height: int) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0" + struct.pack(">HBHH", 17, 8, height, width) + b"\x03" + b"\x00" * 9
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


class _Env:
    """Isolated data dir + fake stable-diffusion.cpp for the built-in image engine."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch

    def __enter__(self):
        from backend import config as cfg
        from backend.engines import registry

        self.iso = _Isolated().__enter__()
        self.log = self.iso.root / "sd.log"
        self.monkeypatch.setenv("FAKE_SD_LOG", str(self.log))
        self.monkeypatch.setenv("LLM_DASH_GENERATED_PURGE", "0")
        self.model = self.iso.models / "sd_xl_base_1.0.safetensors"
        _write(self.model)
        registry.set_config("image", {"binary": str(_fake_sd(self.iso.root)), "model": str(self.model)})
        cfg.set_setting("unified_router_enabled", "true")
        from backend.main import app

        self.client = TestClient(app)
        return self

    def calls(self) -> list[list[str]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines() if line.strip()]

    def __exit__(self, *exc):
        self.iso.__exit__(*exc)


def _chat_stub(monkeypatch, reply='<think>let me think</think>\nPrompt: "a majestic iron anvil, forge glow, 35mm, ultra detailed"'):
    from backend.media import enhance

    seen = []

    async def fake_chat(runtime, messages):
        seen.append(messages)
        return reply

    monkeypatch.setattr(enhance, "pick_runtime", lambda preferred="": SimpleNamespace(id="chat1", model_name="qwen3-chat", model="/m/qwen3.gguf", emulated=False))
    monkeypatch.setattr(enhance, "_chat", fake_chat)
    return seen


# --------------------------------------------------------------------------------------------
# version
# --------------------------------------------------------------------------------------------
def test_version_157():
    assert __version__ == f"{__version__}"
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text()
    assert f'id="version-pill">v{__version__}' in INDEX
    assert f"?v={__version__}" in INDEX
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert changelog.index("## v1.5.7\n") < changelog.index("## v1.5.6a\n")
    assert "Anvil-LLM" in (ROOT / "README.md").read_text()


# --------------------------------------------------------------------------------------------
# 1. prompt modes
# --------------------------------------------------------------------------------------------
def test_media_settings_defaults_and_validation(monkeypatch):
    with _Env(monkeypatch) as env:
        data = env.client.get("/api/media/settings").json()
        assert data["prompt_mode"] == "original" and data["api_prompt_mode"] == "original"
        assert data["enhance_enabled"] is True and data["chat_servers"] == []
        assert data["generated_max_mb"] == 15360 and data["generated_max_age_days"] == 30
        assert env.client.post("/api/media/settings", json={"prompt_mode": "wild"}).status_code == 400
        assert env.client.post("/api/media/settings", json={"api_prompt_mode": "advanced"}).status_code == 400
        assert env.client.post("/api/media/settings", json={"generated_max_mb": -5}).status_code == 400
        saved = env.client.post("/api/media/settings", json={"prompt_mode": "advanced", "generated_max_age_days": 7}).json()
        assert saved["prompt_mode"] == "advanced" and saved["generated_max_age_days"] == 7


def test_clean_output_strips_reasoning_labels_and_quotes():
    from backend.media.enhance import clean_output

    assert clean_output('<think>x</think>\n**Prompt:** "a red fox, golden hour"', "fb") == "a red fox, golden hour"
    assert clean_output("reasoning...</think>a cat on a mat, soft light\n\nThis prompt adds lighting.", "fb") == "a cat on a mat, soft light"
    assert clean_output("   ", "fallback") == "fallback"


def test_original_mode_sends_prompt_unchanged(monkeypatch):
    seen = None
    with _Env(monkeypatch) as env:
        seen = _chat_stub(monkeypatch)
        data = env.client.post("/api/engines/image/test", json={"prompt": "an anvil", "size": "256x256", "steps": 2}).json()
        assert data["prompt_mode"] == "original" and data["prompt"] == "an anvil"
        argv = env.calls()[-1]
        assert argv[argv.index("-p") + 1] == "an anvil"
    assert seen == []


def test_enhanced_mode_rewrites_with_chat_model(monkeypatch):
    with _Env(monkeypatch) as env:
        seen = _chat_stub(monkeypatch)
        data = env.client.post("/api/engines/image/test", json={"prompt": "an anvil", "size": "256x256", "steps": 2, "prompt_mode": "enhanced"}).json()
        assert data["prompt"] == "a majestic iron anvil, forge glow, 35mm, ultra detailed"
        assert data["original_prompt"] == "an anvil" and data["enhance_model"] == "qwen3-chat"
        argv = env.calls()[-1]
        assert argv[argv.index("-p") + 1] == data["prompt"]
        assert seen[0][0]["role"] == "system" and seen[0][1]["content"] == "an anvil"


def test_enhancement_switch_off_forces_original(monkeypatch):
    with _Env(monkeypatch) as env:
        seen = _chat_stub(monkeypatch)
        env.client.post("/api/media/settings", json={"enhance_enabled": False})
        data = env.client.post("/api/engines/image/test", json={"prompt": "an anvil", "size": "256x256", "steps": 2, "prompt_mode": "enhanced"}).json()
        assert data["prompt_mode"] == "original" and data["prompt"] == "an anvil"
        assert env.client.post("/api/media/enhance", json={"prompt": "x"}).status_code == 409
        assert seen == []


def test_advanced_mode_uses_edited_prompt_and_enhance_endpoint(monkeypatch):
    with _Env(monkeypatch) as env:
        _chat_stub(monkeypatch)
        rewritten = env.client.post("/api/media/enhance", json={"prompt": "an anvil"}).json()
        assert rewritten["prompt"].startswith("a majestic iron anvil") and rewritten["original"] == "an anvil"
        edited = rewritten["prompt"] + ", blue hour"
        data = env.client.post("/api/engines/image/test", json={"prompt": edited, "original_prompt": "an anvil", "size": "256x256", "steps": 2, "prompt_mode": "advanced"}).json()
        assert data["prompt_mode"] == "advanced" and data["prompt"] == edited and data["original_prompt"] == "an anvil"
        argv = env.calls()[-1]
        assert argv[argv.index("-p") + 1] == edited


def test_enhance_needs_a_chat_server(monkeypatch):
    with _Env(monkeypatch) as env:
        resp = env.client.post("/api/media/enhance", json={"prompt": "an anvil"})
        assert resp.status_code == 503 and "chat model" in resp.json()["detail"]


def test_api_defaults_to_original_even_when_ui_is_enhanced(monkeypatch):
    with _Env(monkeypatch) as env:
        seen = _chat_stub(monkeypatch)
        env.client.post("/api/media/settings", json={"prompt_mode": "enhanced"})
        resp = env.client.post("/v1/images/generations", json={"prompt": "boris photo", "size": "256x256", "steps": 2})
        assert resp.status_code == 200 and set(resp.json()) == {"created", "data"}
        assert resp.json()["data"][0]["revised_prompt"] == "boris photo"
        argv = env.calls()[-1]
        assert argv[argv.index("-p") + 1] == "boris photo"
        assert seen == []
        # API prompt mode setting → enhanced
        env.client.post("/api/media/settings", json={"api_prompt_mode": "enhanced"})
        data = env.client.post("/v1/images/generations", json={"prompt": "boris photo", "size": "256x256", "steps": 2}).json()
        assert data["data"][0]["revised_prompt"].startswith("a majestic iron anvil")
        # per-request override back to original
        data = env.client.post("/v1/images/generations", json={"prompt": "raw", "prompt_mode": "original", "size": "256x256", "steps": 2}).json()
        assert data["data"][0]["revised_prompt"] == "raw"


# --------------------------------------------------------------------------------------------
# 2. image model picker (Qwen-Image-2512 Q3_K_M)
# --------------------------------------------------------------------------------------------
def test_qwen_image_picker_reports_missing_and_wires_companions(monkeypatch):
    with _Env(monkeypatch) as env:
        qwen = env.iso.models / "Qwen-Image-2512-Q3_K_M.gguf"
        write_gguf_with_metadata(qwen, {"general.architecture": "qwen_image"})
        listing = env.client.get("/api/media/image-models").json()
        entry = next(item for item in listing["models"] if item["path"] == str(qwen))
        assert entry["architecture"] == "Qwen-Image"
        assert set(entry["missing"]) == {"Qwen-Image VAE", "Qwen2.5-VL 7B text encoder"}
        assert all(c["downloadable"] for c in entry["components"] if c["required"])
        picked = env.client.post("/api/media/image-model", json={"model": str(qwen)}).json()
        assert picked["selected"] == str(qwen) and len(picked["missing"]) == 2
        # Generating now explains what is missing instead of a cryptic sd.cpp failure.
        resp = env.client.post("/api/engines/image/test", json={"prompt": "x", "size": "256x256", "steps": 1})
        assert resp.status_code == 409
        assert resp.json()["detail"]["code"] == "diffusion_missing_components"
        engines = env.client.get("/api/engines").json()["image"]
        assert engines["ready"] is False and "Qwen2.5-VL" in engines["message"]
        # Companions arrive (e.g. via the Download buttons) → picking again fills them in.
        vae = _write(env.iso.models / "diffusion" / "vae" / "qwen_image_vae.safetensors")
        llm = env.iso.models / "diffusion" / "text_encoders" / "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf"
        write_gguf_with_metadata(llm, {"general.architecture": "qwen2vl"})
        picked = env.client.post("/api/media/image-model", json={"model": str(qwen)}).json()
        assert picked["missing"] == [] and set(picked["filled"]) == {"Qwen-Image VAE", "Qwen2.5-VL 7B text encoder"}
        assert picked["current"]["vae"] == str(vae) and picked["current"]["llm"] == str(llm)
        data = env.client.post("/api/engines/image/test", json={"prompt": "x", "size": "256x256", "steps": 1}).json()
        assert data["model"] == qwen.name
        argv = env.calls()[-1]
        assert argv[argv.index("--diffusion-model") + 1] == str(qwen)
        assert argv[argv.index("--vae") + 1] == str(vae) and argv[argv.index("--llm") + 1] == str(llm)
        # Switching to an SDXL checkpoint clears the Qwen companions.
        picked = env.client.post("/api/media/image-model", json={"model": str(env.model)}).json()
        assert picked["current"]["llm"] == "" and picked["current"]["vae"] == ""
        env.client.post("/api/engines/image/test", json={"prompt": "x", "size": "256x256", "steps": 1})
        argv = env.calls()[-1]
        assert argv[argv.index("-m") + 1] == str(env.model) and "--llm" not in argv


def test_image_model_picker_rejects_non_diffusion(monkeypatch):
    with _Env(monkeypatch) as env:
        llm = env.iso.models / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
        write_gguf_with_metadata(llm, {"general.architecture": "llama"})
        assert env.client.post("/api/media/image-model", json={"model": str(llm)}).status_code == 400
        assert env.client.post("/api/media/image-model", json={"model": "/nope/x.gguf"}).status_code == 404


# --------------------------------------------------------------------------------------------
# 3. img2img
# --------------------------------------------------------------------------------------------
def test_image_header_dimensions_and_fit():
    from backend.media import images

    assert images.dimensions(_png(640, 480)) == (640, 480)
    assert images.dimensions(_jpeg(1200, 800)) == (1200, 800)
    webp = b"RIFF" + b"\0" * 4 + b"WEBPVP8X" + b"\0" * 8 + (1023).to_bytes(3, "little") + (767).to_bytes(3, "little")
    assert images.dimensions(webp) == (1024, 768)
    assert images.fit_size(640, 480) == (640, 512)
    assert images.fit_size(4000, 3000) == (2048, 1536)
    assert images.image_flag("auto", "/m/Qwen-Image-Edit-2509-Q4.gguf") == "--ref-image"
    assert images.image_flag("auto", "/m/sd_xl.safetensors") == "--init-img"
    with pytest.raises(Exception):
        images.decode(base64.b64encode(b"not an image").decode())


def test_img2img_test_box_passes_init_img_and_strength(monkeypatch):
    with _Env(monkeypatch) as env:
        src = "data:image/png;base64," + base64.b64encode(_png(640, 480)).decode()
        data = env.client.post("/api/engines/image/test", json={"prompt": "oil painting", "init_image": src, "strength": 0.4, "steps": 2, "size": ""}).json()
        assert data["mode"] == "img2img" and data["strength"] == 0.4 and data["size"] == "640x512"
        argv = env.calls()[-1]
        assert argv[argv.index("--init-img") + 1].endswith("init.png")
        assert argv[argv.index("--strength") + 1] == "0.4"
        assert argv[argv.index("-W") + 1] == "640" and argv[argv.index("-H") + 1] == "512"
        # an explicit size wins
        data = env.client.post("/api/engines/image/test", json={"prompt": "x", "init_image": src, "size": "256x256", "steps": 1}).json()
        assert data["size"] == "256x256" and data["strength"] == 0.45
        bad = env.client.post("/api/engines/image/test", json={"prompt": "x", "init_image": base64.b64encode(b"hello").decode(), "steps": 1})
        assert bad.status_code == 400


def test_v1_images_edits_multipart_and_json(monkeypatch):
    with _Env(monkeypatch) as env:
        resp = env.client.post(
            "/v1/images/edits",
            files={"image": ("photo.jpg", _jpeg(1024, 1024), "image/jpeg")},
            data={"prompt": "make it snowy", "strength": "0.6", "n": "1", "steps": "3"},
        )
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert {"created", "data"} <= set(payload)
        assert payload["revised_prompt"] == "make it snowy" and payload["strength"] == 0.6
        argv = env.calls()[-1]
        assert argv[argv.index("--init-img") + 1].endswith("init.jpeg") and argv[argv.index("--strength") + 1] == "0.6"
        assert argv[argv.index("--steps") + 1] == "3"
        js = env.client.post("/v1/images/edits", json={"prompt": "x", "image": base64.b64encode(_png(512, 512)).decode(), "image_mode": "reference"})
        assert js.status_code == 200
        argv = env.calls()[-1]
        assert "--ref-image" in argv and "--strength" not in argv
        assert env.client.post("/v1/images/edits", json={"prompt": "x"}).status_code == 400
        assert env.client.post("/v1/images/edits", files={"other": ("a.txt", b"x")}, data={"prompt": "x"}).status_code == 400


# --------------------------------------------------------------------------------------------
# 4. Piper voice uploads
# --------------------------------------------------------------------------------------------
PIPER_CONFIG = {"audio": {"sample_rate": 22050, "quality": "medium"}, "espeak": {"voice": "en-gb"}, "num_speakers": 1,
                "phoneme_id_map": {"_": [0], "a": [14], "ʃʃ": [99]}}
ONNX = b"\x08\x07\x12\x07pytorch" + b"\x00" * (300 * 1024)


def _upload(client, name="en_GB-bencast-medium.onnx", blob=ONNX, config=None, activate=True, overwrite=False):
    start = client.post("/api/engines/tts/voices/upload", json={"filename": name, "size": len(blob), "config": json.dumps(config or PIPER_CONFIG), "overwrite": overwrite})
    if start.status_code != 200:
        return start
    sid = start.json()["upload_id"]
    step = 100 * 1024
    for offset in range(0, len(blob), step):
        resp = client.put(f"/api/engines/tts/voices/upload/{sid}?offset={offset}", content=blob[offset:offset + step], headers={"Content-Type": "application/octet-stream"})
        if resp.status_code != 200:
            return resp
    return client.post(f"/api/engines/tts/voices/upload/{sid}/finish", json={"activate": activate})


def test_voice_upload_validates_installs_and_deletes(monkeypatch):
    from backend.engines import registry, voices

    with _Env(monkeypatch) as env:
        done = _upload(env.client)
        assert done.status_code == 200, done.text
        body = done.json()
        assert body["voice_id"] == "en_GB-bencast-medium"
        dest = voices.models_dir() / "en_GB-bencast-medium.onnx"
        assert dest.read_bytes() == ONNX
        cfg = json.loads((voices.models_dir() / "en_GB-bencast-medium.onnx.json").read_text())
        assert "ʃʃ" not in cfg["phoneme_id_map"]  # multi-codepoint keys stripped for Piper 1.2
        item = next(v for v in body["voices"] if v["id"] == "en_GB-bencast-medium")
        assert item["uploaded"] and item["active"] and item["local"]
        assert registry.get_config("tts")["model"] == str(dest)
        # duplicate name needs Replace
        assert _upload(env.client).status_code == 409
        assert _upload(env.client, overwrite=True).status_code == 200
        # delete
        gone = env.client.delete("/api/engines/tts/voices/en_GB-bencast-medium").json()
        assert gone["was_active"] and not dest.exists()
        assert registry.get_config("tts")["model"] == ""
        assert env.client.delete("/api/engines/tts/voices/en_US-lessac-medium").status_code == 400


def test_voice_upload_rejects_bad_files(monkeypatch):
    with _Env(monkeypatch) as env:
        assert _upload(env.client, config={"hello": 1}).status_code == 400
        assert _upload(env.client, config={"audio": {"sample_rate": 22050}}).status_code == 400
        bad = env.client.post("/api/engines/tts/voices/upload", json={"filename": "x.onnx", "size": len(ONNX), "config": "{not json"})
        assert bad.status_code == 400 and "JSON" in bad.json()["detail"]
        assert _upload(env.client, name="voice.wav").status_code == 400
        assert _upload(env.client, name="../evil.onnx").status_code in (200, 400)  # basename only — never escapes the folder
        assert _upload(env.client, name="en_US-lessac-medium.onnx").status_code == 409
        resp = _upload(env.client, name="fake.onnx", blob=b"PK\x03\x04" + b"\x00" * (300 * 1024))
        assert resp.status_code == 400 and "ONNX" in resp.json()["detail"]
        tiny = env.client.post("/api/engines/tts/voices/upload", json={"filename": "tiny.onnx", "size": 10, "config": json.dumps(PIPER_CONFIG)})
        assert tiny.status_code == 400
        from backend.engines import voices

        assert not any(p.name.startswith("..") for p in voices.models_dir().iterdir())


# --------------------------------------------------------------------------------------------
# 5. generated content cleanup
# --------------------------------------------------------------------------------------------
def test_generated_images_saved_listed_served_and_cleared(monkeypatch):
    with _Env(monkeypatch) as env:
        env.client.post("/api/engines/image/test", json={"prompt": "a saved anvil", "size": "256x256", "steps": 1})
        usage = env.client.get("/api/media/generated").json()
        assert usage["categories"]["images"]["count"] == 1 and usage["total_bytes"] > 0
        recent = env.client.get("/api/media/generated/recent?category=images").json()["items"]
        assert recent[0]["meta"]["prompt"] == "a saved anvil" and recent[0]["meta"]["source"] == "test"
        assert env.client.get(recent[0]["url"]).content.startswith(b"\x89PNG")
        assert env.client.get("/api/media/generated/images/..%2F..%2Fllm_dash.db").status_code == 404
        assert env.client.get("/api/media/generated/secrets/x.png").status_code == 404
        # API images too (default on) — and can be switched off
        env.client.post("/v1/images/generations", json={"prompt": "api", "size": "256x256", "steps": 1})
        assert env.client.get("/api/media/generated").json()["categories"]["images"]["count"] == 2
        env.client.post("/api/media/settings", json={"save_api_generated": False})
        env.client.post("/v1/images/generations", json={"prompt": "api", "size": "256x256", "steps": 1})
        assert env.client.get("/api/media/generated").json()["categories"]["images"]["count"] == 2
        cleared = env.client.post("/api/media/generated/clear", json={"category": "images"}).json()
        assert cleared["removed"] == 2 and cleared["usage"]["total_count"] == 0
        assert env.client.post("/api/media/generated/clear", json={"category": "nope"}).status_code == 400


def test_generated_purge_by_age_and_size(monkeypatch):
    from backend.media import generated

    with _Env(monkeypatch) as env:
        old = generated.save("audio", b"a" * 1000, ext="wav", label="old", meta={"prompt": "old"})
        Path(old["path"]).touch()
        past = time.time() - 40 * 86400
        os.utime(old["path"], (past, past))
        assert generated.purge()["removed"] == 1 and not Path(old["path"]).exists()
        generated.save("scripts", b"s" * 10, ext="txt", label="new")
        assert not Path(old["path"] + ".json").exists()
        # size limit: keep newest under 1 MB
        env.client.post("/api/media/settings", json={"generated_max_mb": 1, "generated_max_age_days": 0})
        first = generated.save("files", b"x" * 700_000, ext="bin", label="first")
        os.utime(first["path"], (time.time() - 100, time.time() - 100))
        second = generated.save("files", b"y" * 700_000, ext="bin", label="second")
        assert not Path(first["path"]).exists() and Path(second["path"]).exists()
        usage = env.client.post("/api/media/generated/purge").json()["usage"]
        assert usage["total_bytes"] <= 1024 * 1024 and usage["max_age_days"] == 0


def test_tts_test_saves_audio(monkeypatch):
    from backend.engines import runners

    async def fake_speak(text, voice=None, response_format="wav", speed=None):
        return b"RIFF....WAVE", "audio/wav"

    monkeypatch.setattr(runners, "speak", fake_speak)
    with _Env(monkeypatch) as env:
        data = env.client.post("/api/engines/tts/test", json={"input": "Chapter one."}).json()
        assert data["saved"].startswith("/api/media/generated/audio/")
        assert env.client.get("/api/media/generated").json()["categories"]["audio"]["count"] == 1


# --------------------------------------------------------------------------------------------
# 6. parallel resumable downloads (Stage 4c-2) are present
# --------------------------------------------------------------------------------------------
def test_parallel_downloads_present_and_configurable():
    from backend.marketplace import downloads

    assert downloads.DEFAULT_CONNECTIONS == 8 and downloads.MAX_CONNECTIONS == 16
    assert callable(downloads._download_parallel) and callable(downloads._adopt_resumable_part)
    pieces = downloads.plan_pieces(100 * 1024 * 1024, 32 * 1024 * 1024)
    assert len(pieces) == 4 and pieces[-1][2] == 100 * 1024 * 1024 - 1
    assert 'id="market-connections"' in INDEX


# --------------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------------
def test_ui_elements_present():
    for needle in ('name="image-prompt-mode" value="original" checked', 'value="enhanced"', 'value="advanced"',
                   'id="image-enhance-enabled"', 'id="image-enhanced-prompt"', 'id="image-api-prompt-mode"',
                   'id="image-model-select"', 'id="image-model-reqs"', 'id="img2img-file"', 'id="img2img-strength"',
                   'id="voice-upload-onnx"', 'id="voice-upload-json"', 'id="audiobook-guide"',
                   'id="generated-card"', 'id="generated-max-mb"', 'id="generated-max-age"', 'id="generated-clear-all"'):
        assert needle in INDEX, needle
    assert 'import { initMedia } from "./media.js"' in APP_JS and "initMedia(" in APP_JS
    assert "/api/diffusion/components/download" in MEDIA_JS  # reuses the v1.5.6 component downloads
    assert ".segmented-option" in CSS and ".generated-recent" in CSS
    assert (ROOT / "docs" / "MEDIA.md").is_file()


@pytest.mark.skipif(not NODE, reason="node not installed")
def test_media_js_helpers():
    out = _run_node(r"""
globalThis.document = { getElementById: () => null, querySelector: () => null, querySelectorAll: () => [] };
const m = await import("./frontend/js/media.js");
const a = m.buildImageRequest({ mode: "advanced", prompt: "cat", enhanced: "a fluffy cat, studio light", size: "512x512", steps: "8" });
const b = m.buildImageRequest({ mode: "original", prompt: "cat", size: "", steps: 4, init: "data:image/png;base64,AA", strength: "0.3" });
const v1 = m.validateVoiceFiles({ name: "en_GB-x-medium.onnx", size: 5e7 }, { name: "en_GB-x-medium.onnx.json" });
const v2 = m.validateVoiceFiles({ name: "en_GB-x-medium.onnx", size: 5e7 }, { name: "other.onnx.json" });
const v3 = m.validateVoiceFiles({ name: "x.wav", size: 5e7 }, { name: "x.onnx.json" });
const label = m.modelOptionLabel({ name: "Qwen-Image-2512-Q3_K_M", size_human: "9.0 GB", architecture: "Qwen-Image", missing: ["Qwen-Image VAE"], current: true });
console.log(JSON.stringify({ a, b, v1, v2, v3, label, size: m.formatBytes(1536 * 1024) }));
""")
    data = json.loads(out.strip().splitlines()[-1])
    assert data["a"] == {"prompt": "a fluffy cat, studio light", "size": "512x512", "steps": 8, "prompt_mode": "advanced", "original_prompt": "cat"}
    assert data["b"]["init_image"].startswith("data:image/png") and data["b"]["strength"] == 0.3 and "size" not in data["b"]
    assert data["v1"] == "" and "doesn't match" in data["v2"] and ".onnx" in data["v3"]
    assert data["label"].startswith("● Qwen-Image-2512-Q3_K_M") and "needs Qwen-Image VAE" in data["label"]
    assert data["size"] == "1.5 MB"
