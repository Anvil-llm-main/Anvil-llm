"""v1.5.9a: video-only diffusion models (Wan 2.x T2V/I2V/TI2V, LTX-Video, HunyuanVideo …) are never
offered or run as image models. Reported on Aibackend: picking Wan 2.2 I2V in the image model
picker failed with "[E] Wan 2.2 I2V cannot be run with generate_image(); use generate_video()"."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.ggufutil import write_gguf_with_metadata
from tests.test_v155 import APP, ROOT
from tests.test_v155_diffusion import _write
from tests.test_v157 import _Env

MEDIA_JS = (ROOT / "frontend" / "js" / "media.js").read_text()


@pytest.mark.parametrize("name,arch,family", [
    ("Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", "", "Wan 2.2 I2V"),
    ("wan2.1_t2v_1.3B_fp16.safetensors", "", "Wan 2.1 T2V"),
    ("Wan2.2-TI2V-5B-Q8_0.gguf", "", "Wan 2.2 TI2V"),
    ("model.gguf", "wan", "Wan"),
    ("ltx-video-2b-v0.9.gguf", "", "LTX-Video"),
    ("hunyuan_video_720_fp8.safetensors", "", "HunyuanVideo"),
    ("x.gguf", "hunyuan_video", "HunyuanVideo"),
])
def test_video_models_detected(name, arch, family):
    from backend.models.diffusion import is_video_model, video_family, video_rejection

    assert video_family(name, arch) == family and is_video_model(name, arch)
    assert "video model" in video_rejection(name, arch) and "Pick an image model" in video_rejection(name, arch)


@pytest.mark.parametrize("name,arch", [
    ("Qwen-Image-2512-Q3_K_M.gguf", "qwen_image"), ("sd_xl_base_1.0.safetensors", ""), ("flux1-dev-Q4_K_S.gguf", "flux"),
    ("z_image_turbo-Q8_0.gguf", "z_image"), ("swan-lake-sdxl.safetensors", ""), ("flux1-kontext-dev.gguf", ""),
])
def test_image_models_not_flagged(name, arch):
    from backend.models.diffusion import is_video_model

    assert not is_video_model(name, arch)


def _wan(env) -> Path:
    path = env.iso.models / "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"
    write_gguf_with_metadata(path, {"general.architecture": "wan"})
    return path


def test_picker_lists_video_model_as_unselectable_and_rejects_it(monkeypatch):
    with _Env(monkeypatch) as env:
        wan = _wan(env)
        listing = env.client.get("/api/media/image-models").json()
        entry = next(item for item in listing["models"] if item["path"] == str(wan))
        assert entry["video"] is True and entry["selectable"] is False
        assert entry["note"] == "Video model, not supported for images" and entry["architecture"] == "Wan 2.2 I2V"
        sdxl = next(item for item in listing["models"] if item["path"] == str(env.model))
        assert sdxl["video"] is False and sdxl["selectable"] is True
        res = env.client.post("/api/media/image-model", json={"model": str(wan)})
        assert res.status_code == 400 and "Wan 2.2 I2V video model" in res.json()["detail"]
        # The saved selection is unchanged.
        from backend.engines import registry

        assert registry.get_config("image")["model"] == str(env.model)


def test_saved_video_selection_falls_back_and_says_so(monkeypatch):
    from backend.engines import registry

    with _Env(monkeypatch) as env:
        wan = _wan(env)
        registry.set_config("image", {"model": str(wan)})  # saved by v1.5.7/1.5.8 before the check
        listing = env.client.get("/api/media/image-models").json()
        assert listing["current_is_video"] is True and listing["fallback"] == str(env.model)
        assert "video model" in listing["notice"] and "instead" in listing["notice"]
        status = env.client.get("/api/engines").json()["image"]
        assert status.get("video_model") is True and "video model" in status["message"]
        res = env.client.post("/v1/images/generations", json={"prompt": "an anvil", "size": "256x256", "steps": 2})
        assert res.status_code == 200, res.text
        data = res.json()
        assert "video model" in data["notice"] and env.model.stem in data["notice"]
        argv = env.calls()[-1]
        assert str(env.model) in argv and str(wan) not in argv


def test_saved_video_selection_without_any_image_model(monkeypatch):
    from backend.engines import registry

    with _Env(monkeypatch) as env:
        wan = _wan(env)
        env.model.unlink()
        registry.set_config("image", {"model": str(wan)})
        res = env.client.post("/v1/images/generations", json={"prompt": "an anvil", "size": "256x256", "steps": 2})
        assert res.status_code == 400 and "No image model was found" in res.json()["detail"]
        assert env.calls() == []


def test_v1_images_rejects_a_requested_video_model(monkeypatch):
    with _Env(monkeypatch) as env:
        _wan(env)
        for route in ("/v1/images/generations",):
            res = env.client.post(route, json={"prompt": "x", "model": "Wan2.2-I2V-A14B-HighNoise-Q4_K_M", "size": "256x256"})
            assert res.status_code == 400 and "video model" in res.json()["detail"]
        assert env.calls() == []


def test_image_server_create_rejects_video_model(monkeypatch):
    with _Env(monkeypatch) as env:
        wan = _wan(env)
        res = env.client.post("/api/servers/img-wan/start", json={"name": "Wan", "kind": "diffusion", "model": str(wan)})
        assert res.status_code == 400 and "video model" in res.json()["detail"]
        assert all(item["id"] != "img-wan" or item["status"] != "running" for item in env.client.get("/api/servers").json().get("servers", []))


def test_diffusion_preflight_rejects_saved_video_server(monkeypatch):
    """An image server saved with a video model (auto-restore / Test) fails with the clear message."""
    from fastapi import HTTPException

    from backend.runner import diffusion
    from backend.runner.base import ServerRuntime

    with _Env(monkeypatch) as env:
        wan = _wan(env)
        runtime = ServerRuntime(id="img-old", name="Old", model=str(wan), kind="diffusion")
        with pytest.raises(HTTPException) as exc:
            diffusion.preflight(runtime)
        assert exc.value.status_code == 400 and "video model" in exc.value.detail


def test_ui_marks_video_models_unselectable():
    assert "Video model, not supported for images" in MEDIA_JS and "option.disabled = true" in MEDIA_JS
    assert "imageModels.notice" in MEDIA_JS
    assert 'kind === "diffusion" && model.video_model' in APP and "Video model, not supported for images" in APP
