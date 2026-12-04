"""v1.5.9b regression (Aibackend): image server 'Image' (srv-1796416828917, sd_model_mode auto) switched
from a Wan setup to SD1.5 kept sd_vae=wan_2.1_vae.safetensors and sd_t5xxl=umt5_xxl_fp8_e4m3fn_scaled.
The T5 field flipped auto mode to --diffusion-model, so sd.cpp got no -m and failed with
"get sd version from file failed: ''" (HTTP 502 on Test and /v1/images/generations)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi import HTTPException

from tests.ggufutil import write_gguf_with_metadata
from tests.test_v155 import APP
from tests.test_v155_diffusion import _write
from tests.test_v157 import _Env


def _aibackend(env):
    sd15 = env.iso.models / "engines" / "image" / "models" / "stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf"
    write_gguf_with_metadata(sd15, {})
    wan_vae = _write(env.iso.models / "ComfyUI" / "vae" / "wan_2.1_vae.safetensors")
    _write(env.iso.models / "ComfyUI" / "vae" / "wan2.2_vae.safetensors")
    umt5 = _write(env.iso.models / "ComfyUI" / "text_encoders" / "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    return sd15, wan_vae, umt5


def _runtime(sd15, wan_vae, umt5):
    from backend.runner.base import ServerRuntime

    return ServerRuntime(id="srv-1796416828917", name="Image", model=str(sd15), kind="diffusion",
                         config={"sd_model_mode": "auto", "sd_vae": str(wan_vae), "sd_t5xxl": str(umt5)})


def test_sd15_with_stale_wan_companions_uses_m_and_drops_them(monkeypatch):
    from backend.runner import diffusion

    with _Env(monkeypatch) as env:
        sd15, wan_vae, umt5 = _aibackend(env)
        runtime = _runtime(sd15, wan_vae, umt5)
        argv = diffusion.model_args(runtime)
        assert argv == ["-m", str(sd15)]
        _, ignored = diffusion.plan_model_args(str(sd15), diffusion.settings(runtime))
        assert {item["flag"] for item in ignored} == {"--vae", "--t5xxl"}
        assert "not used by SD1.5" in diffusion.companion_notice(str(sd15), ignored)
        diffusion.preflight(runtime)  # no error, no missing components


def test_server_test_renders_with_m_and_a_notice(monkeypatch):
    from backend.runner import diffusion

    with _Env(monkeypatch) as env:
        sd15, wan_vae, umt5 = _aibackend(env)
        result = asyncio.run(diffusion.run_test(_runtime(sd15, wan_vae, umt5)))
        assert result["ok"] and "Ignored" in result["notice"]
        call = env.calls()[-1]
        assert call[call.index("-m") + 1] == str(sd15)
        assert "--diffusion-model" not in call and "--t5xxl" not in call and "--vae" not in call


def test_builtin_engine_v1_images_with_stale_config(monkeypatch):
    from backend.engines import registry

    with _Env(monkeypatch) as env:
        sd15, wan_vae, umt5 = _aibackend(env)
        registry.set_config("image", {"model": str(sd15), "vae": str(wan_vae), "t5xxl": str(umt5), "model_mode": "auto"})
        res = env.client.post("/v1/images/generations", json={"prompt": "an anvil", "size": "256x256", "steps": 2})
        assert res.status_code == 200, res.text
        assert "Ignored" in res.json().get("notice", "")
        call = env.calls()[-1]
        assert call[call.index("-m") + 1] == str(sd15) and "--t5xxl" not in call


def test_empty_model_path_is_refused_before_sd_cpp():
    from backend.runner import diffusion

    with pytest.raises(HTTPException) as exc:
        diffusion.model_args_for("", {"sd_t5xxl": "/x/umt5.safetensors"})
    assert exc.value.status_code == 400


def test_picker_never_offers_wan_vae_for_sd15(monkeypatch):
    with _Env(monkeypatch) as env:
        sd15, wan_vae, _ = _aibackend(env)
        sd_vae = _write(env.iso.models / "vae" / "vae-ft-mse-840000-ema-pruned.safetensors")
        listing = env.client.get("/api/media/image-models").json()
        entry = next(item for item in listing["models"] if item["path"] == str(sd15))
        vae = next(c for c in entry["components"] if c["id"] == "vae_sd")
        assert str(sd_vae) in vae["matches"]
        assert not [m for m in vae["matches"] if "wan" in Path(m).name.lower()]


def test_split_models_still_split():
    from backend.runner import diffusion

    argv, _ = diffusion.plan_model_args("/m/qwen-image-2512-Q3_K_M.gguf", {"sd_llm": "/m/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf",
                                                                          "sd_vae": "/m/qwen_image_vae.safetensors"})
    assert argv[0] == "--diffusion-model" and "--llm" in argv and "--vae" in argv
    argv, ignored = diffusion.plan_model_args("/m/flux1-dev-Q4_K_S.gguf", {"sd_vae": "/m/wan_2.1_vae.safetensors"})
    assert argv == ["-m", "/m/flux1-dev-Q4_K_S.gguf"] and ignored[0]["flag"] == "--vae"


def test_editor_clears_incompatible_companions_on_model_change():
    assert "function resetIncompatibleCompanions(server, model)" in APP
    assert APP.count("resetIncompatibleCompanions(server, ") >= 3  # definition + assign + editor change
    assert "if (result.notice) showToast(" in APP
