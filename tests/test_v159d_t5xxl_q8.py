"""v1.5.9d: T5-XXL GGUF Q8_0 is offered next to the full fp16 safetensors, is the default
(and therefore 'Download all missing'), and either file fills the --t5xxl slot for Flux / SD3 / Chroma.

HF verified 2026-12-05: city96/t5-v1_1-xxl-encoder-gguf t5-v1_1-xxl-encoder-Q8_0.gguf is 5,061,584,064 bytes.
sd.cpp accepts a GGUF on --t5xxl; city96's llama.cpp tensor names work since sd.cpp PR #654."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

from tests.test_v155 import _Isolated

ROOT = Path(__file__).resolve().parents[1]

T5_Q8 = "t5-v1_1-xxl-encoder-Q8_0.gguf"
T5_Q8_SIZE = 5_061_584_064
T5_FP16 = "t5xxl_fp16.safetensors"
T5_FP16_SIZE = 9_787_841_024
T5_Q4_SIZE = 2_896_123_072


def test_catalogue_defaults_to_q8_and_matches_huggingface():
    from backend.models import diffusion_components as dc

    default = dc.pick_variant("t5xxl")
    assert default["id"] == "Q8_0"
    assert default["repo"] == "city96/t5-v1_1-xxl-encoder-gguf"
    assert default["file"] == T5_Q8
    assert default["size"] == T5_Q8_SIZE
    assert "recommended for CPU" in default["label"]
    assert "CPU" in default["note"]

    fp16 = dc.pick_variant("t5xxl", "fp16")
    assert fp16["file"] == T5_FP16 and fp16["size"] == T5_FP16_SIZE
    assert fp16["repo"] == "comfyanonymous/flux_text_encoders"
    assert not fp16.get("default")

    q4 = dc.pick_variant("t5xxl", "Q4_K_M")
    assert q4["file"] == "t5-v1_1-xxl-encoder-Q4_K_M.gguf" and q4["size"] == T5_Q4_SIZE

    catalogue = dc.catalogue()["t5xxl"]
    ids = [v["id"] for v in catalogue["variants"]]
    assert ids[0] == "Q8_0" and "fp16" in ids
    assert catalogue["flag"] == "--t5xxl" and catalogue["server_key"] == "sdT5xxl"
    assert next(v for v in catalogue["variants"] if v["id"] == "Q8_0")["default"] is True


def test_either_t5_file_fills_the_slot_for_flux_sd3_and_chroma():
    from backend.models import diffusion as d

    # Name detection: the city96 GGUF is a T5-XXL encoder even with no GGUF architecture yet.
    assert d.component_for_file(T5_Q8) == "t5xxl"
    assert d.component_for_file(T5_FP16) == "t5xxl"
    assert d.classify(T5_Q8) == "text_encoder"
    assert d.classify(T5_Q8, "t5encoder") == "text_encoder"
    assert d.classify(T5_FP16) == "text_encoder"
    assert d.component_for_file("umt5-xxl-encoder-Q8_0.gguf") == "umt5"

    for arch_name, model_name in (("Flux", "flux1-dev-Q4_K_M.gguf"), ("SD3", "sd3.5_medium.safetensors"),
                                  ("Chroma", "chroma-unlocked.safetensors")):
        assert d.architecture_for(model_name) == arch_name
        assert ("t5xxl", True) in d.required_components(model_name)

        for filename in (T5_Q8, T5_FP16):
            files = [{"path": f"/models/text_encoders/{filename}", "diffusion_role": "text_encoder"}]
            info = d.describe_requirements(model_name, available=files)
            t5 = next(c for c in info["components"] if c["id"] == "t5xxl")
            assert t5["present"] and t5["flag"] == "--t5xxl", (arch_name, filename, t5)
            assert t5["matches"] == [f"/models/text_encoders/{filename}"]
            assert "T5-XXL" not in " ".join(info["missing"])


def test_download_all_missing_uses_q8_by_default(monkeypatch):
    from backend.marketplace import downloads
    from backend.models import diffusion, diffusion_components as dc

    calls = []

    async def fake_start(body, *, suffixes=downloads.GGUF_ONLY):
        calls.append(body)
        return {"ok": True, "download": {"id": "t5q8", "status": "downloading", "percent": 0}}

    with _Isolated() as env:
        monkeypatch.setattr(diffusion, "migration_target", lambda: env.models / "diffusion")
        monkeypatch.setattr(downloads, "start_download", fake_start)
        import asyncio

        result = asyncio.run(dc.download_component(dc.ComponentDownloadBody(component="t5xxl")))
    assert result["variant"] == "Q8_0" and result["flag"] == "--t5xxl"
    assert calls[0].repo_id == "city96/t5-v1_1-xxl-encoder-gguf"
    assert calls[0].filename == T5_Q8


def test_frontend_shows_the_choice_and_cpu_recommendation():
    app = (ROOT / "frontend" / "js" / "app.js").read_text()
    assert "sd-variant-select" in app
    assert "componentVariantChoice" in app
    assert "sd-download-note" in app
    assert "defaultVariant(item.id)" in app
    # 'Download all missing' uses the selected / default variant (now Q8_0).
    assert "startComponentDownload(item.id, componentVariantChoice[item.id] || \"\"" in app
