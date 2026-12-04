"""v1.5.9a regression (Aibackend, 22:31): Qwen-Image failed with diffusion_missing_components
"Qwen2.5-VL 7B text encoder (--llm)" although Anvil's own Download button had just put
models/diffusion/text_encoders/mradermacher/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf on disk (and the
picker showed it as found). Companions were only wired when a model was picked/saved, so a
component downloaded afterwards was never used. They are now filled from the library at run time."""

from __future__ import annotations

from pathlib import Path

from tests.ggufutil import write_gguf_with_metadata
from tests.test_v155_diffusion import _write
from tests.test_v157 import _Env

ENCODER_REL = Path("diffusion/text_encoders/mradermacher/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf")


def _setup(env):
    from backend.marketplace import downloads
    from backend.models import diffusion_components as comps

    # The Download button's target and the file Aibackend has must be the same path …
    dest = downloads._dest_path(comps.target_folder("qwen25vl"), "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF",
                                "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf")
    assert Path(dest).resolve() == (env.iso.models / ENCODER_REL).resolve()
    write_gguf_with_metadata(dest, {"general.architecture": "qwen2vl", "general.name": "Qwen2.5-VL-7B-Instruct"})
    qwen = env.iso.models / "unsloth" / "qwen-image-2512-Q3_K_M.gguf"
    write_gguf_with_metadata(qwen, {"general.architecture": "qwen_image"})
    vae = _write(env.iso.models / "diffusion" / "vae" / "qwen_image_vae.safetensors")
    return Path(dest), qwen, vae


def test_scanner_sees_downloaded_encoder_as_text_encoder(monkeypatch):
    from backend.models.scanner import scan_all_models

    with _Env(monkeypatch) as env:
        dest, _, _ = _setup(env)
        item = next(m for m in scan_all_models() if Path(m["path"]).resolve() == dest.resolve())
        assert item["kind"] == "diffusion" and item["diffusion_role"] == "text_encoder"


def test_companions_downloaded_after_picking_are_used(monkeypatch):
    from backend.engines import registry
    from backend.runner import diffusion

    with _Env(monkeypatch) as env:
        dest, qwen, vae = _setup(env)
        # Picked before the downloads finished: no companions saved (exactly Aibackend's state).
        assert diffusion.missing_components_for(str(qwen), {"sd_model_mode": "auto"}) == []
        argv = diffusion.model_args_for(str(qwen), {"sd_model_mode": "auto"})
        assert argv[:2] == ["--diffusion-model", str(qwen)]
        assert argv[argv.index("--llm") + 1] == str(dest) and argv[argv.index("--vae") + 1] == str(vae)
        # An explicit choice still wins.
        other = _write(env.iso.models / "x" / "qwen2.5-vl-other.gguf")
        explicit = diffusion.model_args_for(str(qwen), {"sd_llm": str(other)})
        assert explicit[explicit.index("--llm") + 1] == str(other)
        other.unlink()
        # Built-in engine end to end: /v1/images works right away, no restart or re-save.
        registry.set_config("image", {"model": str(qwen)})
        res = env.client.post("/v1/images/generations", json={"prompt": "an anvil", "size": "256x256", "steps": 2})
        assert res.status_code == 200, res.text
        call = env.calls()[-1]
        assert call[call.index("--llm") + 1] == str(dest)


def test_diffusion_server_preflight_finds_encoder(monkeypatch):
    from backend.runner import diffusion
    from backend.runner.base import ServerRuntime

    with _Env(monkeypatch) as env:
        _, qwen, _ = _setup(env)
        runtime = ServerRuntime(id="srv-img", name="Image", model=str(qwen), kind="diffusion")
        assert diffusion.missing_components(runtime) == []
        diffusion.preflight(runtime)  # no diffusion_missing_components


def test_still_reports_a_truly_missing_component(monkeypatch):
    from backend.runner import diffusion

    with _Env(monkeypatch) as env:
        _, qwen, vae = _setup(env)
        vae.unlink()  # Aibackend also lacks the Qwen-Image VAE: that one must still be reported
        missing = diffusion.missing_components_for(str(qwen), {"sd_model_mode": "auto"})
        assert [m["id"] for m in missing] == ["vae_qwen"]
