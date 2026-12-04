"""Anvil-LLM v1.5.5 items 14 + 15: diffusion servers, diffusion models in the main models folder,
legacy image-model folder + user-triggered migration, architecture + required components."""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.ggufutil import write_gguf_with_metadata
from tests.test_v155 import APP, CSS, MARKET, NODE, NODE_STUBS, _Isolated, _run_node

FAKE_SD = """#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_SD_LOG"], "a") as fh:
    fh.write(json.dumps(args) + "\\n")
out = args[args.index("-o") + 1]
with open(out, "wb") as fh:
    fh.write(b"\\x89PNG\\r\\n\\x1a\\nfake")
"""


def _write(path: Path, data: bytes = b"x" * 64) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _fake_sd(root: Path) -> Path:
    binary = root / "bin" / "sd-cli"
    _write(binary, FAKE_SD.encode())
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return binary


def _library(env) -> dict[str, Path]:
    m = env.models
    files = {
        "llm": m / "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "flux": m / "flux1-dev-Q4_K_S.gguf",
        "sd15": m / "stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
        "sdxl": m / "sd_xl_base_1.0.safetensors",
        "ae": m / "ae.safetensors",
        "clip_l": m / "text_encoders" / "clip_l.safetensors",
        "shard": m / "hf" / "model-00001-of-00004.safetensors",
        "qwen_vl": m / "Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
    }
    write_gguf_with_metadata(files["llm"], {"general.architecture": "llama", "general.name": "Llama 3.2 3B"})
    write_gguf_with_metadata(files["flux"], {"general.architecture": "flux"})
    write_gguf_with_metadata(files["sd15"], {})
    write_gguf_with_metadata(files["qwen_vl"], {"general.architecture": "qwen2vl"})
    for key in ("sdxl", "ae", "clip_l", "shard"):
        _write(files[key])
    return files


# --------------------------------------------------------------------------------------------
# 14: detection in the main models folder
# --------------------------------------------------------------------------------------------
def test_14_classify_diffusion_files():
    from backend.models import diffusion as d

    assert d.classify("flux1-dev-Q4_K_S.gguf", "flux") == "model"
    assert d.classify("qwen-image-Q4_0.gguf", "") == "model"
    assert d.classify("stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf", "") == "model"
    assert d.classify("sd_xl_base_1.0.safetensors") == "model"
    assert d.classify("Deliberate_v3.safetensors") == "model"
    assert d.classify("ae.safetensors") == "vae"
    assert d.classify("qwen_image_vae.safetensors") == "vae"
    assert d.classify("clip_l.safetensors") == "text_encoder"
    assert d.classify("t5xxl_fp16.safetensors") == "text_encoder"
    # LLMs stay LLMs, even with names that mention images or flux-like words.
    assert d.classify("Llama-3.2-3B-Instruct-Q4_K_M.gguf", "llama") == ""
    assert d.classify("Qwen2.5-VL-7B-Instruct-Q8_0.gguf", "qwen2vl") == ""
    assert d.classify("mystery-model.gguf", "") == ""
    # Sharded HF transformer weights are never listed.
    assert not d.is_side_file("model-00001-of-00004.safetensors")
    assert d.is_side_file("sd_xl_base_1.0.safetensors")
    assert not d.is_side_file("sd_xl_base_1.0.safetensors.part")


def test_14_library_lists_diffusion_models_with_kind_and_pill_data():
    with _Isolated() as env:
        from backend.main import app

        files = _library(env)
        client = TestClient(app)
        client.post("/api/models/folders", json={"path": str(env.models)})
        models = {Path(m["path"]).name: m for m in client.get("/api/models").json()["models"]}
        assert "model-00001-of-00004.safetensors" not in models
        assert models[files["llm"].name]["kind"] == "llm"
        assert models[files["qwen_vl"].name]["kind"] == "llm"
        for key in ("flux", "sd15", "sdxl"):
            item = models[files[key].name]
            assert item["kind"] == "diffusion" and item["diffusion_role"] == "model", key
            assert item["capabilities"] == []
        assert models["ae.safetensors"]["diffusion_role"] == "vae"
        assert models["clip_l.safetensors"]["diffusion_role"] == "text_encoder"
        assert models["sd_xl_base_1.0.safetensors"]["name"] == "sd_xl_base_1.0"


def test_14_switching_never_offers_diffusion_models_to_llm_routing():
    from backend import switching

    src = Path(switching.__file__).read_text()
    assert 'item.get("kind") != "diffusion"' in src


# --------------------------------------------------------------------------------------------
# 15: architecture + required components, present / missing
# --------------------------------------------------------------------------------------------
def test_15_architecture_and_components_marked_present_or_missing():
    with _Isolated() as env:
        from backend.main import app

        files = _library(env)
        client = TestClient(app)
        client.post("/api/models/folders", json={"path": str(env.models)})
        models = {Path(m["path"]).name: m for m in client.get("/api/models").json()["models"]}
        flux = models[files["flux"].name]
        assert flux["diffusion_arch"] == "Flux"
        comps = {c["id"]: c for c in flux["diffusion_components"]}
        assert comps["vae_ae"]["present"] and comps["vae_ae"]["matches"] == [str(files["ae"].resolve())]
        assert comps["clip_l"]["present"] and comps["clip_l"]["flag"] == "--clip_l"
        assert comps["t5xxl"]["present"] is False and comps["t5xxl"]["required"] is True
        assert flux["diffusion_missing"] == ["T5-XXL text encoder"]
        assert models[files["sd15"].name]["diffusion_arch"] == "SD1.5"
        sdxl = models[files["sdxl"].name]
        assert sdxl["diffusion_arch"] == "SDXL" and sdxl["diffusion_missing"] == []
        assert all(not c["required"] for c in sdxl["diffusion_components"])
        assert models["ae.safetensors"]["diffusion_component"] == "vae_ae"

        # Marketplace cards: a repo name is enough to show what else it needs.
        req = client.get("/api/models/diffusion/requirements", params={"name": "QuantStack/Qwen-Image-GGUF"}).json()
        assert req["is_diffusion"] and req["architecture"] == "Qwen-Image"
        assert {c["id"]: c["present"] for c in req["components"]} == {"vae_qwen": False, "qwen25vl": True}
        req = client.get("/api/models/diffusion/requirements", params={"name": "bartowski/Llama-3.2-3B-Instruct-GGUF"}).json()
        assert req["is_diffusion"] is False


def test_15_frontend_shows_architecture_and_components():
    for marker in ("function libraryDiffusionDetails(model)", "function renderDiffusionRequirements(box, model",
                   "sd-component-chip is-${item.state}", "needs ${model.diffusion_missing.join"):
        assert marker in APP, marker
    assert "function renderDiffusionInfo(host, info)" in MARKET
    assert "/api/models/diffusion/requirements?" in MARKET
    assert ".sd-component-chip.is-missing" in CSS


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_15_marketplace_detects_diffusion_repos():
    out = _run_node(NODE_STUBS + r"""
const m = await import("./frontend/js/marketplace.js");
const names = ["city96/FLUX.1-dev-gguf", "QuantStack/Qwen-Image-GGUF", "second-state/stable-diffusion-v1-5-GGUF",
  "gpustack/stable-diffusion-xl-base-1.0-GGUF", "bartowski/Llama-3.2-3B-Instruct-GGUF", "unsloth/Qwen3-8B-GGUF"];
console.log(JSON.stringify(names.map((repo_id) => m.looksLikeDiffusionRepo({ repo_id }))));
""")
    assert json.loads(out.strip().splitlines()[-1]) == [True, True, True, True, False, False]


# --------------------------------------------------------------------------------------------
# 14: diffusion servers in the Servers list + /v1/images/generations
# --------------------------------------------------------------------------------------------
def _wait_status(client, server_id, want, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        for item in client.get("/api/servers").json()["servers"]:
            if item["id"] == server_id and item["status"] == want:
                return item
        time.sleep(0.05)
    raise AssertionError(client.get("/api/servers").json())


def test_14_diffusion_server_start_generate_stop(monkeypatch):
    from backend import config as cfg
    from backend.engines import registry
    from backend.runner import manager

    with _Isolated() as env:
        from backend.main import app

        files = _library(env)
        t5 = _write(env.models / "text_encoders" / "t5xxl_fp16.safetensors")
        log = env.root / "sd.log"
        monkeypatch.setenv("FAKE_SD_LOG", str(log))
        registry.set_config("image", {"binary": str(_fake_sd(env.root))})
        cfg.set_setting("unified_router_enabled", "true")
        client = TestClient(app)
        body = {
            "id": "srv-image", "name": "Image", "port": 1234, "kind": "diffusion",
            "model": str(files["flux"]), "model_name": "flux1-dev",
            "sd_steps": 8, "sd_cfg_scale": 1.0, "sd_width": 768, "sd_height": 1000, "sd_sampler": "euler",
            "sd_negative_prompt": "blurry", "sd_vae": str(files["ae"]), "sd_clip_l": str(files["clip_l"]),
            "sd_t5xxl": str(t5),
        }
        try:
            # A llama server on the same port is fine: diffusion servers never bind a port.
            res = client.post("/api/servers/srv-image/start", json=body)
            assert res.status_code == 200, res.text
            item = _wait_status(client, "srv-image", "running")
            assert item["kind"] == "diffusion" and item["endpoint"] == "/v1/images/generations"
            # Diffusion servers are kept out of LLM routing.
            assert manager.running_servers() == []
            assert [r.id for r in manager.diffusion_servers()] == ["srv-image"]
            engines = client.get("/api/engines").json()["image"]
            assert engines["ready"] and engines["servers"][0]["id"] == "srv-image"

            res = client.post("/v1/images/generations", json={"prompt": "a lighthouse", "model": "flux1-dev"})
            assert res.status_code == 200, res.text
            assert set(res.json()) == {"created", "data"} and res.json()["data"][0]["b64_json"]
            argv = json.loads(log.read_text().splitlines()[-1])
            assert argv[:2] == ["--diffusion-model", str(files["flux"])]
            for flag, value in (("--vae", str(files["ae"])), ("--clip_l", str(files["clip_l"])), ("--t5xxl", str(t5)),
                                ("-W", "768"), ("-H", "960"), ("--steps", "8"), ("--cfg-scale", "1"),
                                ("--sampling-method", "euler"), ("-n", "blurry")):
                assert argv[argv.index(flag) + 1] == value, flag
            # Request values still win over server defaults.
            client.post("/v1/images/generations", json={"prompt": "x", "size": "512x512", "steps": 3})
            argv = json.loads(log.read_text().splitlines()[-1])
            assert argv[argv.index("-W") + 1] == "512" and argv[argv.index("--steps") + 1] == "3"

            # Saved + auto-restorable like any server.
            from backend import servers_store

            saved = servers_store.get_config("srv-image")
            assert saved["desired_running"] and saved["start_payload"]["kind"] == "diffusion"

            assert client.post("/api/servers/srv-image/stop").status_code == 200
            assert manager.diffusion_servers() == []
            # Legacy path: with no diffusion server running, the old engine model setting is used.
            legacy_model = _write(env.root / "legacy" / "old-sd15.safetensors")
            registry.set_config("image", {"model": str(legacy_model)})
            res = client.post("/v1/images/generations", json={"prompt": "legacy"})
            assert res.status_code == 200, res.text
            argv = json.loads(log.read_text().splitlines()[-1])
            assert argv[:2] == ["-m", str(legacy_model)]
        finally:
            with manager._LOCK:
                manager._RUNTIMES.pop("srv-image", None)


def test_14_diffusion_server_validation():
    from backend.engines import registry
    from backend.runner import manager

    with _Isolated() as env:
        from backend.main import app

        client = TestClient(app)
        bad = client.post("/api/servers/x/start", json={"kind": "banana", "model": "/tmp/a.gguf"})
        assert bad.status_code == 422
        bad = client.post("/api/servers/x/start", json={"kind": "diffusion", "model": "/tmp/a.gguf", "sd_sampler": "nope"})
        assert bad.status_code == 422
        body = manager.ServerStartBody(kind="image", sd_width=700)
        assert body.kind == "diffusion" and body.sd_width == 640
        assert manager.ServerStartBody().kind == "llama"
        # Missing model file -> error state, never "running".
        registry.set_config("image", {"binary": str(_fake_sd(env.root))})
        try:
            client.post("/api/servers/srv-missing/start", json={"kind": "diffusion", "model": str(env.models / "nope.gguf")})
            item = _wait_status(client, "srv-missing", "error")
            assert "not found" in item["error"]
        finally:
            with manager._LOCK:
                manager._RUNTIMES.pop("srv-missing", None)


def test_14_llm_routing_ignores_running_diffusion_server():
    from fastapi import HTTPException

    from backend.runner import manager
    from backend.runner.base import ServerRuntime
    from backend.runner.router import resolve_runtime

    runtime = ServerRuntime(id="srv-d", kind="diffusion", status="running", model="/m/flux.gguf")
    with manager._LOCK:
        manager._RUNTIMES["srv-d"] = runtime
    try:
        with pytest.raises(HTTPException) as exc:
            resolve_runtime("flux")
        assert exc.value.status_code == 503
    finally:
        with manager._LOCK:
            manager._RUNTIMES.pop("srv-d", None)


# --------------------------------------------------------------------------------------------
# 14: old image-model folder still read + user-triggered migration
# --------------------------------------------------------------------------------------------
def test_14_legacy_image_folder_is_read_and_migrated_on_request():
    from backend import config as cfg
    from backend import servers_store
    from backend.engines import registry

    with _Isolated() as env:
        from backend.main import app

        client = TestClient(app)
        client.post("/api/models/folders", json={"path": str(env.models)})
        legacy = env.data / "engines" / "image" / "models"
        old = _write(legacy / "realisticVisionV60B1_v51HyperVAE-Q8_0.gguf")
        clash = _write(legacy / "dup.safetensors")
        _write(env.models / "diffusion" / "dup.safetensors", b"keep me")
        registry.set_config("image", {"model": str(old)})
        servers_store.upsert_card({"id": "srv-img", "name": "Image", "kind": "diffusion", "model": str(old), "sdVae": ""})
        servers_store.record_start("srv-img", {"id": "srv-img", "kind": "diffusion", "model": str(old)})

        listed = {Path(m["path"]).name: m for m in client.get("/api/models").json()["models"]}
        item = listed[old.name]
        assert item["kind"] == "diffusion" and item["legacy_image_dir"] is True
        assert item["diffusion_arch"] == "SD1.5"
        status = client.get("/api/models/diffusion/legacy").json()
        assert status["count"] == 2 and status["target_dir"] == str((env.models / "diffusion").resolve())
        # Nothing moves until the user asks.
        assert old.exists()

        result = client.post("/api/models/diffusion/migrate").json()
        new = (env.models / "diffusion" / old.name).resolve()
        assert [Path(m["to"]).resolve() for m in result["moved"]] == [new]
        assert result["skipped"][0]["path"] == str(clash)
        assert (env.models / "diffusion" / "dup.safetensors").read_bytes() == b"keep me"
        assert not old.exists() and new.exists()
        assert Path(cfg.get_setting("engine_image_model", "")).resolve() == new
        saved = servers_store.get_config("srv-img")
        assert Path(saved["model"]).resolve() == new and Path(saved["card"]["model"]).resolve() == new
        assert Path(saved["start_payload"]["model"]).resolve() == new
        listed = {Path(m["path"]).name: m for m in result["models"]}
        assert listed[old.name]["legacy_image_dir"] is False and listed[old.name]["kind"] == "diffusion"
        assert client.get("/api/models/diffusion/legacy").json()["count"] == 1  # only the clash remains


def test_14_frontend_diffusion_server_kind_and_pickers():
    for marker in (
        'id="instance-kind"', "Image · Stable Diffusion", 'class="field-full diffusion-fieldset diffusion-only"',
        'id="sd-steps"', 'id="sd-cfg"', 'id="sd-width"', 'id="sd-height"', 'id="sd-sampler"', 'id="sd-negative"',
        "function modelFitsServer(model, server)", "if (!modelFitsServer(model, owner)) return;",
        '["Diffusion", "[D]"]', "DIFFUSION", "Move to main models folder", "/api/models/diffusion/migrate",
        "kind: serverKind(server),", "function applyServerKindLayout(panel, server", "autoFillCompanions(server, model)",
    ):
        assert marker in APP, marker
    # Diffusion settings live in the same shared panel used by both Create and Edit.
    panel = APP[APP.index("function renderInstancePanel("):APP.index("function beginRename(")]
    assert 'id="sd-steps"' in panel and "applyServerKindLayout(panel, server, { creating })" in panel
    assert '.instance-panel[data-kind="diffusion"] .llama-only { display: none !important; }' in CSS
