"""Anvil-LLM v1.5.6 (Stage 4c-3): MoE options + cache tuner, update channels, zero-downtime
updates, image engine override note, diffusion component downloads, diffusion server Test."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import __version__
from tests.ggufutil import write_gguf_with_metadata
from tests.test_v155 import APP, INDEX, ROOT, _Isolated
from tests.test_v155_diffusion import _fake_sd, _wait_status, _write

STAGE3 = (ROOT / "frontend" / "js" / "stage3.js").read_text()
RECONNECT = (ROOT / "frontend" / "js" / "reconnect.js").read_text()
CSS = (ROOT / "frontend" / "css" / "styles.css").read_text()


def test_version_156():
    assert __version__ == f"{__version__}"
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text()
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert changelog.index("## v1.5.6\n") < changelog.index("## v1.5.5a\n")


# --------------------------------------------------------------------------------------------
# 1. MoE options
# --------------------------------------------------------------------------------------------
HELP = """
-cmoe,  --cpu-moe                       keep all Mixture of Experts (MoE) weights in the CPU
-ncmoe, --n-cpu-moe N                   keep the Mixture of Experts (MoE) weights of the first N layers in the CPU
--moe-cache-mib N                       GPU cache size in MiB for the MoE experts kept in the CPU
--moe-cache-cpu-share F                 share of the MoE cache misses that the CPU computes
-m,    --model FNAME                    model path
"""


def test_moe_help_parsing_and_args():
    from backend.runner import moe

    flags = moe.parse_help_flags(HELP)
    assert {"--cpu-moe", "-cmoe", "--n-cpu-moe", "--moe-cache-mib", "--moe-cache-cpu-share", "--model"} <= flags
    cfg = {"cpu_moe": True, "n_cpu_moe": 12, "moe_cache_mib": 10000, "moe_cache_cpu_share": 0.5}
    args, skipped = moe.moe_args(cfg, set(), flags=flags, gpu=True)
    # Ben's reference: --cpu-moe --moe-cache-mib 10000 (n-cpu-moe ignored when all experts are on CPU)
    assert args == ["--cpu-moe", "--moe-cache-mib", "10000", "--moe-cache-cpu-share", "0.5"] and not skipped
    # CPU-only host: cache flags skipped (they need VRAM), --cpu-moe still passed.
    args, skipped = moe.moe_args(cfg, set(), flags=flags, gpu=False)
    assert args == ["--cpu-moe"] and any("needs a GPU" in item for item in skipped)
    # Unsupported by an older core: skipped, never passed.
    old = {"--model", "-m", "--cpu-moe", "--n-cpu-moe"}
    args, skipped = moe.moe_args(cfg, set(), flags=old, gpu=True)
    assert args == ["--cpu-moe"] and any("not supported" in item for item in skipped)
    # Extra flags win.
    args, _ = moe.moe_args(cfg, {"-cmoe", "--moe-cache-mib"}, flags=flags, gpu=True)
    assert args == []
    # n-cpu-moe only, default share not passed.
    args, _ = moe.moe_args({"n_cpu_moe": 20, "moe_cache_mib": 4096, "moe_cache_cpu_share": -1}, set(), flags=flags, gpu=True)
    assert args == ["--n-cpu-moe", "20", "--moe-cache-mib", "4096"]


def test_moe_build_command_unchanged_without_moe_settings(monkeypatch, tmp_path):
    from backend.runner import llama, moe
    from backend.runner.base import ServerRuntime

    monkeypatch.setattr(llama, "host_has_gpu", lambda: True)
    monkeypatch.setattr(moe, "help_flags", lambda binary: moe.parse_help_flags(HELP))
    model = tmp_path / "Qwen3-30B-A3B-Q4_K_M.gguf"
    write_gguf_with_metadata(model, {"general.architecture": "qwen3moe"})
    base = dict(id="s1", model=str(model), port=1235, context=16384, status="stopped")
    plain = llama.build_command(Path("/bin/llama-server"), ServerRuntime(**base, config={}))
    assert not any(part.startswith("--moe") or part in {"--cpu-moe", "--n-cpu-moe"} for part in plain)
    cmd = llama.build_command(Path("/bin/llama-server"), ServerRuntime(**base, config={"cpu_moe": True, "moe_cache_mib": 10000}))
    assert "--cpu-moe" in cmd and cmd[cmd.index("--moe-cache-mib") + 1] == "10000"


def test_moe_start_body_and_endpoints(monkeypatch):
    from backend.runner import manager, moe

    body = manager.ServerStartBody(cpu_moe=True, moe_cache_mib=10000, moe_cache_cpu_share=0.9)
    assert body.cpu_moe and body.moe_cache_mib == 10000 and body.moe_cache_cpu_share == 0.9
    assert manager.ServerStartBody().moe_cache_cpu_share == -1.0
    with _Isolated():
        from backend.main import app

        monkeypatch.setattr(moe, "_binary", lambda: None)
        monkeypatch.setattr(moe, "_has_gpu", lambda: False)
        client = TestClient(app)
        data = client.get("/api/moe/flags").json()
        assert set(data["flags"]) == {"cpu_moe", "n_cpu_moe", "moe_cache_mib", "moe_cache_cpu_share"}
        assert data["verified_build"] == "b12774" and data["tuner"]["available"]
        assert "Needs a GPU" in data["flags"]["moe_cache_mib"]["hint"]
        # Tuner refuses clearly on a CPU-only host / without a core.
        res = client.post("/api/moe/tune/srv-a", json={"model": "/tmp/x.gguf"})
        assert res.status_code == 400 and "llama-server" in res.json()["detail"]
        monkeypatch.setattr(moe, "_binary", lambda: Path("/bin/true"))
        monkeypatch.setattr(moe, "help_flags", lambda binary: moe.parse_help_flags(HELP))
        res = client.post("/api/moe/tune/srv-a", json={"model": "/tmp/x.gguf"})
        assert res.status_code == 400 and "needs a GPU" in res.json()["detail"]
        assert client.get("/api/moe/tune/srv-a").json()["state"] == "idle"


def test_moe_tuner_vendored_and_output_parsing(tmp_path):
    from backend.runner import moe

    script = moe.VENDORED_SCRIPT.read_text()
    assert "--moe-cache-mib" in script and "--moe-cache-cpu-share" in script and "def tune(" in script
    assert (moe.VENDORED_SCRIPT.parent / "LICENSE").read_text().startswith("MIT License")
    out = "predicted t/s\n\nrecommended: --moe-cache-mib 10048 --moe-cache-cpu-share 0.8 (23.4 t/s, 19.0 with share 0)\n"
    assert moe.parse_tune_output(out) == {"kind": "recommended", "moe_cache_mib": 10048, "moe_cache_cpu_share": 0.8, "tokens_per_sec": 23.4}
    assert moe.parse_tune_output("all experts fit on CUDA0 (9000 MiB): drop -cmoe")["kind"] == "all-fit"
    body = moe.TuneBody(model="/m/q.gguf", context=16384, threads=8, extra_flags="--flash-attn on --moe-cache-mib 5")
    cmd = moe.tune_command(Path("/bin/llama-server"), body, tmp_path, moe.VENDORED_SCRIPT)
    server = cmd[cmd.index("--") + 1:]
    assert server[:3] == ["/bin/llama-server", "-m", "/m/q.gguf"] and "--cpu-moe" in server
    assert "--flash-attn" in server and "--moe-cache-mib" not in server
    assert cmd[cmd.index("--out") + 1] == str(tmp_path)


def test_moe_frontend_section():
    assert 'id="instance-moe-fieldset"' in APP and "function bindMoeControls" in APP
    assert "isMoeModel(" in APP and '"/api/moe/flags"' in APP and "moe-tune-apply" in APP
    assert "...moeStartFields(server)" in APP and '".moe-fieldset"' in APP


# --------------------------------------------------------------------------------------------
# 3. update channels
# --------------------------------------------------------------------------------------------
def test_update_channels_branch_and_versions():
    from backend.updater import anvil, channels

    assert anvil.parse_version("1.5.7") > anvil.parse_version("1.5.7-beta.2") > anvil.parse_version("1.5.7-beta.1")
    assert anvil.parse_version("1.5.7-beta.1") > anvil.parse_version("1.5.6a") > anvil.parse_version("1.5.5a")
    with _Isolated():
        from backend.main import app

        client = TestClient(app)
        assert client.get("/api/updates/channels").json()["anvil"] == "stable"
        assert anvil.branch() == "main"
        res = client.post("/api/updates/channels", json={"anvil": "beta", "llama": "nightly"})
        assert res.status_code == 200 and set(res.json()["changed"]) == {"anvil", "llama"}
        assert anvil.branch() == "beta" and channels.llama_channel() == "nightly"
        assert client.get("/api/updates/overview").json()["channels"]["anvil"] == "beta"
        assert client.post("/api/updates/channels", json={"anvil": "alpha"}).status_code == 400
        client.post("/api/updates/channels", json={"anvil": "stable"})
        assert anvil.branch() == "main"


def test_llama_nightly_picks_newest_build(monkeypatch):
    from backend.updater import core

    host = {"os": "linux", "arch": "x86_64", "backend": "cpu"}
    releases = [
        {"tag_name": "v1.1.1", "assets": [{"name": "nightly-tag.txt"}]},
        {"tag_name": "b12995", "assets": [{"name": "llama-b12995-bin-ubuntu-x64.tar.gz", "size": 10, "browser_download_url": "https://x/b12995"}]},
        {"tag_name": "b12994", "assets": [{"name": "llama-b12994-bin-ubuntu-x64.tar.gz", "size": 10, "browser_download_url": "https://x/b12994"}]},
    ]

    def handler(request):
        return httpx.Response(200, json=releases)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await core._resolve_nightly(client, "cpu", host=host)

    monkeypatch.setattr(core, "pick_release_asset", lambda assets, **_: next((a for a in assets if a["name"].endswith(".tar.gz")), None))
    build, asset = asyncio.run(run())
    assert build["tag_name"] == "b12995" and asset["browser_download_url"] == "https://x/b12995"


def test_update_channels_frontend_and_readme():
    assert 'id="update-channels-card"' in INDEX and 'data-channel-anvil="beta"' in INDEX and 'data-channel-llama="nightly"' in INDEX
    assert "/api/updates/channels" in STAGE3 and "function applyChannels" in STAGE3
    readme = (ROOT / "README.md").read_text()
    assert "beta" in readme and "Update channels" in readme


# --------------------------------------------------------------------------------------------
# 4. zero-downtime updates
# --------------------------------------------------------------------------------------------
def test_restart_handoff_roundtrip():
    from backend.runner import manager

    with _Isolated():
        manager.write_restart_handoff(["srv-a", "srv-img"])
        assert manager.take_restart_handoff() == {"srv-a", "srv-img"}
        assert manager.take_restart_handoff() == set()  # consumed
        path = manager._handoff_path()
        path.write_text(json.dumps({"at": time.time() - 3600, "ids": ["old"]}))
        assert manager.take_restart_handoff() == set()  # stale


def test_handoff_restores_diffusion_server_with_auto_restore_off(monkeypatch):
    from backend import config as cfg
    from backend import servers_store
    from backend.engines import registry
    from backend.runner import manager

    with _Isolated() as env:
        model = _write(env.models / "sd_xl_base_1.0.safetensors")
        registry.set_config("image", {"binary": str(_fake_sd(env.root))})
        monkeypatch.setattr(cfg, "get_app_settings_light", lambda: {"auto_restore_enabled": False})
        servers_store.upsert_card({"id": "srv-img", "name": "Img", "kind": "diffusion", "model": str(model)})
        servers_store.record_start("srv-img", {"id": "srv-img", "kind": "diffusion", "model": str(model), "name": "Img"})
        try:
            assert asyncio.run(manager.auto_restore_servers()) == []  # no hand-off: auto-restore off wins
            manager.write_restart_handoff(["srv-img"])
            assert asyncio.run(manager.auto_restore_servers()) == ["srv-img"]
        finally:
            with manager._LOCK:
                manager._RUNTIMES.pop("srv-img", None)


def test_restart_event_reaches_telemetry_subscribers():
    from backend.telemetry import collector
    from backend.updater import anvil

    queue = collector.subscribe()
    try:
        assert anvil.announce_restart("update", "1.5.9x") >= 1
        message = queue.get_nowait()
        assert message["__event__"]["type"] == "restarting" and message["__event__"]["to_version"] == "1.5.9x"
    finally:
        collector.unsubscribe(queue)
    main = (ROOT / "backend" / "main.py").read_text()
    assert 'sample.get("__event__")' in main


def test_reconnect_banner_and_nginx_page():
    assert 'from "./reconnect.js"' in APP and 'payload.type === "restarting"' in APP and "noteConnectionLost()" in APP
    assert "export function noteRestarting" in RECONNECT and "window.location.reload()" in RECONNECT
    nginx = (ROOT / "deploy" / "nginx-llm-dash.conf").read_text()
    assert "error_page 502 504 =503 /anvil-restarting.html;" in nginx
    assert (ROOT / "frontend" / "anvil-restarting.html").is_file()
    # every ES module import is version-stamped at serve time
    from backend import asset_versions

    stamped = asset_versions.version_js_imports(APP)
    assert f'from "./reconnect.js?v={asset_versions.asset_version()}"' in stamped


# --------------------------------------------------------------------------------------------
# 5. built-in image engine greyed out while a diffusion server runs
# --------------------------------------------------------------------------------------------
def test_image_engine_override_note():
    assert "Images are being served by ${active.name || active.id}" in STAGE3
    assert "export function imageOverrideServer" in STAGE3 and ".engine-panel.is-overridden .engine-config" in CSS


# --------------------------------------------------------------------------------------------
# 7. diffusion component downloads
# --------------------------------------------------------------------------------------------
def test_component_catalogue_is_complete_and_matches_detection():
    from backend.models import diffusion
    from backend.models import diffusion_components as dc

    for label, _, _, comps in diffusion.ARCHITECTURES:
        for cid, required in comps:
            if required and cid != "llama31":
                assert cid in dc.CATALOGUE, (label, cid)
    for cid, variants in dc.CATALOGUE.items():
        assert sum(1 for v in variants if v.get("default")) == 1, cid
        for v in variants:
            name = Path(v["file"]).name
            assert diffusion.component_for_file(name) == cid, (cid, name)
            assert v["size"] > 100_000_000 and v["file"].endswith((".gguf", ".safetensors"))
            assert "/" in v["repo"] and ".." not in v["file"]
    assert dc.pick_variant("qwen25vl")["id"] == "Q4_K_M"
    assert dc.pick_variant("qwen25vl", "Q8_0")["file"].endswith("Q8_0.gguf")
    assert dc.pick_variant("vae_qwen")["file"] == "split_files/vae/qwen_image_vae.safetensors"
    # umt5 files must not count as T5-XXL for Flux
    assert diffusion.component_for_file("umt5_xxl_fp16.safetensors") == "umt5"


def test_component_download_endpoint(monkeypatch):
    from backend.marketplace import downloads
    from backend.models import diffusion

    calls = []

    async def fake_start(body, *, suffixes=downloads.GGUF_ONLY):
        calls.append((body, suffixes))
        return {"ok": True, "download": {"id": "abc", "status": "downloading", "percent": 0}}

    with _Isolated() as env:
        from backend.main import app

        monkeypatch.setattr(diffusion, "migration_target", lambda: env.models / "diffusion")
        monkeypatch.setattr(downloads, "start_download", fake_start)
        client = TestClient(app)
        comps = client.get("/api/diffusion/components").json()["components"]
        assert comps["vae_qwen"]["server_key"] == "sdVae" and comps["qwen25vl"]["server_key"] == "sdLlm"
        assert comps["qwen25vl"]["variants"][0]["size_human"].endswith("GB")
        res = client.post("/api/diffusion/components/download", json={"component": "vae_qwen"})
        assert res.status_code == 200 and res.json()["download"]["id"] == "abc"
        body, suffixes = calls[-1]
        assert body.repo_id == "Comfy-Org/Qwen-Image" and body.target_folder == str(env.models / "diffusion" / "vae")
        assert ".safetensors" in suffixes
        res = client.post("/api/diffusion/components/download", json={"component": "qwen25vl", "variant": "Q8_0"})
        assert calls[-1][0].target_folder.endswith("text_encoders") and res.json()["variant"] == "Q8_0"
        # already downloaded (right size) -> no new job
        dest = env.models / "diffusion" / "vae" / "Comfy-Org" / "wan_2.1_vae.safetensors"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as fh:
            fh.truncate(253_815_318)
        count = len(calls)
        res = client.post("/api/diffusion/components/download", json={"component": "vae_wan"})
        assert res.json()["already_present"] and len(calls) == count
        assert client.post("/api/diffusion/components/download", json={"component": "llama31"}).status_code == 404
        assert client.post("/api/diffusion/components/download", json={"component": "../x"}).status_code == 400


def test_marketplace_still_gguf_only_and_safetensors_header():
    from fastapi import HTTPException

    from backend.marketplace import downloads

    with pytest.raises(HTTPException):
        downloads.sanitize_repo_path("model.safetensors")
    assert downloads.sanitize_repo_path("a/vae.safetensors", downloads.COMPONENT_SUFFIXES) == "a/vae.safetensors"
    header = (40).to_bytes(8, "little") + b'{"__metadata__":{}}'
    downloads.inspect_safetensors_header(header)
    with pytest.raises(HTTPException):
        downloads.inspect_safetensors_header(b"GGUF\x03\x00\x00\x00\x00\x00")


def test_component_download_frontend():
    assert "function componentDownloadControls" in APP and "Download all missing" in APP
    assert '"/api/diffusion/components/download"' in APP and "function wireComponent" in APP
    assert "no duplicate jobs" in APP


# --------------------------------------------------------------------------------------------
# 8. Test on a diffusion server: no health check, preflight, tiny sd.cpp render
# --------------------------------------------------------------------------------------------
def _start_diffusion(client, env, model, **extra):
    body = {"id": "srv-d", "name": "Qwen Image", "kind": "diffusion", "model": str(model), "model_name": model.name, **extra}
    return client.post("/api/servers/srv-d/start", json=body)


def test_diffusion_test_never_calls_health_check(monkeypatch):
    from backend.engines import registry
    from backend.runner import manager

    class Boom:
        def __init__(self, *a, **k):
            raise AssertionError("diffusion Test must never use the llama-server HTTP health check")

    with _Isolated() as env:
        from backend.main import app

        model = _write(env.models / "sd_xl_base_1.0.safetensors")
        log = env.root / "sd.log"
        monkeypatch.setenv("FAKE_SD_LOG", str(log))
        registry.set_config("image", {"binary": str(_fake_sd(env.root))})
        client = TestClient(app)
        try:
            assert _start_diffusion(client, env, model).status_code == 200
            _wait_status(client, "srv-d", "running")
            monkeypatch.setattr(httpx, "AsyncClient", Boom)
            res = client.post("/api/servers/srv-d/test")
            assert res.status_code == 200, res.text
            data = res.json()
            assert data["kind"] == "diffusion" and data["image"].startswith("data:image/png;base64,")
            argv = json.loads(log.read_text().splitlines()[-1])
            assert argv[argv.index("-W") + 1] == "256" and argv[argv.index("--steps") + 1] == "4"
        finally:
            with manager._LOCK:
                manager._RUNTIMES.pop("srv-d", None)


def test_diffusion_test_blocks_on_missing_components_and_shows_stderr(monkeypatch):
    from backend.engines import registry
    from backend.runner import diffusion, manager
    from backend.runner.base import ServerRuntime

    with _Isolated() as env:
        from backend.main import app

        qwen = env.models / "Qwen-Image-2512-Q3_K_M.gguf"
        write_gguf_with_metadata(qwen, {"general.architecture": "qwen_image"})
        registry.set_config("image", {"binary": str(_fake_sd(env.root))})
        runtime = ServerRuntime(id="srv-q", name="Qwen", kind="diffusion", status="running", model=str(qwen), config={})
        missing = diffusion.missing_components(runtime)
        assert [item["id"] for item in missing] == ["vae_qwen", "qwen25vl"] and all(item["downloadable"] for item in missing)
        with manager._LOCK:
            manager._RUNTIMES["srv-q"] = runtime
        client = TestClient(app)
        try:
            res = client.post("/api/servers/srv-q/test")
            assert res.status_code == 409
            detail = res.json()["detail"]
            assert detail["code"] == "diffusion_missing_components" and "Qwen-Image VAE" in detail["message"]
            # Start runs the same preflight: no fake "Ready" for an unusable server.
            res = client.post("/api/servers/srv-q2/start", json={"kind": "diffusion", "model": str(qwen)})
            item = _wait_status(client, "srv-q2", "error")
            assert "Qwen-Image VAE" in item["error"]
            # With components selected, an sd.cpp failure returns its real stderr.
            vae = _write(env.models / "diffusion" / "vae" / "qwen_image_vae.safetensors")
            llm = _write(env.models / "diffusion" / "text_encoders" / "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf")
            runtime.config = {"sd_vae": str(vae), "sd_llm": str(llm)}
            failing = env.root / "bin" / "sd-fail"
            failing.write_text("#!/bin/sh\necho 'error: tensor qwen_image.vae missing' >&2\nexit 3\n")
            failing.chmod(0o755)
            registry.set_config("image", {"binary": str(failing)})
            res = client.post("/api/servers/srv-q/test")
            assert res.status_code == 502 and "tensor qwen_image.vae missing" in res.json()["detail"]
        finally:
            with manager._LOCK:
                manager._RUNTIMES.pop("srv-q", None)
                manager._RUNTIMES.pop("srv-q2", None)


def test_diffusion_test_frontend():
    assert "async function testDiffusionServer" in APP and "function showDiffusionTestImage" in APP
    assert 'serverKind(server) === "diffusion" ? "Ready" : "Running"' in APP
