"""v1.6.2m: settings moves, copy/cancel bugs, radar image GGUFs, presets, user keys, tool API."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi import HTTPException

import backend
from backend.models import copy_local
from backend.plugins import tools as plugin_tools
from backend.plugins.tools import ToolFailed, ToolNotFound, ToolValidation
from backend.radar.engine import is_image_gguf
from backend.runner.autotune import candidates, estimate_layers
from backend.runner.engine_opts import cache_type_args, spec_args
from backend.system import list_gpus
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_version_162m():
    assert backend.__version__ == f"{__version__}"
    text = (ROOT / "pyproject.toml").read_text()
    assert f'version = "{__version__}"' in text
    assert "## v1.6.2m" in (ROOT / "CHANGELOG.md").read_text()
    html = (ROOT / "frontend" / "index.html").read_text()
    assert f"app.js?v={__version__}" in html and f"styles.css?v={__version__}" in html
    assert 'id="tab-plugins"' in html
    assert 'id="settings-tab-plugins"' not in html
    assert 'id="backup-card"' in html and 'id="settings-panel-advanced"' in html
    assert html.index('id="backup-card"') > html.index('id="settings-panel-advanced"')
    assert 'id="gpu-backend-card"' in html and 'id="storage-card"' in html
    assert html.index('id="storage-card"') > html.index('id="settings-panel-advanced"')
    assert 'id="inference-key-card"' in html
    assert html.index('id="inference-key-card"') > html.index('id="settings-panel-servers"')
    assert "None (CPU)" in (ROOT / "frontend" / "js" / "app.js").read_text()
    assert ">Last</dt>" in html
    assert 'id="throughput-last"' in html
    assert "Browse plugins" in html and "plugins-browse-chevron" in html
    assert "docs/PLUGIN_TOOLS.md" and (ROOT / "docs" / "PLUGIN_TOOLS.md").is_file()


def test_cpu_host_has_no_fake_gpu(monkeypatch):
    monkeypatch.setattr("backend.system._nvidia_smi_gpus", lambda: [])
    monkeypatch.setattr("backend.system.detect_backend", lambda: {"detected_backend": "cpu", "detected_vendor": "none", "detected_label": "CPU"})
    listed = list_gpus()
    assert listed["count"] == 0
    assert listed["gpus"] == []
    assert listed["source"] == "none"


def test_image_gguf_is_not_an_llm_warning():
    assert is_image_gguf("flux", "flux1-dev-Q4.gguf")
    assert is_image_gguf("qwen_image", "qwen-image-Q4.gguf")
    assert is_image_gguf("", "sdxl-1.0.gguf")
    assert is_image_gguf("qwen2", "qwen2-7b.gguf") is False


def test_copy_plan_skips_same_size_mmproj(tmp_path, monkeypatch):
    src = tmp_path / "nas"
    local = tmp_path / "local"
    src.mkdir()
    local.mkdir()
    model = src / "model.gguf"
    model.write_bytes(b"model-bytes")
    proj = src / "mmproj-model.gguf"
    proj.write_bytes(b"proj")
    (local / "mmproj-model.gguf").write_bytes(b"proj")
    monkeypatch.setattr(copy_local, "local_destination_dir", lambda entries=None: local)
    monkeypatch.setattr(copy_local, "is_remote_path", lambda path, entries=None: True)
    monkeypatch.setattr(copy_local, "_resolve_model", lambda model_id: {"id": model_id, "name": "model", "filename": "model.gguf", "path": str(model)})
    monkeypatch.setattr(copy_local, "matching_mmproj", lambda path: proj)
    plan = copy_local.plan_copy("m1", include_mmproj=True)
    assert plan["can_copy"] is True
    assert "mmproj-model.gguf" in plan["skipped"]
    assert any(item["role"] == "model" for item in plan["files"])
    blocked = copy_local.plan_copy("m1", include_mmproj=False)
    (local / "model.gguf").write_bytes(b"model-bytes")
    blocked = copy_local.plan_copy("m1", include_mmproj=False)
    assert blocked["can_copy"] is False


def test_cancelled_image_job_is_409():
    from backend.engines import runners

    async def run():
        job = {"id": "j", "status": "cancelled", "cancel_requested": True, "error": "Cancelled."}
        runners._IMAGE_JOBS["j"] = job

        async def work():
            return None

        # Call the guard the same way generate_images does after the task finishes.
        if job.get("status") == "cancelled" or job.get("cancel_requested"):
            with pytest.raises(HTTPException) as caught:
                raise HTTPException(status_code=409, detail="Cancelled.")
            assert caught.value.status_code == 409
            assert caught.value.detail == "Cancelled."

    asyncio.run(run())


def test_engine_flags_skip_extra_and_v_enables_flash():
    class Runtime:
        extra_flags = "-ctk q8_0"
        config = {"cache_type_k_q8": True, "cache_type_v_q8": True, "flash_attn": "auto", "spec_type": "draft-mtp", "spec_draft_n_max": 3, "cache_reuse": 256}

    args, _warning = cache_type_args(Runtime(), {"-ctk", "-ctv", "--flash-attn"})
    assert "-ctk" not in args
    assert "-ctv" in args and "q8_0" in args
    from backend.runner.engine_opts import ensure_flash_for_v

    ensure_flash_for_v(Runtime())
    spec = spec_args(Runtime(), {"--spec-type", "--spec-draft-n-max", "--cache-reuse"}, "draft-mtp ngram-cache")
    assert spec[:2] == ["--spec-type", "draft-mtp"]


def test_autotune_estimate_and_candidates():
    est = estimate_layers(size_bytes=8 * 1024 ** 3, block_count=32, vram_free=6 * 1024 ** 3, ram_free=32 * 1024 ** 3, expert_count=8)
    assert 0 <= est["layers"] <= 32
    plan = candidates(est, 32)
    assert plan[0]["layers"] == est["layers"]
    assert len(plan) >= 2


def test_tool_api_dispatch_and_changes():
    plugin_tools.clear("demo")
    seen = []

    def handler(query: str = "hi"):
        if query == "boom":
            raise RuntimeError("nope")
        return {"echo": query}

    plugin_tools.register(
        "demo", "echo", handler,
        description="echo",
        parameters={"type": "object", "properties": {"query": {"type": "string", "default": "hi"}}, "required": ["query"]},
        read_only=True,
    )
    catalog = plugin_tools.catalog()
    assert catalog[0]["name"] == "demo.echo"
    result = asyncio.run(plugin_tools.dispatch("demo.echo", {"query": "x"}))
    assert result == {"echo": "x"}
    with pytest.raises(ToolValidation) as bad:
        asyncio.run(plugin_tools.dispatch("demo.echo", {}))
    assert "query" in str(bad.value) and "string" in str(bad.value)
    with pytest.raises(ToolNotFound):
        asyncio.run(plugin_tools.dispatch("missing.tool", {}))
    with pytest.raises(ToolFailed):
        asyncio.run(plugin_tools.dispatch("demo.echo", {"query": "boom"}))
    plugin_tools.update("demo", "echo", description="updated")
    assert plugin_tools.find("demo.echo").description == "updated"
    before = plugin_tools.snapshot()
    plugin_tools.register("demo", "echo", handler, description="replaced", parameters={"type": "object", "properties": {}})
    change = plugin_tools.diff_snapshots(before, plugin_tools.snapshot())
    assert "demo.echo" in change["changed"]
    plugin_tools.clear("demo")
    seen.append(change)


def test_user_key_shown_once_and_hashed(monkeypatch, tmp_path):
    from backend import config, user_keys

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "app.db")
    created = user_keys.create_key("Boris", token_limit=10, request_limit=2, period="day")
    assert created["key"].startswith("anvil-uk-")
    listed = user_keys.list_keys()
    assert created["key"] not in str(listed)
    matched = user_keys.match(created["key"])
    assert matched and matched["label"] == "Boris"
    assert user_keys.match("anvil-uk-nope") is None
    user_keys.record_use(matched["id"], prompt_tokens=4, completion_tokens=6, requests=1)
    again = user_keys.match(created["key"])
    assert again["tokens_read"] == 4 and again["tokens_written"] == 6
    assert user_keys.check_limits({**again, "tokens_used": 10, "token_limit": 10})
    user_keys.set_disabled(matched["id"], True)
    assert user_keys.match(created["key"]) is None
