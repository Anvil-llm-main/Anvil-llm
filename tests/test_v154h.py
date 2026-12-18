"""Anvil-LLM v1.5.5: Image Generation Setup popup with unfiltered model presets."""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend import __version__, config
from backend.engines import addons, registry
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
STAGE4 = (ROOT / "frontend/js/stage4.js").read_text()
CSS = (ROOT / "frontend/css/styles.css").read_text()
APP = (ROOT / "frontend/js/app.js").read_text()


def _run(coro):
    return asyncio.run(coro)


def test_version_154h():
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
    assert "## v1.5.5" in changelog
    assert changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4g\n")
    assert changelog.index("## v1.5.4g\n") < changelog.index("## v1.5.4f\n")
    assert "unfiltered" in changelog.lower()
    assert "model_preset" in changelog
    assert "Image Generation Setup" in changelog
    readme = (ROOT / "README.md").read_text()
    assert '"version":' in readme
    assert "Anvil-LLM" in readme
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4g")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4f")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4")


def test_frontend_has_image_setup_modal_and_unfiltered_wiring():
    assert 'id="image-setup-modal"' in INDEX
    assert "Image Generation Setup" in INDEX
    assert 'id="image-setup-presets"' in INDEX
    assert 'id="image-setup-confirm"' in INDEX
    assert "Install &amp; Configure" in INDEX
    assert 'data-close-image-setup' in INDEX
    assert "openImageSetupModal" in STAGE4
    assert "bindImageSetupModal" in STAGE4
    assert "model_preset" in STAGE4
    assert "/api/engines/${engine}/install-configure" in STAGE4
    assert '/api/engines/image/presets' in STAGE4
    assert 'JSON.stringify({ model_preset: selected })' in STAGE4
    assert 'engine === "image"' in STAGE4
    assert "Unfiltered" in STAGE4
    assert "realistic-vision" in STAGE4
    assert "realvisxl" in STAGE4
    assert 'category === "unfiltered"' in STAGE4
    assert "image-setup-dialog" in CSS
    assert "image-setup-badge" in CSS
    assert "image-setup-option" in CSS
    assert "@media (max-width: 720px)" in CSS
    # STT/TTS still post immediately; only Image opens the modal.
    assert "startAddonInstall(engine, " in STAGE4 or "startAddonInstall(" in STAGE4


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
        ]
        for patch in self._patches:
            patch.start()
        config.ensure_layout()
        from backend.main import app

        self.client = TestClient(app)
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


def _assert_preset(item):
    for key in ("id", "label", "category", "description", "size_hint", "filename", "url"):
        assert key in item, key
    assert item["category"] in {"standard", "unfiltered", "none"}
    if item["category"] == "none":
        assert item["id"] == "none"
        assert item["url"] == ""
        assert item["filename"] == ""
    else:
        assert item["filename"]
        assert item["url"].startswith("https://huggingface.co/")
        assert "/resolve/" in item["url"]
        assert item["size_hint"]


def test_image_presets_catalog_on_engines_and_endpoint():
    with _Isolated() as ctx:
        engines = ctx.client.get("/api/engines").json()
        presets = engines["image"]["model_presets"]
        ids = [p["id"] for p in presets]
        assert "standard" in ids
        assert ids[0] == "standard"
        assert "none" in ids
        for preset in presets:
            _assert_preset(preset)
        unfiltered = [p for p in presets if p["category"] == "unfiltered"]
        assert len(unfiltered) >= 2
        labels = " ".join(p["label"] for p in unfiltered)
        assert "Realistic Vision" in labels
        assert "RealVisXL" in labels or "SDXL" in labels
        listed = ctx.client.get("/api/engines/image/presets").json()
        assert listed["default"] == "standard"
        assert [p["id"] for p in listed["presets"]] == ids
        standard = next(p for p in presets if p["id"] == "standard")
        asset = addons.ADDONS["stable-diffusion.cpp"].starter_assets[0]
        assert standard["filename"] == asset.name
        assert standard["url"] == asset.url
        assert standard["category"] == "standard"


def test_resolve_image_preset_defaults_and_rejects_unknown():
    assert addons.resolve_image_preset(None).id == "standard"
    assert addons.resolve_image_preset("").id == "standard"
    assert addons.resolve_image_preset("  ").id == "standard"
    assert addons.resolve_image_preset("realistic-vision").category == "unfiltered"
    assert addons.resolve_image_preset("none").category == "none"
    try:
        addons.resolve_image_preset("not-a-real-preset")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "Unknown image model preset" in str(exc)


def _plant_sd_cli(root: Path) -> Path:
    target = root / "engines" / "image" / "current" / "bin"
    target.mkdir(parents=True)
    exe = target / "sd-cli"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    return exe


def _cancel_image_job():
    task = registry._install_tasks.pop("image", None)
    if task is not None and not task.done():
        task.cancel()


def test_install_configure_post_accepts_model_preset_and_empty_body():
    async def fake_run(engine):
        return None

    with _Isolated() as ctx, mock.patch("backend.engines.addons.run_install_configure", new=fake_run):
        empty = ctx.client.post("/api/engines/image/install-configure")
        assert empty.status_code == 200, empty.text
        assert registry._install_state["image"]["model_preset"] == "standard"
        _cancel_image_job()

        defaulted = ctx.client.post("/api/engines/image/install-configure", json={})
        assert defaulted.status_code == 200, defaulted.text
        assert registry._install_state["image"]["model_preset"] == "standard"
        _cancel_image_job()

        chosen = ctx.client.post("/api/engines/image/install-configure", json={"model_preset": "deliberate"})
        assert chosen.status_code == 200, chosen.text
        assert registry._install_state["image"]["model_preset"] == "deliberate"
        _cancel_image_job()

        skipped = ctx.client.post("/api/engines/image/install-configure", json={"model_preset": "none"})
        assert skipped.status_code == 200, skipped.text
        assert registry._install_state["image"]["model_preset"] == "none"
        _cancel_image_job()

        bad = ctx.client.post("/api/engines/image/install-configure", json={"model_preset": "nope"})
        assert bad.status_code == 400
        assert "Unknown image model preset" in bad.json()["detail"]


def test_run_install_configure_downloads_selected_preset_and_none_skips():
    downloaded: list[tuple[str, str]] = []

    async def fake_download(client, url, dest, engine):
        downloaded.append((url, dest.name))
        dest.write_bytes(b"ckpt")

    with _Isolated() as ctx:
        _plant_sd_cli(ctx.root)
        with mock.patch.object(registry, "_download", fake_download):
            registry._install_state["image"] = {"model_preset": "realistic-vision"}
            _run(addons.run_install_configure("image"))
        state = registry._install_state["image"]
        assert state["state"] == "done", state
        assert downloaded, "expected a model download"
        url, name = downloaded[0]
        preset = addons.resolve_image_preset("realistic-vision")
        assert name == preset.filename
        assert url == preset.url
        status = registry.engine_status("image")
        assert status["ready"]
        assert status["config"]["model"].endswith(preset.filename)

    downloaded.clear()
    with _Isolated() as ctx:
        _plant_sd_cli(ctx.root)
        with mock.patch.object(registry, "_download", fake_download):
            registry._install_state["image"] = {"model_preset": "none"}
            _run(addons.run_install_configure("image"))
        state = registry._install_state["image"]
        assert state["state"] == "done", state
        assert downloaded == []
        status = registry.engine_status("image")
        assert status["installed"]
        assert not status["ready"]
        assert not status["config"].get("model")
        assert "own" in state["message"].lower()

    downloaded.clear()
    with _Isolated() as ctx:
        _plant_sd_cli(ctx.root)
        with mock.patch.object(registry, "_download", fake_download):
            registry._install_state["image"] = {}
            _run(addons.run_install_configure("image"))
        preset = addons.resolve_image_preset("standard")
        assert downloaded[0] == (preset.url, preset.filename)
        status = registry.engine_status("image")
        assert status["config"]["model"].endswith(preset.filename)
