"""Anvil-LLM v1.5.7: model picker and Library must still list LLM GGUFs after the 1.5.5 upgrade."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend import __version__
from backend.updater import anvil
from tests.ggufutil import write_gguf_with_metadata
from tests.test_v155 import APP, INDEX, ROOT, _Isolated

# --------------------------------------------------------------------------------------------
# version
# --------------------------------------------------------------------------------------------
def test_version_155a():
    assert __version__ == f"{__version__}"
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text()
    assert f'id="version-pill">v{__version__}' in INDEX
    assert anvil.parse_version("1.5.7") > anvil.parse_version("1.5.5")
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert changelog.index("## v1.5.7\n") < changelog.index("## v1.5.5\n")


# --------------------------------------------------------------------------------------------
# backend: listing must not stall or drop LLM models
# --------------------------------------------------------------------------------------------
def test_describe_info_does_not_reread_pre_155_cache(tmp_path, monkeypatch):
    """A 1.5.4m header cache (no context_meta) must be reusable without opening the GGUF again."""
    from backend import config
    from backend.models import gguf_info

    model = tmp_path / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    write_gguf_with_metadata(model, {"general.architecture": "qwen2", "general.name": "Qwen2.5 7B"})
    stat = model.stat()
    key = f"{model.resolve()}|{float(stat.st_mtime)}|{int(stat.st_size)}"
    entries = {
        key: {
            "metadata": {"general.architecture": "qwen2", "general.name": "Qwen2.5 7B"},
            "template_flags": {},
            "embedding_length": 3584,
            "projection_dim": 0,
            "expert_count": 0,
            "context_length": 32768,
        }
    }
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / gguf_info.CACHE_FILE_NAME).write_text(json.dumps({"format": gguf_info.CACHE_FORMAT, "entries": entries}))
    gguf_info._DISK_CACHE = None
    gguf_info._CACHE.clear()

    def _boom(_path):
        raise AssertionError("must not re-read the GGUF header on first listing after upgrade")

    monkeypatch.setattr(gguf_info, "_header_summary", _boom)
    info = gguf_info.describe_info(model)
    assert info["architecture"] == "qwen2"
    assert info["context_length"] == 32768
    assert isinstance(info["context_meta"], dict)
    assert "context_meta" in (gguf_info._DISK_CACHE or {}).get(key, {})


def test_library_lists_nested_llms_and_survives_a_bad_file():
    with _Isolated() as env:
        from backend.main import app
        from backend.models import scanner

        write_gguf_with_metadata(
            env.models / "LLM" / "unsloth" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            {"general.architecture": "qwen2"},
        )
        write_gguf_with_metadata(
            env.models / "LLM" / "mradermacher" / "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            {"general.architecture": "llama"},
        )
        write_gguf_with_metadata(env.models / "flux1-dev-Q4_K_S.gguf", {"general.architecture": "flux"})
        (env.models / "broken.gguf").write_bytes(b"not a gguf")

        real_describe = scanner.describe_model

        def flaky(path, *args, **kwargs):
            if path.name == "broken.gguf":
                raise OSError("NAS hung")
            return real_describe(path, *args, **kwargs)

        client = TestClient(app)
        client.post("/api/models/folders", json={"path": str(env.models)})
        with mock.patch.object(scanner, "describe_model", flaky):
            models = client.get("/api/models").json()["models"]
        by_name = {item["name"]: item for item in models}
        assert by_name["Qwen2.5-7B-Instruct-Q4_K_M"]["kind"] == "llm"
        assert by_name["Llama-3.2-3B-Instruct-Q4_K_M"]["kind"] == "llm"
        assert by_name["flux1-dev-Q4_K_S"]["kind"] == "diffusion"
        assert "broken" not in by_name
        folders = client.get("/api/models/folders").json()["folders"]
        assert any(item["path"].endswith(str(env.models.resolve())) or item["path"] == str(env.models.resolve()) for item in folders)
        assert folders[0]["model_count"] >= 3


# --------------------------------------------------------------------------------------------
# frontend: picker lists LLMs and resolves a saved id or path
# --------------------------------------------------------------------------------------------
def test_picker_lists_llms_and_resolves_saved_id_or_path():
    assert "function resolveLibraryModel(value)" in APP
    assert "item.id === key || item.path === key" in APP
    src = APP[APP.index("function fillModelSelect("):APP.index("async function loadVersion(")]
    assert "if (!modelFitsServer(model, owner)) return;" in src
    assert "option.value = model.id;" in src
    assert "const previousId = resolved?.id || previous;" in src
    assert "currentModelLabel(previous, owner)" in src
    assert "(unavailable)" in src
    # Folders are requested in parallel and rendered even if /api/models fails.
    refresh = APP[APP.index("async function refreshLibrary("):APP.index("function applyLibraryPayload(")]
    assert 'api("/api/models/folders")' in refresh
    assert "applyLibraryPayload({ models: libraryModels, folders: folderPayload })" in refresh
    apply = APP[APP.index("function applyLibraryPayload("):APP.index("function renderFolderTable(")]
    assert "refreshModelSelects();" in apply
    assert "renderLibraryTable();" in apply


# --------------------------------------------------------------------------------------------
# updater: restart after apply/rollback must not hang on background tasks
# --------------------------------------------------------------------------------------------
def test_schedule_restart_sends_sigterm_then_sigkill(monkeypatch):
    """A hung 'Waiting for background tasks' must not leave the dashboard down after rollback."""
    import signal

    sent: list[tuple[int, int]] = []
    timers: list[object] = []
    later: list[tuple] = []

    class FakeTimer:
        def __init__(self, interval, function, args=None, kwargs=None):
            self.interval = interval
            self.function = function
            self.args = args or ()
            self.kwargs = kwargs or {}
            self.started = False
            timers.append(self)

        def start(self):
            self.started = True

        def fire(self):
            self.function(*self.args, **self.kwargs)

    class FakeLoop:
        def call_later(self, delay, fn, *args):
            later.append((delay, fn, args))

    monkeypatch.setenv("INVOCATION_ID", "test-invocation")
    monkeypatch.delenv("LLM_DASH_NO_SELF_RESTART", raising=False)
    monkeypatch.setattr(anvil.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    monkeypatch.setattr(anvil.os, "getpid", lambda: 4242)
    monkeypatch.setattr(anvil.threading, "Timer", FakeTimer)
    monkeypatch.setattr(anvil.asyncio, "get_running_loop", lambda: FakeLoop())

    assert anvil._schedule_restart(delay=2.0, force_after=8.0) is True
    assert later and later[0][0] == 2.0
    later[0][1](*later[0][2])
    assert sent == [(4242, signal.SIGTERM)]
    assert len(timers) == 1 and timers[0].started and timers[0].interval == 10.0
    timers[0].fire()
    assert sent == [(4242, signal.SIGTERM), (4242, signal.SIGKILL)]

    monkeypatch.delenv("INVOCATION_ID", raising=False)
    assert anvil._schedule_restart() is False
    monkeypatch.setenv("INVOCATION_ID", "test-invocation")
    monkeypatch.setenv("LLM_DASH_NO_SELF_RESTART", "1")
    assert anvil._schedule_restart() is False


def test_latest_code_backup_skips_restored_archives(tmp_path, monkeypatch):
    from backend import config

    backups = tmp_path / "anvil-backups"
    backups.mkdir()
    stale = backups / "anvil-1.5.4m-pre-update-20261204-200015.restored.tar.gz"
    fresh = backups / "anvil-1.5.5-pre-update-20261204-210000.tar.gz"
    stale.write_bytes(b"old")
    fresh.write_bytes(b"new")
    stale.touch()
    import os
    import time

    os.utime(stale, (time.time() + 10, time.time() + 10))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert anvil._latest_code_backup() == fresh


def test_scheduler_loop_is_cancellable():
    import asyncio

    async def _run():
        task = asyncio.create_task(anvil._scheduler_loop(), name="test-scheduler")
        await asyncio.sleep(0.05)
        assert not task.done()
        task.cancel()
        try:
            await asyncio.wait_for(task, timeout=1.0)
        except asyncio.CancelledError:
            pass
        assert task.done()

    asyncio.run(_run())


def test_restart_hardening_is_documented():
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "SIGKILL" in changelog
    dropin = ROOT / "deploy" / "llm-dash.service.d" / "graceful-shutdown.conf"
    assert dropin.is_file()
    assert "TimeoutStopSec=15" in dropin.read_text()
    main = (ROOT / "backend" / "main.py").read_text()
    assert "async def _bounded(step, timeout: float = 3.0)" in main
