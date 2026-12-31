"""v2.0 batch 1: focused checks for the listed fixes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from backend.runner import llama, strata
from backend.runner.base import ServerRuntime
from backend.runner import strata_think_patch as patch
from backend.runner.manager import ServerStartBody, handle_unexpected_exit
from backend import switching
from backend.updater import core


def test_think_patch_only_known_original(tmp_path, monkeypatch):
    original = b"original-frontend"
    patched = b"patched-frontend"
    payload = tmp_path / "payload.py"
    payload.write_bytes(patched)
    monkeypatch.setattr(patch, "PAYLOAD", payload)
    monkeypatch.setattr(patch, "ORIGINAL_MD5", hashlib.md5(original).hexdigest())
    monkeypatch.setattr(patch, "PATCHED_MD5", hashlib.md5(patched).hexdigest())
    target = tmp_path / "serve" / "frontend.py"
    target.parent.mkdir()
    target.write_bytes(original)
    assert patch.patch_file(target) == "patched"
    assert target.read_bytes() == patched
    assert (tmp_path / "serve" / "frontend.py.anvil-think-tag.bak").read_bytes() == original
    assert patch.patch_file(target) == "already"
    other = tmp_path / "other" / "serve" / "frontend.py"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"unknown")
    assert patch.patch_file(other) == "skipped"
    assert other.read_bytes() == b"unknown"
    shipped = Path(patch.__file__).resolve().parents[1] / "vendor" / "strata" / "frontend_v0.2.42_patched.py"
    assert hashlib.md5(shipped.read_bytes()).hexdigest() == "ffb64902a18d0b0596e45be87135ad4e"


def test_find_written_config_skips_choices(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.setattr(strata, "root", lambda: tmp_path / "strata-root")
    install_dir = home / ".local" / "share" / "strata" / "install"
    install_dir.mkdir(parents=True)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    run = install_dir / "strata-model.json"
    run.write_text(json.dumps({"exe": "/opt/strata", "args": ["--model", str(model)]}), encoding="utf-8")
    choices = install_dir / "strata-model.choices.json"
    choices.write_text(json.dumps({"exe": "/opt/strata", "choices": True, "model": str(model)}), encoding="utf-8")
    import os

    os.utime(choices, (run.stat().st_mtime + 20, run.stat().st_mtime + 20))
    assert strata._find_written_config(str(model)) == run


def test_eviction_skips_cpu_and_embedding():
    gpu = ServerRuntime(id="gpu", name="GPU", status="running", model="/m/gpu.gguf", layers=33)
    cpu = ServerRuntime(id="cpu", name="CPU", status="running", model="/m/cpu.gguf", layers=0)
    embed = ServerRuntime(
        id="embed",
        name="Embedding",
        status="running",
        model="/m/bge.gguf",
        layers=33,
        detected_capabilities=["Embedding"],
        enabled_capabilities={"Embedding": True},
    )
    assert switching._skip_vram_evict(cpu)
    assert switching._skip_vram_evict(embed)
    assert not switching._skip_vram_evict(gpu)


def test_intentional_stop_clears_desired_and_crash_hook_ignores_stopping(monkeypatch):
    seen = []
    monkeypatch.setattr("backend.servers_store.set_desired_running", lambda sid, running: seen.append((sid, running)))
    runtime = ServerRuntime(id="evict-me", name="Evict", status="stopping")
    handle_unexpected_exit(runtime, 1)
    assert runtime.status == "stopping"
    from backend.runner import manager

    manager._persist_stop("evict-me")
    assert seen == [("evict-me", False)]


def test_test_llama_build_flags_and_listing(tmp_path, monkeypatch):
    root = tmp_path / "llama-core"
    folder = root / "test-mmproj-vram-swap"
    folder.mkdir(parents=True)
    binary = folder / "llama-server"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setattr(core, "core_root", lambda: root)
    listed = core.list_test_llama_builds()
    assert listed[0]["id"] == "test-mmproj-vram-swap"
    assert "mmproj vram-swap" in listed[0]["label"]
    runtime = ServerRuntime(id="t", model=str(tmp_path / "m.gguf"), extra_flags="--foo")
    runtime.config = {"llama_device": "test-mmproj-vram-swap"}
    extra = llama._test_llama_mmproj_args(runtime, tmp_path / "mmproj.gguf", ["llama-server"])
    assert extra == ["--mmproj-vram-swap", "--no-mmproj-offload"]
    runtime.extra_flags = "--foo"
    assert runtime.extra_flags == "--foo"
    body = ServerStartBody(llama_device="test-mmproj-vram-swap")
    assert body.llama_device == "test-mmproj-vram-swap"


def test_frontend_licence_notes_and_engine_check_strings():
    app = Path("frontend/js/app.js").read_text(encoding="utf-8")
    stage3 = Path("frontend/js/stage3.js").read_text(encoding="utf-8")
    assert "if (!license.loaded) return false;" in app
    assert "loaded: false" in app
    assert "notesPlainText" in stage3
    assert "row.name || row.id" in stage3
    assert "<[^>]+>" in stage3
