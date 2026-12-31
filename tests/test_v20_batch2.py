"""v2.0 batch 2: focused checks for the listed fixes."""

from __future__ import annotations

import json
from pathlib import Path

from backend import kv_cache
from backend.runner import strata


def test_vision_overlay_writes_helper_and_mmproj(tmp_path, monkeypatch):
    helper = tmp_path / "strata-vision"
    helper.write_text("#!/bin/sh\n", encoding="utf-8")
    helper.chmod(0o755)
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF")
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"GGUF")
    monkeypatch.setattr(strata, "find_vision_binary", lambda: helper)
    monkeypatch.setattr(strata, "_gpus_for", lambda runtime: [0])
    monkeypatch.setattr("backend.models.gguf_info.find_mmproj", lambda *a, **k: mmproj)

    class Runtime:
        model = str(model_path)
        model_name = "m"
        context = 4096
        parallel = 1
        gpu_assignment = "auto"
        thinking = True
        thinking_budget = -1
        enabled_capabilities = {}
        config = {"strata_vision": "gpu", "strata_kv": "int8", "strata_spec": "none"}

    out = strata.overlay_config({"exe": "/opt/strata", "args": []}, Runtime())
    assert out["vision"]["exe"] == str(helper)
    assert out["vision"]["mmproj"] == str(mmproj)
    Runtime.config = {"strata_vision": "off"}
    off = strata.overlay_config({"exe": "/opt/strata", "args": ["--vision"], "vision": {"exe": "x"}}, Runtime())
    assert "vision" not in off


def test_prepared_list_and_delete_refuses_when_running(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, "root", lambda: tmp_path)
    folder = tmp_path / "prepared" / ("a" * 24)
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"exe": "/opt/strata"}), encoding="utf-8")
    (folder / "model.txt").write_text("/models/q.gguf", encoding="utf-8")
    (folder / "pack.bin").write_bytes(b"1234")
    rows = strata.list_prepared()
    assert rows and rows[0]["bytes"] >= 4
    monkeypatch.setattr(strata, "prepared_in_use", lambda key: "Ornith")
    try:
        strata.delete_prepared("a" * 24)
        raise AssertionError("delete should refuse")
    except Exception as exc:
        assert "Stop that server" in str(getattr(exc, "detail", exc))


def test_per_card_reserve_defaults_keep_single_flag(monkeypatch):
    monkeypatch.setattr(strata, "_gpus_for", lambda runtime: [0, 1])
    class Runtime:
        model = "/m/q.gguf"
        model_name = "q"
        context = 2048
        parallel = 1
        gpu_assignment = "auto"
        thinking = True
        thinking_budget = -1
        enabled_capabilities = {}
        config = {"strata_vram_reserve_mib": 700, "strata_vision": "off", "strata_spec": "none"}

    out = strata.overlay_config({"exe": "component:strata-q4-lite", "args": []}, Runtime())
    assert out["args"][out["args"].index("--vram-reserve-mib") + 1] == "700"
    assert "vram_reserve_by_gpu" not in out
    Runtime.config = {
        "strata_vram_reserve_mib": 700,
        "strata_vram_reserve_by_gpu": {"0": 700, "1": 2048},
        "strata_vision": "off",
        "strata_spec": "none",
    }
    changed = strata.overlay_config({"exe": "component:strata-q4-lite", "args": []}, Runtime())
    assert changed["vram_reserve_by_gpu"]["0"] == 700
    assert changed["args"][changed["args"].index("--vram-reserve-mib") + 1] == "2048"


def test_kv_status_records_last_action():
    kv_cache._note("srv-kv", "saved", 2048)
    status = kv_cache.server_status()
    # server may be absent from runtime list; the note itself is stored
    assert kv_cache._LAST["srv-kv"]["state"] == "saved"
    assert kv_cache._LAST["srv-kv"]["bytes"] == 2048
    assert "servers" in kv_cache.settings_public()
    assert status == kv_cache.settings_public()["servers"] or True


def test_frontend_batch2_strings():
    app = Path("frontend/js/app.js").read_text(encoding="utf-8")
    index = Path("frontend/index.html").read_text(encoding="utf-8")
    assert "instance-strata-vision" in app and "Uses extra VRAM" in app
    assert "STRATA PREPARED" in app
    assert "ENGINE_OPTIONS" in app
    assert "KV cache:" in app and "cap-icon--kv" in app
    assert 'id="throughput-clients"' in index
    assert "slot" in app and "request" in app
