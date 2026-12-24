"""Final v1.9 checks: Strata hardware choice, build flags, fan average, slots."""

import json
from pathlib import Path

from backend.runner import strata
from backend.temp_history import history


def test_strata_cpu_choices(monkeypatch):
    gpus = [{"name": "T4", "compute_cap": 7.5, "driver": "550.0"}]
    monkeypatch.setattr(strata.host, "nvidia_gpus", lambda: gpus)
    monkeypatch.setattr(strata.host, "system", lambda: "Linux")
    monkeypatch.setattr(strata.host, "linux_asset_arch", lambda: "linux-x86_64")
    monkeypatch.setattr(strata.host, "driver_major", lambda _gpus: 550)
    monkeypatch.setattr(strata.host, "disk_free_bytes", lambda _path: 10_000_000_000)
    monkeypatch.setattr(strata, "find_binary", lambda: None)

    monkeypatch.setattr(strata.host, "cpu_features", lambda: {"avx2", "fma", "f16c", "avx"})
    assert strata.requirements()["engine_choice"] == "prebuilt"

    monkeypatch.setattr(strata.host, "cpu_features", lambda: {"avx", "f16c"})
    avx = strata.requirements()
    assert avx["engine_choice"] == "build"
    assert avx["isa_floor"] == "avx"
    assert avx["cuda_archs"] == ["75"]

    monkeypatch.setattr(strata.host, "cpu_features", lambda: {"sse4_2", "popcnt"})
    assert strata.requirements()["isa_floor"] == "none"

    monkeypatch.setattr(strata.host, "cpu_features", lambda: {"sse2"})
    assert strata.requirements()["engine_choice"] == "unsupported"


def test_missing_nvcc_and_cmake_args(monkeypatch):
    monkeypatch.setattr(strata.shutil, "which", lambda name: None if name == "nvcc" else "/usr/bin/" + name)
    assert "nvidia-cuda-toolkit" in strata.missing_build_tools()
    args = strata.cmake_args("avx", ["75"], "q4_lite")
    assert "-DSTRATA_GEOMETRY=q4_lite" in args
    assert "-DSTRATA_ISA_FLOOR=avx" in args
    assert "-DCMAKE_CUDA_ARCHITECTURES=75" in args
    assert "-DSTRATA_CUDA_ARCHITECTURES=75" in args


def test_imported_q4_lite_exe_becomes_built_path(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    monkeypatch.setattr(strata, "root", lambda: tmp_path)
    monkeypatch.setattr(strata, "needs_built_engine", lambda: True)
    folder = strata.prepared_dir(str(model))
    folder.mkdir(parents=True)
    (folder / "model.txt").write_text(str(model.resolve()), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"exe": "component:strata-q4-lite", "args": []}), encoding="utf-8")
    built = tmp_path / "versions" / "v0.2.41" / "built" / "q4_lite"
    built.mkdir(parents=True)
    engine = built / "strata"
    engine.write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "VERSION").write_text("v0.2.41", encoding="utf-8")

    class Runtime:
        id = "s1"
        context = 2048
        model_name = "model"
        config = {}

    runtime = Runtime()
    runtime.model = str(model)
    profile = strata.write_profile(runtime)
    saved = json.loads(profile.read_text(encoding="utf-8"))
    assert saved["exe"] == str(engine.resolve())
    assert saved["anvil_original_exe"] == "component:strata-q4-lite"


def test_failed_build_keeps_old_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, "root", lambda: tmp_path)
    old = tmp_path / "versions" / "v1" / "built" / "q4_lite" / "strata"
    old.parent.mkdir(parents=True)
    old.write_text("old", encoding="utf-8")
    (tmp_path / "VERSION").write_text("v1", encoding="utf-8")
    assert strata.built_engine("q4_lite") == old


def test_fan_average_uses_every_row(monkeypatch, tmp_path):
    import backend.temp_history as temps

    monkeypatch.setattr(temps, "DATA_DIR", tmp_path)
    with temps._db() as conn:
        conn.execute("DELETE FROM temp_samples")
        now = __import__("time").time()
        conn.execute("INSERT INTO temp_samples (at, label, temp_c, fan_percent) VALUES (?, 'gpu', 40, 10)", (now,))
        conn.execute("INSERT INTO temp_samples (at, label, temp_c, fan_percent) VALUES (?, 'gpu', 50, 30)", (now,))
        conn.commit()
    assert history()["fan_percent"] == 20.0
