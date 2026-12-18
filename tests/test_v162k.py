"""v1.6.2k: Speech-to-Text CPU / GPU switch (side-by-side whisper.cpp builds) and the per-server Ubatch size."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

import backend
from backend import config, __version__
from backend.engines import addons, registry, runners, stt_device
from backend.runner import llama

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def stt(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_DASH_ENGINES_DIR", str(tmp_path / "engines"))
    store: dict[str, str] = {}
    monkeypatch.setattr(config, "get_setting", lambda key, default=None: store.get(key, default))
    monkeypatch.setattr(config, "set_setting", lambda key, value: store.__setitem__(key, value) or value)
    monkeypatch.setattr(stt_device, "gpu_list", lambda: [{"index": 0, "label": "GPU 0"}, {"index": 1, "label": "GPU 1"}])
    monkeypatch.setattr(stt_device, "cuda_available", lambda: True)
    monkeypatch.setattr(stt_device.shutil, "which", lambda name: None)
    bin_dir = stt_device.bin_dir()
    bin_dir.mkdir(parents=True)
    stt_device._linked.clear()
    return SimpleNamespace(bin=bin_dir, store=store)


def make(path: Path, body: bytes = b"\x7fELF") -> Path:
    path.write_bytes(body)
    path.chmod(0o755)
    return path


def test_version_162k():
    assert backend.__version__.startswith(f"{__version__}")
    assert f'version = "{__version__}' in (ROOT / "pyproject.toml").read_text()
    assert "## v1.6.2k" in (ROOT / "CHANGELOG.md").read_text()
    html = (ROOT / "frontend" / "index.html").read_text()
    assert f"app.js?v={__version__}" in html and "data-stt-device-btn" in html
    assert '"version":' in (ROOT / "README.md").read_text()
    assert f'"version": "{__version__}' in (ROOT / "backend" / "builtin_plugins" / "mcp" / "backend.py").read_text()


def test_build_selection_side_by_side(stt):
    cpu, cuda = make(stt.bin / "whisper-cli.cpu"), make(stt.bin / "whisper-cli.cuda")
    stt_device.save_device("cpu")
    assert stt_device.select_binary() == cpu and registry.find_binary("stt") == cpu
    stt_device.save_device("cuda")
    assert registry.find_binary("stt") == cuda  # a hand-built whisper-cli.cuda is picked up
    assert stt_device.missing_build("cuda", strict=True) is None  # ...and never rebuilt
    cuda.unlink()
    assert stt_device.missing_build("cuda", strict=True) == "cuda"
    assert registry.find_binary("stt") == cpu  # runs on CPU until the GPU build exists


def test_existing_plain_whisper_cli_back_compat(stt):
    plain = make(stt.bin / "whisper-cli")
    assert stt_device.variants() == {"cpu": plain, "cuda": None}
    assert stt_device.effective_device() == "cpu" and registry.find_binary("stt") == plain
    assert stt_device.missing_build() is None
    plan = stt_device.plan_run()
    assert plan.env == {}  # never chosen: environment untouched
    stt_device.save_device("cuda")
    assert stt_device.missing_build(strict=True) == "cuda"
    # a plain whisper-cli linked against CUDA is the CUDA build, and is the default device
    plain.write_bytes(b"\x7fELF....libcublas.so.12....")
    stt_device._linked.clear()
    assert stt_device.variants() == {"cpu": None, "cuda": plain}
    stt.store.pop("stt_device")
    assert stt_device.effective_device() == "cuda"


def test_cmake_flags_and_arch():
    flags = stt_device.cmake_flags("cuda", arch="75", nvcc="/usr/local/cuda/bin/nvcc")
    assert "-DGGML_CUDA=ON" in flags and "-DCMAKE_CUDA_ARCHITECTURES=75" in flags
    assert "-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" in flags
    cpu = stt_device.cmake_flags("cpu", gpu_backend="cuda")
    assert "-DGGML_CUDA=ON" not in cpu
    assert stt_device.arch_from_cap("7.5") == "75" and stt_device.arch_from_cap("8.9") == "89"
    assert stt_device.arch_from_cap("") == "native" and stt_device.arch_from_cap("N/A") == "native"
    assert "-DCMAKE_CUDA_ARCHITECTURES=native" in stt_device.cmake_flags("cuda", arch="native")


def test_nvcc_missing_is_a_clear_message(stt, monkeypatch):
    monkeypatch.setattr(stt_device, "find_nvcc", lambda: None)
    with pytest.raises(ValueError, match="sudo apt install nvidia-cuda-toolkit"):
        addons.switch_stt_device("cuda")
    assert stt_device.saved_device() == ""  # stays on CPU
    with pytest.raises(stt_device.CudaToolkitMissing, match="nvcc"):
        asyncio.run(addons.build_whisper("stt", "cuda"))
    # an existing CUDA build needs no nvcc to switch
    make(stt.bin / "whisper-cli.cuda")
    addons.switch_stt_device("cuda", 1)
    assert stt_device.saved_device() == "cuda" and stt_device.gpu_index() == 1


def test_env_for_chosen_gpu(stt):
    cpu, cuda = make(stt.bin / "whisper-cli.cpu"), make(stt.bin / "whisper-cli.cuda")
    stt_device.save_device("cuda", 1)
    plan = stt_device.plan_run()
    assert plan.binary == cuda and plan.env == {"CUDA_VISIBLE_DEVICES": "1"} and plan.fallback_binary == cpu
    stt_device.save_device("cpu")
    plan = stt_device.plan_run()
    assert plan.binary == cpu and plan.env == {"CUDA_VISIBLE_DEVICES": ""}


def test_custom_binary_is_respected(stt, tmp_path):
    make(stt.bin / "whisper-cli.cpu")
    custom = make(tmp_path / "my-whisper-gpu")
    registry.set_config("stt", {"binary": str(custom)})
    stt_device.save_device("cuda", 0)
    assert stt_device.custom_binary() == custom
    assert registry.find_binary("stt") == custom
    assert stt_device.missing_build("cuda", strict=True) is None  # not rebuilt
    assert "custom STT binary" in asyncio.run(addons.ensure_stt_build("stt", "cuda", force=True))
    with pytest.raises(ValueError, match="custom STT binary"):
        addons.rebuild_stt()
    assert stt_device.plan_run().env == {"CUDA_VISIBLE_DEVICES": "0"}  # only the env is applied
    # a path Anvil manages itself is not "custom"
    registry.set_config("stt", {"binary": str(stt.bin / "whisper-cli.cpu")})
    assert stt_device.custom_binary() is None


def _runtime(config_values, flags=""):
    return SimpleNamespace(config=config_values, extra_flags=flags)


def test_ubatch_size_flag():
    assert llama.ubatch_args(_runtime({})) == []
    assert llama.ubatch_args(_runtime({"ubatch_size": 0})) == []
    assert llama.ubatch_args(_runtime({"ubatch_size": ""})) == []
    assert llama.ubatch_args(_runtime({"ubatch_size": 1024})) == ["-ub", "1024"]
    assert llama.ubatch_args(_runtime({"ubatch_size": 1024}, "--ubatch-size 256")) == []  # Extra flags win
    from backend.runner.manager import ServerStartBody

    assert ServerStartBody().ubatch_size == 0
