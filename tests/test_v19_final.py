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
    assert "nvidia-cuda-toolkit" not in strata.missing_build_tools()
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
    (built / "build.json").write_text(json.dumps({"isa_floor": "avx", "cuda_archs": strata.cuda_archs()}), encoding="utf-8")
    monkeypatch.setattr(strata, "cpu_floor", lambda features=None: "avx")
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


def _seed_build_host(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, "root", lambda: tmp_path)
    monkeypatch.setattr(strata, "cpu_floor", lambda features=None: "avx")
    monkeypatch.setattr(strata, "cuda_archs", lambda gpus=None: ["75"])
    monkeypatch.setattr(strata, "missing_build_tools", lambda: [])
    monkeypatch.setattr(strata, "requirements", lambda: {
        "engine_choice": "build", "disk_needed_bytes": 1, "engine_reason": "",
    })
    old = tmp_path / "versions" / "v1"
    (old / "bin").mkdir(parents=True)
    binary = old / "bin" / "strata"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    built = old / "built" / "q4_lite"
    built.mkdir(parents=True)
    (built / "strata").write_text("old-engine", encoding="utf-8")
    (tmp_path / "VERSION").write_text("v1", encoding="utf-8")
    link = tmp_path / "bin"
    link.mkdir()
    (link / "strata").symlink_to(binary)
    return built / "strata"


def test_update_on_build_host_moves_to_new_tag(tmp_path, monkeypatch):
    import asyncio

    old_engine = _seed_build_host(tmp_path, monkeypatch)

    async def stage():
        staging = tmp_path / "versions" / ".staging-v2"
        (staging / "bin").mkdir(parents=True)
        binary = staging / "bin" / "strata"
        binary.write_text("#!/bin/sh\n", encoding="utf-8")
        binary.chmod(0o755)
        return "v2", staging

    async def build(tag, geometry, dest_parent):
        dest = dest_parent / "built" / geometry
        dest.mkdir(parents=True)
        (dest / "strata").write_text("new-engine", encoding="utf-8")
        (dest / "build.json").write_text("{}", encoding="utf-8")
        return dest / "strata"

    monkeypatch.setattr(strata, "_stage_prebuilt", stage)
    monkeypatch.setattr(strata, "_build_engine", build)
    monkeypatch.setattr(strata.install, "require_space", lambda *args, **kwargs: None)
    asyncio.run(strata._install(source_build=True, latest=True))
    assert (tmp_path / "VERSION").read_text(encoding="utf-8") == "v2"
    assert (tmp_path / "versions" / "v2" / "built" / "q4_lite" / "strata").read_text(encoding="utf-8") == "new-engine"
    assert old_engine.read_text(encoding="utf-8") == "old-engine"


def test_failed_build_keeps_old_engine(tmp_path, monkeypatch):
    import asyncio

    old_engine = _seed_build_host(tmp_path, monkeypatch)
    link = tmp_path / "bin" / "strata"

    async def stage():
        staging = tmp_path / "versions" / ".staging-v2"
        (staging / "bin").mkdir(parents=True)
        binary = staging / "bin" / "strata"
        binary.write_text("#!/bin/sh\n", encoding="utf-8")
        binary.chmod(0o755)
        return "v2", staging

    async def build(tag, geometry, dest_parent):
        raise RuntimeError("cmake error: nvcc failed")

    monkeypatch.setattr(strata, "_stage_prebuilt", stage)
    monkeypatch.setattr(strata, "_build_engine", build)
    monkeypatch.setattr(strata.install, "require_space", lambda *args, **kwargs: None)
    asyncio.run(strata._install(source_build=True, latest=True))
    assert (tmp_path / "VERSION").read_text(encoding="utf-8") == "v1"
    assert link.resolve().name == "strata"
    assert old_engine.read_text(encoding="utf-8") == "old-engine"
    assert not (tmp_path / "versions" / ".staging-v2").exists()
    assert "nvcc failed" in str(strata._JOB.get("error") or "")


def test_cancel_kills_child_process():
    import asyncio
    import os

    from backend.runner.engines import install

    async def run():
        job = {"log": [], "progress": 0}
        task = asyncio.create_task(install.run_logged(["sleep", "30"], job))
        await asyncio.sleep(0.2)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        # The sleep process must be gone.
        found = False
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                cmd = open(f"/proc/{pid}/cmdline", "rb").read()
            except OSError:
                continue
            if cmd.startswith(b"sleep\x0030"):
                found = True
        assert not found

    asyncio.run(run())


def test_build_compiles_only_the_strata_target(tmp_path, monkeypatch):
    import asyncio

    seen = []

    async def fake_logged(cmd, job, cwd=None, env=None):
        seen.append(list(cmd))
        if "--build" in cmd:
            binary = tmp_path / "build" / "v1-q4_lite" / "strata"
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_text("#!/bin/sh\necho strata\n", encoding="utf-8")
            binary.chmod(0o755)

    monkeypatch.setattr(strata, "root", lambda: tmp_path)
    monkeypatch.setattr(strata, "missing_build_tools", lambda: [])
    monkeypatch.setattr(strata, "cpu_floor", lambda features=None: "avx")
    monkeypatch.setattr(strata, "cuda_archs", lambda gpus=None: ["75"])
    monkeypatch.setattr(strata.install, "run_logged", fake_logged)

    async def fake_cuda(root, job, driver, sm120):
        return tmp_path / "nvcc"

    monkeypatch.setattr(strata.strata_cuda, "ensure_cuda_tools", fake_cuda)
    monkeypatch.setattr(strata.host, "nvidia_gpus", lambda: [])
    monkeypatch.setattr(strata.host, "driver_major", lambda gpus=None: 580)
    src = tmp_path / "src" / "v1" / "engine"
    src.mkdir(parents=True)
    (src / "CMakeLists.txt").write_text("project(strata)\n", encoding="utf-8")
    asyncio.run(strata._build_engine("v1", "q4_lite", tmp_path / "versions" / "v1"))
    build_cmd = next(cmd for cmd in seen if "--build" in cmd)
    assert "--target" in build_cmd
    assert build_cmd[build_cmd.index("--target") + 1] == "strata"


def test_failed_command_keeps_first_error_from_full_output():
    import asyncio

    from backend.runner.engines import install

    async def run():
        job = {"log": [], "progress": 0}
        script = (
            "for i in $(seq 1 350); do echo line $i; done; "
            "echo '[ 12%] Building C object CMakeFiles/zstd-dec.dir/common/error_private.c.o'; "
            "echo 'error: identifier \"x\" is undefined'; "
            "echo 'make[2]: *** [CMakeFiles/strata.dir/build.make:76: strata] Error 1'; "
            "exit 2"
        )
        try:
            await install.run_logged(["bash", "-lc", script], job)
        except RuntimeError as exc:
            assert str(exc) == 'error: identifier "x" is undefined'
            return
        raise AssertionError("build failure was not reported")

    asyncio.run(run())


def test_cuda_compiler_choice_and_tools_note(tmp_path, monkeypatch):
    from backend.runner import strata_cuda

    assert strata_cuda.parse_nvcc_version("Cuda compilation tools, release 12.0, V12.0.140") == (12, 0, 140)
    assert not strata_cuda.nvcc_usable((12, 0, 140), 580, False)
    assert strata_cuda.nvcc_usable((12, 9, 1), 550, False)
    assert not strata_cuda.nvcc_usable((13, 0, 2), 550, False)
    assert strata_cuda.nvcc_usable((13, 0, 2), 580, False)
    assert not strata_cuda.nvcc_usable((13, 2, 51), 580, True)
    assert strata_cuda.nvcc_usable((13, 2, 86), 580, True)
    assert strata_cuda.download_version(580) == "13.0.2"
    assert strata_cuda.download_version(550) == "12.9.1"

    versions = {
        str(tmp_path / "old" / "nvcc"): "release 12.0, V12.0.140",
        str(tmp_path / "mid" / "nvcc"): "release 12.9, V12.9.86",
        str(tmp_path / "new" / "nvcc"): "release 13.0, V13.0.88",
    }
    for path in versions:
        Path(path).parent.mkdir(parents=True)
        Path(path).write_text("", encoding="utf-8")
    monkeypatch.setattr(strata_cuda, "candidate_nvccs", lambda _root: [Path(path) for path in versions])
    monkeypatch.setattr(strata_cuda, "_nvcc_version", lambda path: strata_cuda.parse_nvcc_version(versions[str(path)]))
    assert strata_cuda.find_cuda_compiler(tmp_path, 580, False) == tmp_path / "new" / "nvcc"
    assert strata_cuda.find_cuda_compiler(tmp_path, 550, False) == tmp_path / "mid" / "nvcc"

    gpus = [{"name": "T4", "compute_cap": 7.5, "driver": "580.0"}]
    monkeypatch.setattr(strata, "root", lambda: tmp_path)
    monkeypatch.setattr(strata.host, "nvidia_gpus", lambda: gpus)
    monkeypatch.setattr(strata.host, "system", lambda: "Linux")
    monkeypatch.setattr(strata.host, "linux_asset_arch", lambda: "linux-x86_64")
    monkeypatch.setattr(strata.host, "driver_major", lambda _gpus: 580)
    monkeypatch.setattr(strata.host, "disk_free_bytes", lambda _path: 20_000_000_000)
    monkeypatch.setattr(strata.host, "cpu_features", lambda: {"avx", "f16c"})
    monkeypatch.setattr(strata, "find_binary", lambda: None)
    monkeypatch.setattr(strata, "missing_build_tools", lambda: [])
    monkeypatch.setattr(strata.strata_cuda, "find_cuda_compiler", lambda *_args: None)
    req = strata.requirements()
    assert req["cuda_tools_note"] == strata_cuda.DOWNLOAD_NOTE
    assert strata_cuda.DOWNLOAD_NOTE in req["engine_reason"]
    assert req["disk_needed_bytes"] >= 4_000_000_000 + strata_cuda.TOOLS_DISK_BYTES


def test_cuda_redist_unpack_strips_and_merges(tmp_path):
    import io
    import tarfile

    from backend.runner import strata_cuda

    def archive(name, files):
        path = tmp_path / name
        with tarfile.open(path, "w:xz") as tar:
            for rel, data in files.items():
                info = tarfile.TarInfo(f"pkg-root/{rel}")
                payload = data.encode()
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        return path

    dest = tmp_path / "cuda"
    strata_cuda.unpack_component(archive("nvcc.tar.xz", {"bin/nvcc": "compiler"}), dest)
    strata_cuda.unpack_component(archive("cudart.tar.xz", {"lib/libcudart.so.13": "runtime"}), dest)
    assert (dest / "bin" / "nvcc").read_text(encoding="utf-8") == "compiler"
    assert (dest / "lib" / "libcudart.so.13").read_text(encoding="utf-8") == "runtime"
    assert not (dest / "pkg-root").exists()


def test_geometry_and_gpu_number():
    from backend.runner.llama import _gpu_number

    assert strata.geometry_of("component:strata-q4-lite") == "q4_lite"
    assert strata.geometry_of("component:strata-engine") == "default"
    assert strata.geometry_of("component:strata-ling32") == ""
    assert _gpu_number("out of memory allocating 512 MiB on GPU 1") == "1"
    assert _gpu_number("CUDA error on CUDA1") == "1"
    assert _gpu_number("out of memory allocating 512 MiB") is None


def test_prebuilt_host_ignores_card_change(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, "root", lambda: tmp_path)
    monkeypatch.setattr(strata, "cpu_floor", lambda features=None: "avx2")
    monkeypatch.setattr(strata, "needs_built_engine", lambda: False)
    (tmp_path / "HARDWARE.json").write_text('{"isa_floor":"avx2","cuda_archs":["75"]}', encoding="utf-8")
    monkeypatch.setattr(strata, "find_binary", lambda: tmp_path / "strata")
    (tmp_path / "strata").write_text("x", encoding="utf-8")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    folder = strata.prepared_dir(str(model))
    folder.mkdir(parents=True)
    (folder / "model.txt").write_text(str(model.resolve()), encoding="utf-8")
    (folder / "run.json").write_text('{"exe":"component:strata","args":[]}', encoding="utf-8")
    monkeypatch.setattr(strata, "requirements", lambda: {"ok": True, "problems": []})

    class Runtime:
        config = {}

    runtime = Runtime()
    runtime.model = str(model)
    assert strata.preflight(runtime) == tmp_path / "strata"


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
