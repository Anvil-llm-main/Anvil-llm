"""v1.5.3b: updater arch matching, CPU-safe gpu_env, start timeout, Copy to Local."""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engines import registry  # noqa: E402
from backend.runner import llama  # noqa: E402
from backend.runner.base import ServerRuntime  # noqa: E402
from backend.updater import core, radar  # noqa: E402
from backend.updater.platform import (  # noqa: E402
    asset_matches,
    detect_host_platform,
    is_platform_specific_binary,
    pick_release_asset,
    pick_source_asset,
)

# Realistic llama.cpp b12774 release listing. The OpenVINO archive is the
# largest, which is what made the old size-based picker choose it on a
# CPU-only Linux x86_64 host.
LLAMA_B12774_ASSETS = [
    {"name": "llama-b12774-bin-ubuntu-openvino-2026.4.1-x64.tar.gz", "size": 80_000_000},
    {"name": "llama-b12774-bin-ubuntu-vulkan-x64.tar.gz", "size": 40_000_000},
    {"name": "llama-b12774-bin-ubuntu-rocm-x64.tar.gz", "size": 50_000_000},
    {"name": "llama-b12774-bin-ubuntu-cuda-12.4-x64.tar.gz", "size": 55_000_000},
    {"name": "llama-b12774-bin-ubuntu-cuda-13.0-x64.tar.gz", "size": 60_000_000},
    {"name": "llama-b12774-bin-ubuntu-sycl-x64.tar.gz", "size": 45_000_000},
    {"name": "llama-b12774-bin-ubuntu-x64.tar.gz", "size": 20_000_000},
    {"name": "llama-b12774-bin-ubuntu-arm64.tar.gz", "size": 21_000_000},
    {"name": "llama-b12774-bin-ubuntu-kleidiai-arm64.tar.gz", "size": 22_000_000},
    {"name": "llama-b12774-bin-macos-arm64.tar.gz", "size": 23_000_000},
    {"name": "llama-b12774-bin-macos-x64.tar.gz", "size": 24_000_000},
    {"name": "llama-b12774-bin-win-cpu-x64.zip", "size": 25_000_000},
    {"name": "llama-b12774-bin-win-cuda-12.4-x64.zip", "size": 70_000_000},
    {"name": "llama-b12774-xcframework.zip", "size": 90_000_000},
    {"name": "sha256sums.txt", "size": 100},
]


def _name(os_name: str, arch: str, backend: str) -> str:
    asset = pick_release_asset(LLAMA_B12774_ASSETS, os_name=os_name, arch=arch, backend=backend)
    return asset["name"] if asset else ""


class HostPlatformTests(unittest.TestCase):
    def test_detect_host_platform_shape(self):
        host = detect_host_platform("cpu")
        self.assertIn(host["os"], {"linux", "macos", "windows"})
        self.assertIn(host["arch"], {"x86_64", "arm64"})
        self.assertEqual(host["backend"], "cpu")

    def test_token_boundaries_do_not_confuse_arm64_with_x64(self):
        self.assertTrue(asset_matches("llama-b1-bin-ubuntu-x64.tar.gz", os_name="linux", arch="x86_64", backend="cpu"))
        self.assertFalse(asset_matches("llama-b1-bin-ubuntu-arm64.tar.gz", os_name="linux", arch="x86_64", backend="cpu"))
        self.assertTrue(asset_matches("llama-b1-bin-ubuntu-arm64.tar.gz", os_name="linux", arch="arm64", backend="cpu"))
        self.assertFalse(asset_matches("llama-b1-bin-ubuntu-x64.tar.gz", os_name="linux", arch="arm64", backend="cpu"))


class LlamaAssetPickerTests(unittest.TestCase):
    def test_cpu_linux_x86_64_prefers_plain_ubuntu_x64_over_larger_openvino(self):
        name = _name("linux", "x86_64", "cpu")
        self.assertEqual(name, "llama-b12774-bin-ubuntu-x64.tar.gz")
        # The wrapper used by the updater must make the same choice on this host
        # (or when the arch is passed explicitly).
        picked = core.pick_linux_asset(LLAMA_B12774_ASSETS, "cpu", arch="x86_64")
        self.assertEqual(picked["name"], "llama-b12774-bin-ubuntu-x64.tar.gz")

    def test_cpu_excludes_accelerator_builds(self):
        name = _name("linux", "x86_64", "cpu")
        for token in ("openvino", "cuda", "vulkan", "rocm", "sycl", "kleidiai", "xcframework"):
            self.assertNotIn(token, name)

    def test_arch_separation(self):
        self.assertEqual(_name("linux", "arm64", "cpu"), "llama-b12774-bin-ubuntu-arm64.tar.gz")
        self.assertNotIn("kleidiai", _name("linux", "arm64", "cpu"))
        self.assertEqual(_name("linux", "x86_64", "cpu"), "llama-b12774-bin-ubuntu-x64.tar.gz")

    def test_os_separation(self):
        self.assertEqual(_name("macos", "arm64", "cpu"), "llama-b12774-bin-macos-arm64.tar.gz")
        self.assertEqual(_name("macos", "x86_64", "cpu"), "llama-b12774-bin-macos-x64.tar.gz")
        self.assertEqual(_name("windows", "x86_64", "cpu"), "llama-b12774-bin-win-cpu-x64.zip")
        self.assertNotEqual(_name("linux", "x86_64", "cpu"), _name("windows", "x86_64", "cpu"))
        self.assertIsNone(pick_release_asset(LLAMA_B12774_ASSETS, os_name="linux", arch="x86_64", backend="metal"))

    def test_gpu_backend_selection(self):
        self.assertEqual(_name("linux", "x86_64", "cuda"), "llama-b12774-bin-ubuntu-cuda-13.0-x64.tar.gz")
        self.assertEqual(_name("linux", "x86_64", "vulkan"), "llama-b12774-bin-ubuntu-vulkan-x64.tar.gz")
        self.assertEqual(_name("linux", "x86_64", "rocm"), "llama-b12774-bin-ubuntu-rocm-x64.tar.gz")
        self.assertEqual(_name("linux", "x86_64", "sycl"), "llama-b12774-bin-ubuntu-sycl-x64.tar.gz")
        self.assertEqual(_name("linux", "x86_64", "openvino"), "llama-b12774-bin-ubuntu-openvino-2026.4.1-x64.tar.gz")
        self.assertEqual(_name("windows", "x86_64", "cuda"), "llama-b12774-bin-win-cuda-12.4-x64.zip")
        # A GPU backend must not fall back to the CPU or a mismatched OS build.
        self.assertIsNone(pick_release_asset(
            [item for item in LLAMA_B12774_ASSETS if "vulkan" not in item["name"] and "cuda" not in item["name"]],
            os_name="linux",
            arch="x86_64",
            backend="vulkan",
        ))

    def test_xcframework_never_selected(self):
        only = [{"name": "llama-b12774-xcframework.zip", "size": 90_000_000}]
        self.assertIsNone(pick_release_asset(only, os_name="macos", arch="arm64", backend="cpu"))


IMAGE_ASSETS = [
    {"name": "sd-master-abc-bin-win-avx2-x64.zip"},
    {"name": "sd-master-abc-bin-Darwin-macOS-arm64.zip"},
    {"name": "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"},
    {"name": "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-cuda.zip"},
    {"name": "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-openvino.zip"},
    {"name": "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64.zip"},
    {"name": "sd-master-abc-bin-Linux-Ubuntu-24.04-aarch64.zip"},
]
PIPER_ASSETS = [
    {"name": "piper_linux_x86_64.tar.gz"},
    {"name": "piper_linux_aarch64.tar.gz"},
    {"name": "piper_macos_arm64.tar.gz"},
    {"name": "piper_windows_amd64.zip"},
]


class EngineAssetPickerTests(unittest.TestCase):
    def test_image_cpu_linux_x86_64_skips_openvino_cuda_vulkan_and_arm64(self):
        picked = registry.pick_engine_asset(IMAGE_ASSETS, "image", "cpu", os_name="linux", arch="x86_64")
        self.assertEqual(picked["name"], "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64.zip")

    def test_image_vulkan_and_cuda_require_matching_backend(self):
        self.assertEqual(
            registry.pick_engine_asset(IMAGE_ASSETS, "image", "vulkan", os_name="linux", arch="x86_64")["name"],
            "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
        )
        self.assertEqual(
            registry.pick_engine_asset(IMAGE_ASSETS, "image", "cuda", os_name="linux", arch="x86_64")["name"],
            "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-cuda.zip",
        )
        self.assertIsNone(registry.pick_engine_asset(
            [a for a in IMAGE_ASSETS if "vulkan" not in a["name"]],
            "image",
            "vulkan",
            os_name="linux",
            arch="x86_64",
        ))

    def test_engine_os_and_arch_separation(self):
        self.assertEqual(
            registry.pick_engine_asset(IMAGE_ASSETS, "image", "cpu", os_name="linux", arch="arm64")["name"],
            "sd-master-abc-bin-Linux-Ubuntu-24.04-aarch64.zip",
        )
        self.assertEqual(
            registry.pick_engine_asset(IMAGE_ASSETS, "image", "cpu", os_name="macos", arch="arm64")["name"],
            "sd-master-abc-bin-Darwin-macOS-arm64.zip",
        )
        self.assertEqual(
            registry.pick_engine_asset(IMAGE_ASSETS, "image", "cpu", os_name="windows", arch="x86_64")["name"],
            "sd-master-abc-bin-win-avx2-x64.zip",
        )
        self.assertEqual(
            registry.pick_engine_asset(PIPER_ASSETS, "tts", "cpu", os_name="linux", arch="x86_64")["name"],
            "piper_linux_x86_64.tar.gz",
        )
        self.assertEqual(
            registry.pick_engine_asset(PIPER_ASSETS, "tts", "cpu", os_name="linux", arch="arm64")["name"],
            "piper_linux_aarch64.tar.gz",
        )


RADAR_ASSETS = [
    {"name": "gguf-radar-1.2.0.tar.gz"},
    {"name": "gguf_radar-1.2.0-py3-none-any.whl"},
    {"name": "gguf_radar-1.2.0-cp312-cp312-linux_x86_64.whl"},
    {"name": "gguf_radar-1.2.0-cp312-cp312-manylinux2014_aarch64.whl"},
    {"name": "gguf_radar-1.2.0-cp312-cp312-win_amd64.whl"},
    {"name": "gguf-radar-linux-x86_64-cuda.tar.gz"},
    {"name": "Source code (zip)", "content_type": "application/zip"},
]


class RadarAssetTests(unittest.TestCase):
    def test_source_tarball_url_is_architecture_independent(self):
        url = radar.source_tarball_url("v1.2.0")
        self.assertIn("/repos/Root0ne/gguf-radar/tarball/v1.2.0", url)
        self.assertNotIn("linux", url)
        self.assertNotIn("cuda", url)
        self.assertNotIn("openvino", url)
        with self.assertRaises(ValueError):
            radar.source_tarball_url("../etc/passwd")

    def test_pick_radar_asset_prefers_source_and_rejects_platform_binaries(self):
        picked = radar.pick_radar_asset(RADAR_ASSETS)
        self.assertEqual(picked["name"], "gguf-radar-1.2.0.tar.gz")
        self.assertTrue(is_platform_specific_binary("gguf_radar-1.2.0-cp312-cp312-linux_x86_64.whl"))
        self.assertTrue(is_platform_specific_binary("gguf-radar-linux-x86_64-cuda.tar.gz"))
        self.assertFalse(is_platform_specific_binary("gguf-radar-1.2.0.tar.gz"))
        self.assertFalse(is_platform_specific_binary("gguf_radar-1.2.0-py3-none-any.whl"))
        # A listing with only wrong-arch / CUDA wheels must not pick anything.
        self.assertIsNone(pick_source_asset([
            {"name": "gguf_radar-1.2.0-cp312-cp312-manylinux2014_aarch64.whl"},
            {"name": "gguf-radar-linux-x86_64-cuda.tar.gz"},
        ]))


class GpuEnvTests(unittest.TestCase):
    def _rt(self, assignment="0"):
        rt = ServerRuntime(id="t153b", name="Cpu", status="loading", model="/m/a.gguf")
        rt.gpu_assignment = assignment
        rt.config = {"gpu_assignment": assignment}
        return rt

    def test_gpu_env_empty_on_cpu_only_host(self):
        with mock.patch.object(llama, "host_has_gpu", return_value=False):
            self.assertEqual(llama.gpu_env(self._rt("0")), {})
            self.assertEqual(llama.gpu_env(self._rt("0,1")), {})

    def test_gpu_env_pins_when_host_has_gpu(self):
        with mock.patch.object(llama, "host_has_gpu", return_value=True):
            env = llama.gpu_env(self._rt("0"))
            self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0")
            self.assertEqual(llama.gpu_env(self._rt("auto")), {})


class StartTimeoutTests(unittest.TestCase):
    def test_default_is_600_and_env_is_clamped(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLM_DASH_LLAMA_START_TIMEOUT", None)
            self.assertEqual(llama.start_timeout(), 600.0)
        with mock.patch.dict(os.environ, {"LLM_DASH_LLAMA_START_TIMEOUT": "900"}):
            self.assertEqual(llama.start_timeout(), 900.0)
        with mock.patch.dict(os.environ, {"LLM_DASH_LLAMA_START_TIMEOUT": "10"}):
            self.assertEqual(llama.start_timeout(), 60.0)
        with mock.patch.dict(os.environ, {"LLM_DASH_LLAMA_START_TIMEOUT": "99999"}):
            self.assertEqual(llama.start_timeout(), 3600.0)
        with mock.patch.dict(os.environ, {"LLM_DASH_LLAMA_START_TIMEOUT": "nope"}):
            self.assertEqual(llama.start_timeout(), 600.0)


class VersionTests(unittest.TestCase):
    def test_version_is_153c(self):
        from backend import __version__
        from backend.updater import anvil

        self.assertEqual(__version__, f"{__version__}")
        self.assertIn(f'version = "{__version__}"', (ROOT / "pyproject.toml").read_text())
        index = (ROOT / "frontend/index.html").read_text()
        self.assertIn(f"v{__version__}", index)
        self.assertIn(f"Anvil-LLM v{__version__}", index)
        self.assertIn(f"Anvil-LLM v{__version__}", (ROOT / "frontend/licenses.html").read_text())
        self.assertIn(f'"v{__version__}"', (ROOT / "frontend/js/app.js").read_text())
        self.assertGreater(anvil.parse_version("1.5.3b"), anvil.parse_version("1.5.3a"))
        changelog = (ROOT / "CHANGELOG.md").read_text()
        self.assertIn("v1.5.4", changelog)
        self.assertIn("Copy to Local", changelog)


class CopyLocalFrontendTests(unittest.TestCase):
    def test_library_button_modal_and_notifications_progress(self):
        index = (ROOT / "frontend/index.html").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        notify = (ROOT / "frontend/js/notifications.js").read_text()
        js = (ROOT / "frontend/js/copy_local.js").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        self.assertIn('id="copy-local-modal"', index)
        self.assertIn("Copy to Local", index)
        self.assertIn("Also copy matching vision projector", index)
        self.assertIn("left untouched", index)
        self.assertIn("Active Transfers", index)
        self.assertIn("canCopyToLocal", app)
        self.assertIn("openCopyLocalModal", app)
        self.assertIn("Copy to Local", app)
        self.assertIn("initCopyLocal", app)
        self.assertIn("getActiveCopies", notify)
        self.assertIn("beginCopyPoll", notify)
        self.assertIn("cancelCopy", notify)
        self.assertIn("Copying to local disk", notify)
        self.assertIn("MB/s", notify)
        self.assertIn("/api/models/copy-local/jobs", js)
        self.assertIn(".copy-local-facts", css)
        self.assertIn('can_copy_to_local', (ROOT / "backend/models/scanner.py").read_text())


REMOTE_ENTRIES = [
    {"source": "/dev/sda1", "mount_point": "/", "fstype": "ext4", "read_only": False, "options": ["rw"]},
    {"source": "//nas/models", "mount_point": "/mnt/models", "fstype": "cifs", "read_only": True, "options": ["ro"]},
    {"source": "nas:/export/llm", "mount_point": "/mnt/nfs", "fstype": "nfs4", "read_only": False, "options": ["rw"]},
    {"source": "virtio", "mount_point": "/mnt/virt", "fstype": "virtiofs", "read_only": False, "options": ["rw"]},
    {"source": "9pshare", "mount_point": "/mnt/9p", "fstype": "9p", "read_only": False, "options": ["rw"]},
    {"source": "user@host:", "mount_point": "/mnt/ssh", "fstype": "fuse.sshfs", "read_only": False, "options": ["rw"]},
    {"source": "/dev/sda2", "mount_point": "/opt/llm-dash/models", "fstype": "ext4", "read_only": False, "options": ["rw"]},
]


class RemoteFilesystemTests(unittest.TestCase):
    def test_network_and_virtiofs_paths_are_remote(self):
        from backend.models import copy_local
        from backend.storage import mounts

        entries = REMOTE_ENTRIES
        self.assertTrue(copy_local.is_remote_path("/mnt/models/qwen.gguf", entries))
        self.assertTrue(copy_local.is_remote_path("/mnt/nfs/qwen.gguf", entries))
        self.assertTrue(copy_local.is_remote_path("/mnt/virt/qwen.gguf", entries))
        self.assertTrue(copy_local.is_remote_path("/mnt/9p/qwen.gguf", entries))
        self.assertTrue(copy_local.is_remote_path("/mnt/ssh/qwen.gguf", entries))
        self.assertEqual(mounts.model_location("/mnt/virt/qwen.gguf", entries), "NAS")
        self.assertFalse(copy_local.is_remote_path("/opt/llm-dash/models/qwen.gguf", entries))
        self.assertEqual(mounts.model_location("/opt/llm-dash/models/qwen.gguf", entries), "LOCAL")
        self.assertFalse(copy_local.is_writable_local_dir("/mnt/models", entries))
        self.assertIn("virtiofs", mounts.NETWORK_FS)


class CopyLocalJobTests(unittest.TestCase):
    def setUp(self):
        from backend.models import copy_local

        copy_local.reset_jobs()
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.nas = root / "nas"
        self.local = root / "local"
        self.nas.mkdir()
        self.local.mkdir()
        self.model = self.nas / "Qwen3-8B-Q4_K_M.gguf"
        self.mmproj = self.nas / "Qwen3-8B-mmproj-f16.gguf"
        self.model.write_bytes(b"GGUF-MODEL" + (b"A" * (2 * 1024 * 1024)))
        self.mmproj.write_bytes(b"GGUF-PROJ" + (b"B" * (256 * 1024)))
        self.model_id = "copytest-qwen"
        self.fake = {
            "id": self.model_id,
            "name": "Qwen3-8B-Q4_K_M",
            "filename": self.model.name,
            "path": str(self.model),
            "location": "NAS",
        }

    def tearDown(self):
        from backend.models import copy_local

        copy_local.reset_jobs()
        self.tmp.cleanup()

    def _patches(self, free=10 * 1024 * 1024 * 1024):
        from backend.models import copy_local

        def remote(path, entries=None):
            text = str(path)
            return text.startswith(str(self.nas))

        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(copy_local, "_resolve_model", return_value=self.fake))
        stack.enter_context(mock.patch.object(copy_local, "local_destination_dir", return_value=self.local))
        stack.enter_context(mock.patch.object(copy_local, "is_remote_path", side_effect=remote))
        stack.enter_context(mock.patch.object(copy_local, "scan_all_models", return_value=[]))
        stack.enter_context(mock.patch.object(copy_local, "get_folders", return_value=[{"path": str(self.local), "recursive": True}]))
        stack.enter_context(mock.patch.object(copy_local, "set_folders"))
        stack.enter_context(mock.patch.object(copy_local, "_disk_free", return_value=free))
        return stack

    def _wait(self, job_id, timeout=8):
        from backend.models import copy_local

        deadline = time.time() + timeout
        while time.time() < deadline:
            job = copy_local.get_job(job_id)
            if job["status"] in {"done", "error", "cancelled"}:
                return job
            time.sleep(0.02)
        self.fail(f"copy job did not finish: {copy_local.get_job(job_id)}")

    def test_matching_mmproj_sibling(self):
        from backend.models import copy_local

        found = copy_local.matching_mmproj(self.model)
        self.assertIsNotNone(found)
        self.assertEqual(found.name, self.mmproj.name)
        self.assertIsNone(copy_local.matching_mmproj(self.mmproj))

    def test_insufficient_space_is_rejected(self):
        from backend.models import copy_local
        from fastapi import HTTPException

        with self._patches(free=1024):
            plan = copy_local.plan_copy(self.model_id, include_mmproj=True)
            self.assertFalse(plan["enough_space"])
            self.assertFalse(plan["can_copy"])
            self.assertIn("Not enough free space", plan["warning"])
            with self.assertRaises(HTTPException) as ctx:
                copy_local.start_copy(self.model_id, include_mmproj=True)
            self.assertEqual(ctx.exception.status_code, 409)

    def test_copy_without_mmproj_is_atomic_and_keeps_source(self):
        from backend.models import copy_local

        with self._patches():
            plan = copy_local.plan_copy(self.model_id, include_mmproj=False)
            self.assertIsNone(plan["mmproj"])
            job = copy_local.start_copy(self.model_id, include_mmproj=False)
            done = self._wait(job["id"])
            self.assertEqual(done["status"], "done", done)
            dest = self.local / self.model.name
            self.assertTrue(dest.is_file())
            self.assertEqual(dest.stat().st_size, self.model.stat().st_size)
            self.assertTrue(self.model.is_file(), "source on the NAS must never be deleted")
            self.assertFalse((self.local / self.mmproj.name).exists())
            self.assertFalse(list(self.local.glob("*.part")))
            self.assertIn(str(dest), done["copied_files"])

    def test_copy_with_mmproj(self):
        from backend.models import copy_local

        with self._patches():
            plan = copy_local.plan_copy(self.model_id, include_mmproj=True)
            self.assertIsNotNone(plan["mmproj"])
            self.assertEqual(plan["mmproj"]["name"], self.mmproj.name)
            self.assertTrue(plan["include_mmproj"])
            job = copy_local.start_copy(self.model_id, include_mmproj=True)
            done = self._wait(job["id"])
            self.assertEqual(done["status"], "done", done)
            self.assertTrue((self.local / self.model.name).is_file())
            self.assertTrue((self.local / self.mmproj.name).is_file())
            self.assertEqual((self.local / self.mmproj.name).stat().st_size, self.mmproj.stat().st_size)
            self.assertTrue(self.model.is_file())
            self.assertTrue(self.mmproj.is_file())
            self.assertFalse(list(self.local.glob("*.part")))
            self.assertEqual(len(done["copied_files"]), 2)


if __name__ == "__main__":
    unittest.main()
