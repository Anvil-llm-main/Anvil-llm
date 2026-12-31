"""v1.5.1 Stage 2: Library Actions cell fix, mmproj vision pairing, capability badges,
Thinking toggle, Test Server + pp tok/s, RAM breakdown + download ETA, built-in presets."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import HTTPException  # noqa: E402

from backend import __version__, throughput  # noqa: E402
from backend.marketplace import downloads  # noqa: E402
from backend.marketplace.huggingface import _matches_category  # noqa: E402
from backend.models import gguf_info  # noqa: E402
from backend.models.gguf_info import (  # noqa: E402
    describe_info,
    detect_capabilities,
    find_mmproj,
    is_projector_file,
    projector_candidates,
    read_gguf_kv,
)
from backend.runner import llama  # noqa: E402
from backend.runner.base import ServerRuntime, normalize_enabled_capabilities  # noqa: E402
from backend.telemetry import collector, host  # noqa: E402
from test_v150_stage1 import _free_port, _LiveServer, base_kvs, build_gguf, call  # noqa: E402

QWEN3_TEMPLATE = (
    "{%- if tools %}{{- '<|im_start|>system\\n# Tools\\n<tools>' }}{%- for tool in tools %}{{ tool | tojson }}"
    "{%- endfor %}{{- '</tools>\\nFor each function call, return <tool_call></tool_call>' }}{%- endif %}"
    "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}"
)
PLAIN_TEMPLATE = "{% for m in messages %}{{ m.content }}{% endfor %}"


def model_kvs(*, arch="llama", name="Tiny", template=PLAIN_TEMPLATE, extra=()):
    kvs = [("general.architecture", arch), ("general.type", "model"), ("general.name", name)]
    kvs.extend(extra)
    kvs.append(("tokenizer.ggml.tokens", ["<s>", "</s>", "a", "b"]))
    if template is not None:
        kvs.append(("tokenizer.chat_template", template))
    return kvs


def projector_kvs(dim=2048, name="Tiny Proj"):
    return [
        ("general.architecture", "clip"),
        ("general.type", "mmproj"),
        ("general.name", name),
        ("clip.has_vision_encoder", True),
        ("clip.vision.projection_dim", dim),
    ]


class _IsolatedCache(unittest.TestCase):
    """Point the on-disk header cache at a temp dir and clear the memory caches."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cache_file = self.root / "data" / gguf_info.CACHE_FILE_NAME
        self._patch = mock.patch.object(gguf_info, "_cache_file", lambda: self.cache_file)
        self._patch.start()
        gguf_info._CACHE.clear()
        gguf_info._DISK_CACHE = None

    def tearDown(self):
        self._patch.stop()
        gguf_info._CACHE.clear()
        gguf_info._DISK_CACHE = None
        self.tmp.cleanup()


# ---------------------------------------------------------------------------------------------
# 3. Capability badges
# ---------------------------------------------------------------------------------------------
class CapabilityBadgeTests(_IsolatedCache):
    def test_filename_patterns(self):
        cases = {
            "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf": {"Chat", "Code"},
            "Codestral-22B-v0.1-Q4_K_M.gguf": {"Chat", "Code"},
            "Qwen3-30B-A3B-abliterated.Q4_K_M.gguf": {"Chat", "Code", "MoE", "Uncensored"},
            "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf": {"Chat", "Code", "Uncensored"},
            "L3.2-8X3B-MOE-Dark-Champion-Inst-18.4B-uncen-ablit_D_AU-Q4_k_s.gguf": {"Chat", "Code", "MoE", "Uncensored"},
            "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf": {"Chat", "Code", "Thinking"},
            "Llama-3.1-8B-Instruct-Q6_K.gguf": {"Chat", "Code"},
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(set(detect_capabilities(Path(name))), expected)

    def test_embedding_models_are_not_chat(self):
        for name in ("nomic-embed-text-v1.5.Q8_0.gguf", "bge-m3-Q8_0.gguf", "mxbai-embed-large-v1-f16.gguf"):
            with self.subTest(name=name):
                caps = detect_capabilities(Path(name))
                self.assertIn("Embedding", caps)
                self.assertNotIn("Chat", caps)
        self.assertIn("Embedding", detect_capabilities(Path("model.gguf"), {"general.architecture": "nomic-bert"}))

    def test_projector_badge_is_distinct(self):
        self.assertEqual(detect_capabilities(Path("mmproj-F16.gguf")), ["Projector", "Vision"])
        self.assertEqual(
            detect_capabilities(Path("vision-f16.gguf"), {"general.type": "mmproj", "general.architecture": "clip"}),
            ["Projector", "Vision"],
        )
        self.assertTrue(is_projector_file("Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated.mmproj-f16.gguf"))
        self.assertFalse(is_projector_file("Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated.Q4_K_M.gguf"))

    def test_metadata_and_template_detection(self):
        path = self.root / "m" / "plain-name-Q4_K_M.gguf"
        build_gguf(path, model_kvs(arch="qwen3moe", template=QWEN3_TEMPLATE, extra=[("qwen3moe.expert_count", 128), ("qwen3moe.expert_used_count", 8), ("qwen3moe.embedding_length", 2048)]))
        info = describe_info(path)
        self.assertEqual(info["capabilities"], ["Chat", "Tools", "Thinking", "Code", "MoE"])
        self.assertEqual(info["expert_count"], 128)
        self.assertEqual(info["embedding_length"], 2048)
        self.assertFalse(info["is_projector"])
        plain = self.root / "m2" / "other-Q4_K_M.gguf"
        build_gguf(plain, model_kvs(template=PLAIN_TEMPLATE))
        self.assertEqual(describe_info(plain)["capabilities"], ["Chat", "Code"])

    def test_diffusion_weights_get_no_llm_badges(self):
        self.assertEqual(detect_capabilities(Path("Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf")), [])

    def test_template_found_after_large_vocab(self):
        """The chat template sits after a multi-MB vocab; the reader must still reach it."""
        path = self.root / "big" / "vocab-Q4_K_M.gguf"
        tokens = [f"tok{i:06d}" for i in range(80_000)]
        kvs = [("general.architecture", "qwen3"), ("tokenizer.ggml.tokens", tokens), ("tokenizer.chat_template", QWEN3_TEMPLATE)]
        build_gguf(path, kvs)
        self.assertGreater(path.stat().st_size, 1024 * 1024)
        meta = read_gguf_kv(path)
        self.assertEqual(meta.get("tokenizer.chat_template"), QWEN3_TEMPLATE)
        self.assertNotIn("tokenizer.ggml.tokens", meta)
        caps = describe_info(path)["capabilities"]
        self.assertIn("Tools", caps)
        self.assertIn("Thinking", caps)

    def test_reader_survives_corrupt_files(self):
        bad = self.root / "bad.gguf"
        bad.write_bytes(b"GGUF" + b"\xff" * 40)
        self.assertEqual(read_gguf_kv(bad), {})
        notgguf = self.root / "x.gguf"
        notgguf.write_bytes(b"hello world")
        self.assertEqual(read_gguf_kv(notgguf), {})

    def test_disk_cache_written_0600_and_reused(self):
        path = self.root / "c" / "cache-Q4_K_M.gguf"
        build_gguf(path, model_kvs(template=QWEN3_TEMPLATE))
        first = describe_info(path)
        gguf_info.flush_disk_cache()
        self.assertTrue(self.cache_file.is_file())
        self.assertEqual(stat.S_IMODE(self.cache_file.stat().st_mode), 0o600)
        gguf_info._CACHE.clear()
        gguf_info._DISK_CACHE = None
        with mock.patch.object(gguf_info, "read_gguf_kv", side_effect=AssertionError("header re-read")):
            again = describe_info(path)
        self.assertEqual(again["capabilities"], first["capabilities"])

    def test_legacy_capability_names_are_mapped(self):
        flags = normalize_enabled_capabilities(["Coding", "Reasoning", "MoE"], {"Reasoning": False})
        self.assertEqual(flags, {"Code": True, "Thinking": False, "MoE": True})

    def test_marketplace_categories_follow_new_names(self):
        self.assertTrue(_matches_category({"capabilities": ["Chat", "Code"]}, "coding"))
        self.assertTrue(_matches_category({"capabilities": ["Chat", "Thinking"]}, "reasoning"))
        self.assertFalse(_matches_category({"capabilities": ["Chat"]}, "coding"))


# ---------------------------------------------------------------------------------------------
# 2. mmproj pairing + command line
# ---------------------------------------------------------------------------------------------
class MmprojPairingTests(_IsolatedCache):
    def make(self, rel, kvs):
        path = self.root / rel
        build_gguf(path, kvs)
        return path

    def test_huihui_layout_pairs_named_projector(self):
        folder = "Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated-GGUF"
        model = self.make(f"{folder}/Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated.Q4_K_M.gguf",
                          model_kvs(arch="qwen3vlmoe", extra=[("qwen3vlmoe.embedding_length", 2048), ("qwen3vlmoe.expert_count", 128)]))
        named = self.make(f"{folder}/Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated.mmproj-f16.gguf", projector_kvs(2048))
        self.make(f"{folder}/mmproj-F16.gguf", projector_kvs(2048))
        self.assertEqual(len(projector_candidates(model)), 2)
        self.assertEqual(find_mmproj(model), named)
        caps = describe_info(model)["capabilities"]
        self.assertIn("Vision", caps)
        self.assertIn("MoE", caps)
        self.assertIn("Uncensored", caps)

    def test_single_model_folder_pairs_generic_projector(self):
        model = self.make("solo/Qwen3.8-27B-Q4_K_M.gguf", model_kvs(arch="qwen3", extra=[("qwen3.embedding_length", 5120)]))
        bf16 = self.make("solo/mmproj-model-BF16.gguf", projector_kvs(5120))
        self.assertEqual(find_mmproj(model), bf16)

    def test_dimension_mismatch_is_rejected(self):
        model = self.make("dims/Some-Model-Q4_K_M.gguf", model_kvs(extra=[("llama.embedding_length", 4096)]))
        self.make("dims/mmproj-F16.gguf", projector_kvs(2048))
        self.assertIsNone(find_mmproj(model))

    def test_ambiguous_folder_does_not_guess(self):
        model = self.make("multi/Alpha-7B-Q4_K_M.gguf", model_kvs())
        self.make("multi/Beta-7B-Q4_K_M.gguf", model_kvs())
        self.make("multi/mmproj-F16.gguf", projector_kvs())
        self.assertIsNone(find_mmproj(model))

    def test_projector_never_pairs_with_itself(self):
        proj = self.make("p/mmproj-F16.gguf", projector_kvs())
        self.assertIsNone(find_mmproj(proj))

    def runtime(self, model, **extra):
        rt = ServerRuntime(id="v", port=19001, model=str(model), context=2048)
        for key, value in extra.items():
            setattr(rt, key, value)
        return rt

    def test_build_command_modes(self):
        model = self.make("cmd/Vision-Model-Q4_K_M.gguf", model_kvs(extra=[("llama.embedding_length", 2048)]))
        proj = self.make("cmd/Vision-Model-mmproj-f16.gguf", projector_kvs(2048))
        binary = Path("/bin/llama-server")
        cmd = llama.build_command(binary, self.runtime(model))
        self.assertEqual(cmd[cmd.index("--mmproj") + 1], str(proj))
        self.assertNotIn("--mmproj", llama.build_command(binary, self.runtime(model, mmproj="none")))
        explicit = llama.build_command(binary, self.runtime(model, mmproj=str(proj)))
        self.assertEqual(explicit[explicit.index("--mmproj") + 1], str(proj))
        off = self.runtime(model, enabled_capabilities={"Vision": False})
        self.assertNotIn("--mmproj", llama.build_command(binary, off))
        user = self.runtime(model, extra_flags="--no-mmproj")
        self.assertNotIn("--mmproj", llama.build_command(binary, user))
        with self.assertRaises(HTTPException) as ctx:
            llama.build_command(binary, self.runtime(model, mmproj=str(self.root / "missing-mmproj.gguf")))
        self.assertEqual(ctx.exception.status_code, 400)
        with self.assertRaises(HTTPException):
            llama.build_command(binary, self.runtime(model, mmproj=str(model)))  # not a projector

    def test_thinking_toggle_flag(self):
        model = self.make("think/Qwen3-8B-Q4_K_M.gguf", model_kvs(template=QWEN3_TEMPLATE))
        binary = Path("/bin/llama-server")
        on = llama.build_command(binary, self.runtime(model))
        self.assertNotIn("--reasoning-budget", on)
        off = llama.build_command(binary, self.runtime(model, thinking=False))
        self.assertEqual(off[off.index("--reasoning-budget") + 1], "0")
        cap_off = llama.build_command(binary, self.runtime(model, enabled_capabilities={"Thinking": False}))
        self.assertIn("--reasoning-budget", cap_off)
        user = llama.build_command(binary, self.runtime(model, thinking=False, extra_flags="--reasoning-budget -1"))
        self.assertEqual(user.count("--reasoning-budget"), 1)


# ---------------------------------------------------------------------------------------------
# SQLite persistence (servers_store) incl. migration of a v1.5.0 table
# ---------------------------------------------------------------------------------------------
class ServersStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "llm_dash.db"

    def tearDown(self):
        self.tmp.cleanup()

    def connect(self):
        conn = sqlite3.connect(self.db)
        conn.row_factory = sqlite3.Row
        return conn

    def test_migrates_v150_table_and_roundtrips(self):
        from contextlib import contextmanager

        from backend import servers_store

        old = """CREATE TABLE server_configs (id TEXT PRIMARY KEY, position INTEGER NOT NULL DEFAULT 0, name TEXT NOT NULL DEFAULT '',
        port INTEGER NOT NULL DEFAULT 1234, model TEXT NOT NULL DEFAULT '', standby_model TEXT NOT NULL DEFAULT '',
        ctx_size INTEGER NOT NULL DEFAULT 0, gpu_layers INTEGER NOT NULL DEFAULT 0, threads INTEGER NOT NULL DEFAULT 0,
        temp REAL NOT NULL DEFAULT 0.7, extra_flags TEXT NOT NULL DEFAULT '', lan_bind INTEGER NOT NULL DEFAULT 0,
        enabled_capabilities TEXT NOT NULL DEFAULT '{}', desired_running INTEGER NOT NULL DEFAULT 0,
        card TEXT NOT NULL DEFAULT '{}', start_payload TEXT NOT NULL DEFAULT '{}', updated_at REAL NOT NULL DEFAULT 0);"""
        with self.connect() as conn:
            conn.executescript(old)
            conn.execute("INSERT INTO server_configs (id, name, card) VALUES ('cpu', 'Cpu', '{}')")

        @contextmanager
        def fake_connect():
            conn = self.connect()
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

        with mock.patch.object(servers_store, "connect", fake_connect):
            legacy = servers_store.get_config("cpu")
            self.assertEqual(legacy["mmproj"], "auto")
            self.assertTrue(legacy["thinking"])
            saved = servers_store.upsert_card({"id": "cpu", "name": "Cpu", "mmproj": "/mnt/models/x/mmproj-F16.gguf", "thinking": False, "preset": "coding"})
            self.assertEqual(saved["mmproj"], "/mnt/models/x/mmproj-F16.gguf")
            self.assertFalse(saved["thinking"])
            self.assertEqual(saved["preset"], "coding")
            self.assertEqual(saved["card"]["mmproj"], "/mnt/models/x/mmproj-F16.gguf")
            self.assertFalse(saved["card"]["thinking"])
            bogus = servers_store.upsert_card({"id": "cpu", "mmproj": "../../etc/passwd", "thinking": True})
            self.assertEqual(bogus["mmproj"], "auto")
            servers_store.record_start("cpu", {"model": "/m.gguf", "mmproj": "none", "thinking": False})
            row = servers_store.get_config("cpu")
            self.assertEqual(row["mmproj"], "none")
            self.assertFalse(row["thinking"])
            self.assertTrue(row["desired_running"])


# ---------------------------------------------------------------------------------------------
# 5/6. Throughput, telemetry, RAM, download ETA
# ---------------------------------------------------------------------------------------------
class TelemetryAndEtaTests(unittest.TestCase):
    def setUp(self):
        throughput.reset()

    def tearDown(self):
        throughput.reset()

    def test_pp_tok_s_recorded_and_exposed(self):
        payload = {"usage": {"completion_tokens": 8}, "timings": {"predicted_per_second": 21.5, "prompt_per_second": 140.25}}
        throughput.record_from_response("srv", payload, 0.5)
        snap = throughput.snapshot()
        self.assertEqual(snap["prompt_tokens_per_sec"], 140.2)
        self.assertEqual(snap["last_prompt_tokens_per_sec"], 140.2)
        point = collector.history_point({"ts": 1, "host": {"memory": {"cached_gb": 9.5, "model_mmap_gb": 17.1}}, "gpu": {}, "throughput": snap})
        self.assertEqual(point["prompt_tokens_per_sec"], 140.2)
        self.assertEqual(point["memory_model_mmap_gb"], 17.1)

    def test_metrics_prompt_rate_parsed(self):
        parsed = throughput.parse_metrics("llamacpp:prompt_tokens_seconds 95.5\nllamacpp:predicted_tokens_seconds 20.0\n")
        self.assertEqual(parsed["prompt_tps"], 95.5)

    def test_ram_breakdown(self):
        class Mem:
            total = 32 * 1024**3
            used = 2 * 1024**3
            percent = 6.2
            available = 28 * 1024**3
            cached = 17 * 1024**3
            buffers = 1 * 1024**3

        with mock.patch.object(host, "model_mmap_bytes", return_value=16 * 1024**3):
            mem = host.memory_breakdown(Mem())
        self.assertEqual(mem["cached_gb"], 18.0)
        self.assertEqual(mem["model_mmap_gb"], 16.0)
        self.assertEqual(mem["available_gb"], 28.0)
        self.assertEqual(mem["used_gb"], 2.0)
        live = host.read_host()["memory"]
        for key in ("used_gb", "total_gb", "percent", "cached_gb", "model_mmap_gb", "available_gb"):
            self.assertIn(key, live)

    def test_model_mmap_reads_rssfile_of_our_processes(self):
        class P:
            returncode = None
            pid = os.getpid()

        fake_runner = mock.Mock()
        fake_runner._procs = {"a": P()}
        with mock.patch("backend.runner.llama.get_runner", return_value=fake_runner):
            self.assertGreaterEqual(host.model_mmap_bytes(), 0)
        self.assertGreater(host._status_kb(os.getpid(), "VmRSS"), 0)

    def test_download_eta(self):
        self.assertEqual(downloads.rolling_rate(0, 1000), 1000)
        self.assertAlmostEqual(downloads.rolling_rate(1000, 2000), 1200)
        self.assertEqual(downloads.estimate_eta(10_000, 4_000, 1_000), 6)
        self.assertIsNone(downloads.estimate_eta(0, 4_000, 1_000))
        self.assertIsNone(downloads.estimate_eta(10_000, 4_000, 0))
        job = {"id": "d", "repo_id": "o/r", "filename": "f.gguf", "basename": "f.gguf", "target_folder": "/t",
               "total_bytes": 100 * 1024**2, "downloaded_bytes": 40 * 1024**2, "speed_bps": 9 * 1024**2,
               "avg_bps": 10 * 1024**2, "status": "downloading"}
        public = downloads._public_job(job)
        self.assertEqual(public["eta_seconds"], 6)
        self.assertEqual(public["avg_bps"], 10 * 1024**2)
        self.assertIsNone(downloads._public_job({**job, "status": "completed"})["eta_seconds"])


# ---------------------------------------------------------------------------------------------
# Live API: fake llama-server records argv; Test endpoint, models API, restore keeps settings
# ---------------------------------------------------------------------------------------------
FAKE_SERVER_V151 = textwrap.dedent(
    """
    import json, os, sys, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    port = int(sys.argv[sys.argv.index("--port") + 1])
    alias = sys.argv[sys.argv.index("--alias") + 1]
    argv_file = os.environ.get("FAKE_ARGV_FILE")
    if argv_file:
        with open(argv_file, "a") as fh:
            fh.write(json.dumps(sys.argv[1:]) + "\\n")
    class H(BaseHTTPRequestHandler):
        def _send(self, payload, code=200, ctype="application/json"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path == "/health":
                return self._send({"status": "ok"})
            if self.path == "/v1/models":
                return self._send({"object": "list", "data": [{"id": alias, "object": "model"}]})
            if self.path == "/metrics":
                return self._send(b"llamacpp:prompt_tokens_seconds 88.5\\nllamacpp:predicted_tokens_seconds 19.5\\n", ctype="text/plain")
            self.send_error(404)
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/v1/chat/completions":
                time.sleep(0.05)
                return self._send({
                    "id": "x", "object": "chat.completion", "model": alias,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 14, "completion_tokens": 2, "total_tokens": 16},
                    "timings": {"prompt_n": 14, "prompt_per_second": 123.4, "predicted_n": 2, "predicted_per_second": 23.4},
                    "echo_temperature": body.get("temperature"),
                })
            self.send_error(404)
        def log_message(self, *a):
            return
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
    """
)


class LiveStage2ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        vl = self.root / "models" / "Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated-GGUF"
        self.model = vl / "Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated.Q4_K_M.gguf"
        build_gguf(self.model, model_kvs(arch="qwen3vlmoe", template=QWEN3_TEMPLATE,
                                         extra=[("qwen3vlmoe.embedding_length", 2048), ("qwen3vlmoe.expert_count", 128)]))
        self.proj = vl / "Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated.mmproj-f16.gguf"
        build_gguf(self.proj, projector_kvs(2048))
        build_gguf(vl / "mmproj-F16.gguf", projector_kvs(2048))
        fake = self.root / "core" / "llama-server"
        fake.parent.mkdir(parents=True, exist_ok=True)
        fake.write_text(f"#!{sys.executable}\n" + FAKE_SERVER_V151)
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        self.argv_file = self.root / "argv.jsonl"
        self.live = _LiveServer(self.root, _free_port(), {"FAKE_ARGV_FILE": str(self.argv_file)})
        self.live.start()
        call(self.live.base, "/api/dev-emulator", "POST", {"enabled": False})
        call(self.live.base, "/api/models/folders", "POST", {"path": str(self.root / "models"), "recursive": True})

    def tearDown(self):
        try:
            for item in call(self.live.base, "/api/servers")[1]["servers"]:
                call(self.live.base, f"/api/servers/{item['id']}/stop", "POST", {})
        except Exception:
            pass
        self.live.stop()
        self.tmp.cleanup()

    def argvs(self):
        if not self.argv_file.exists():
            return []
        return [json.loads(line) for line in self.argv_file.read_text().splitlines() if line.strip()]

    def payload(self, **extra):
        body = {"id": "vl", "name": "VL", "port": _free_port(), "model": str(self.model), "context": 4096, "threads": 2}
        body.update(extra)
        return body

    def test_1_models_api_badges_and_pairing(self):
        status, data, _ = call(self.live.base, "/api/models")
        self.assertEqual(status, 200, data)
        by_name = {item["filename"]: item for item in data["models"]}
        main = by_name[self.model.name]
        self.assertFalse(main["is_projector"])
        self.assertEqual(main["mmproj"], str(self.proj.resolve()))
        self.assertEqual(len(main["mmproj_candidates"]), 2)
        for cap in ("Chat", "Vision", "Tools", "Thinking", "MoE", "Uncensored"):
            self.assertIn(cap, main["capabilities"])
        proj = by_name["mmproj-F16.gguf"]
        self.assertTrue(proj["is_projector"])
        self.assertEqual(proj["capabilities"], ["Projector", "Vision"])
        cache = self.root / "data" / gguf_info.CACHE_FILE_NAME
        self.assertTrue(cache.is_file())
        self.assertEqual(stat.S_IMODE(cache.stat().st_mode), 0o600)

    def test_2_start_passes_mmproj_and_test_endpoint(self):
        status, data, _ = call(self.live.base, "/api/servers/vl/start", "POST", self.payload(thinking=False))
        self.assertEqual(status, 200, data)
        self.live.wait_status("vl", {"running"})
        argv = self.argvs()[-1]
        self.assertEqual(argv[argv.index("--mmproj") + 1], str(self.proj.resolve()))
        self.assertEqual(argv[argv.index("--reasoning-budget") + 1], "0")
        rt = self.live.runtime("vl")
        self.assertEqual(rt["mmproj_path"], str(self.proj.resolve()))
        self.assertFalse(rt["thinking"])

        status, result, _ = call(self.live.base, "/api/servers/vl/test", "POST", {})
        self.assertEqual(status, 200, result)
        self.assertTrue(result["ok"])
        self.assertTrue(result["healthy"])
        self.assertEqual(result["pp_tps"], 123.4)
        self.assertEqual(result["tg_tps"], 23.4)
        self.assertGreater(result["latency_ms"], 0)
        self.assertEqual(result["reply"], "OK")
        self.assertTrue(any("server test OK" in msg for msg in self.live.logs()))
        tele = call(self.live.base, "/api/telemetry")[1]
        tp = (tele.get("current") or tele).get("throughput") or {}
        self.assertIn("prompt_tokens_per_sec", tp)
        self.assertIn("last_prompt_tokens_per_sec", tp)

    def test_3_test_endpoint_requires_running(self):
        status, data, _ = call(self.live.base, "/api/servers/nope/test", "POST", {})
        self.assertEqual(status, 404)
        call(self.live.base, "/api/servers/config/idle", "PUT", {"card": {"id": "idle", "name": "Idle"}})
        call(self.live.base, "/api/servers/idle/start", "POST", self.payload(id="idle", model=str(self.root / "missing.gguf")))
        self.live.wait_status("idle", {"error"})
        status, data, _ = call(self.live.base, "/api/servers/idle/test", "POST", {})
        self.assertEqual(status, 409, data)

    def test_4_mmproj_none_and_settings_survive_restart(self):
        call(self.live.base, "/api/servers/config/vl", "PUT", {"card": {"id": "vl", "name": "VL", "mmproj": "none", "thinking": True, "preset": "creative"}})
        status, data, _ = call(self.live.base, "/api/servers/vl/start", "POST", self.payload(mmproj="none"))
        self.assertEqual(status, 200, data)
        self.live.wait_status("vl", {"running"})
        self.assertNotIn("--mmproj", self.argvs()[-1])
        self.assertNotIn("--reasoning-budget", self.argvs()[-1])
        self.live.stop()
        self.live.start()
        self.live.wait_status("vl", {"running"}, timeout=30)
        self.assertNotIn("--mmproj", self.argvs()[-1])
        cfg = {item["id"]: item for item in call(self.live.base, "/api/servers/config")[1]["servers"]}["vl"]
        self.assertEqual(cfg["mmproj"], "none")
        self.assertEqual(cfg["preset"], "creative")
        self.assertTrue(cfg["card"]["thinking"])

    def test_5_explicit_projector_and_bad_path(self):
        other = self.model.parent / "mmproj-F16.gguf"
        call(self.live.base, "/api/servers/vl/start", "POST", self.payload(mmproj=str(other)))
        self.live.wait_status("vl", {"running"})
        argv = self.argvs()[-1]
        self.assertEqual(argv[argv.index("--mmproj") + 1], str(other))
        call(self.live.base, "/api/servers/vl/stop", "POST", {})
        call(self.live.base, "/api/servers/vl/start", "POST", self.payload(mmproj="/etc/mmproj-evil.gguf"))
        rt = self.live.wait_status("vl", {"error"})
        self.assertIn("projector", rt["error"].lower())

    def test_6_legacy_capability_patch_names(self):
        call(self.live.base, "/api/servers/vl/start", "POST", self.payload(detected_capabilities=["Chat", "Reasoning", "Coding"]))
        self.live.wait_status("vl", {"running"})
        rt = self.live.runtime("vl")
        self.assertIn("Thinking", rt["detected_capabilities"])
        self.assertIn("Code", rt["detected_capabilities"])
        status, data, _ = call(self.live.base, "/api/servers/vl/capabilities", "PATCH", {"capability": "Reasoning", "enabled": False})
        self.assertEqual(status, 200, data)
        self.assertFalse(data["enabled_capabilities"]["Thinking"])


# ---------------------------------------------------------------------------------------------
# Frontend contracts (all 4 themes, mobile) and version
# ---------------------------------------------------------------------------------------------
class FrontendStage2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = (ROOT / "frontend/js/app.js").read_text()
        cls.market = (ROOT / "frontend/js/marketplace.js").read_text()
        cls.index = (ROOT / "frontend/index.html").read_text()
        cls.css = (ROOT / "frontend/css/styles.css").read_text()

    def test_version_bumped(self):
        self.assertIn(f'__version__ = "{__version__}"', (ROOT / "backend/__init__.py").read_text())
        self.assertIn(f'version = "{__version__}"', (ROOT / "pyproject.toml").read_text())
        self.assertIn(f'id="footer-version">Anvil-LLM v{__version__}', self.index)
        self.assertIn(f'id="version-pill">v{__version__}', self.index)
        self.assertIn(f"Anvil-LLM v{__version__}", (ROOT / "frontend/licenses.html").read_text())
        self.assertIn(f'"v{__version__}"', self.app)
        self.assertNotIn("Anvil LLM", self.index)

    def test_library_actions_cell_is_a_real_table_cell(self):
        self.assertIn('actionsCell.className = "actions-cell"', self.app)
        self.assertIn('actions.className = "row-actions actions-wrap"', self.app)
        # v1.5.2 removed the Folder column (LOCAL / NAS pill instead).
        self.assertIn("tr.append(checkCell, name, quant, size, actionsCell)", self.app)
        lib = self.app[self.app.index("function renderLibraryTable()"):self.app.index("function scanToast")]
        self.assertNotIn('actions.className = "row-actions";', lib)
        self.assertIn(".library-table td.actions-cell {\n  display: table-cell;", self.css)
        self.assertIn(".library-table .actions-wrap {", self.css)

    def test_capability_badges_and_projector(self):
        for cap in ("Tools", "Thinking", "Code", "Embedding", "MoE", "Uncensored", "Projector"):
            self.assertIn(f"{cap}: {{ label:", self.app)
            self.assertIn(f".cap-pill--{cap.lower()}", self.css)
        self.assertIn("CAPABILITY_ALIASES", self.app)
        self.assertIn("if (model.is_projector) return;", self.app)
        self.assertIn('[data-theme="high-contrast"] .cap-pill--projector', self.css)

    def test_server_card_controls(self):
        for needle in ('id="instance-mmproj"', 'id="instance-thinking"', 'data-preset="coding"', 'data-preset="creative"',
                       'data-preset="low-vram"', "Vision Projector (mmproj)", "--reasoning-budget 0", "function applyModelPreset",
                       "mmproj: normalizeMmprojChoice(server.mmproj)", "thinking: server.thinking !== false",
                       "/test`", "function testServerInstance", "server-test-pill"):
            self.assertIn(needle, self.app)
        self.assertIn("temperature: 0.2", self.app)
        self.assertIn("temperature: 0.85", self.app)
        self.assertIn("context: 4096", self.app)

    def test_pp_strip_above_tg_and_ram_breakdown(self):
        self.assertLess(self.index.index('id="pp-strip"'), self.index.index('id="throughput-strip"'))
        self.assertIn('data-series="pp"', self.index)
        self.assertIn("pp tok/s", self.index)
        self.assertIn("tg tok/s", self.index)
        for rid in ("ram-used", "ram-cached", "ram-mmap", "ram-available"):
            self.assertIn(f'id="{rid}"', self.index)
        self.assertIn('if (key === "pp")', self.app)
        self.assertIn("function applyRamBreakdown", self.app)

    def test_download_eta_ui(self):
        self.assertIn("function formatEta", self.market)
        self.assertIn("job.eta_seconds", self.market)

    def test_v150_features_kept(self):
        self.assertIn("/licenses#license-gguf-radar", self.index)
        self.assertIn("instance-lan-bind", self.app)
        self.assertIn("httpx.AsyncClient(timeout=limit", (ROOT / "backend/runner/router.py").read_text())  # v1.6.2i: limit is the adjustable setting, default 600
        self.assertTrue((ROOT / "backend/radar/LICENSE-gguf-radar").is_file())
        for theme in ("copper", "steel", "emerald", "high-contrast"):
            self.assertIn(f'[data-theme="{theme}"]', self.css)


if __name__ == "__main__":
    unittest.main()
