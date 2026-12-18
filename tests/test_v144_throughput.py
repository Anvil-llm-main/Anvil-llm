"""v1.4.4: live tok/s in Dashboard telemetry."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import tempfile
import textwrap
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from subprocess import DEVNULL, Popen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ggufutil import write_gguf_with_metadata  # noqa: E402

from backend import __version__, throughput  # noqa: E402
from backend.runner import llama  # noqa: E402
from backend.runner.base import ServerRuntime  # noqa: E402
from backend.runner.dev_emulator import DevEmulatorRunner  # noqa: E402
from backend.telemetry import collector  # noqa: E402

METRICS_TEXT = """\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 120
# HELP llamacpp:tokens_predicted_total Number of generation tokens processed.
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 480
# HELP llamacpp:prompt_tokens_seconds Average prompt throughput in tokens/s.
# TYPE llamacpp:prompt_tokens_seconds gauge
llamacpp:prompt_tokens_seconds 210.5
# HELP llamacpp:predicted_tokens_seconds Average generation throughput in tokens/s.
# TYPE llamacpp:predicted_tokens_seconds gauge
llamacpp:predicted_tokens_seconds 55.5
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing 2
llamacpp:requests_deferred 0
llamacpp:n_busy_slots_per_decode NaN
"""


def sse(*items) -> bytes:
    return "".join(f"data: {json.dumps(i) if not isinstance(i, str) else i}\n\n" for i in items).encode()


class ParsingTests(unittest.TestCase):
    def setUp(self):
        throughput.reset()

    def test_parse_llama_metrics(self):
        parsed = throughput.parse_metrics(METRICS_TEXT)
        self.assertEqual(parsed["predicted_tps"], 55.5)
        self.assertEqual(parsed["prompt_tps"], 210.5)
        self.assertEqual(parsed["requests_processing"], 2.0)
        self.assertEqual(parsed["tokens_predicted_total"], 480.0)
        self.assertEqual(parsed["prompt_tokens_total"], 120.0)
        self.assertNotIn("n_busy_slots_per_decode", parsed)
        self.assertEqual(throughput.parse_metrics("garbage\n\nllamacpp:predicted_tokens_seconds nan\n"), {})
        self.assertEqual(throughput.parse_metrics(""), {})

    def test_timings_and_usage_fallback(self):
        self.assertEqual(throughput.timings_from_response({"timings": {"predicted_per_second": 41.25, "prompt_per_second": 300}}), (41.25, 300.0))
        self.assertEqual(throughput.timings_from_response({"nope": 1}), (0.0, 0.0))
        self.assertEqual(throughput.record_from_response("i", {"timings": {"predicted_per_second": 33.3}, "usage": {"completion_tokens": 10}}, 9.0), 33.3)
        # no timings: tokens / elapsed
        self.assertAlmostEqual(throughput.record_from_response("j", {"usage": {"completion_tokens": 40}}, 2.0), 20.0)
        self.assertEqual(throughput.record_from_response("k", {"usage": {}}, 1.0), 0.0)

    def test_stream_tracker_handles_split_chunks_and_final_timings(self):
        tracker = throughput.StreamTracker("s1")
        self.assertEqual(throughput.snapshot()["active_requests"], 1)
        frames = [{"choices": [{"delta": {"content": f"t{i}"}}]} for i in range(6)]
        final = {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": {"predicted_per_second": 47.5, "prompt_per_second": 99.0}}
        raw = sse(*frames, final, "[DONE]")
        for index in range(0, len(raw), 7):  # arbitrary chunk boundaries mid-line
            tracker.feed(raw[index:index + 7])
            time.sleep(0.002)
        tracker.finish()
        tracker.finish()  # idempotent
        snap = throughput.snapshot()
        self.assertEqual(snap["active_requests"], 0)
        self.assertEqual(snap["tokens_per_sec"], 47.5)
        self.assertEqual(snap["prompt_tokens_per_sec"], 99.0)
        self.assertEqual(snap["total_tokens"], 6)
        self.assertEqual(snap["source"], "live")

    def test_stream_without_timings_uses_delta_rate(self):
        tracker = throughput.StreamTracker("s2")
        for index in range(8):
            tracker.feed(sse({"choices": [{"text": "x"}]}))
            time.sleep(0.01)
        tracker.finish()
        snap = throughput.snapshot()
        self.assertGreater(snap["tokens_per_sec"], 5.0)
        self.assertEqual(snap["total_tokens"], 8)

    def test_hold_then_idle_with_last_retained(self):
        now = time.time()
        throughput.record_generation("h", completion_tokens=20, predicted_per_second=30.0, now=now)
        live = throughput.snapshot(now + 1)
        self.assertEqual((live["tokens_per_sec"], live["source"]), (30.0, "live"))
        idle = throughput.snapshot(now + throughput.HOLD_SECONDS + 5)
        self.assertEqual(idle["tokens_per_sec"], 0.0)
        self.assertEqual(idle["source"], "idle")
        self.assertEqual(idle["last_tokens_per_sec"], 30.0)
        self.assertEqual(idle["last_at"], now)

    def test_idle_payload_shape(self):
        snap = throughput.snapshot()
        self.assertEqual(
            set(snap),
            {"tokens_per_sec", "prompt_tokens_per_sec", "active_requests", "total_tokens", "last_tokens_per_sec", "last_prompt_tokens_per_sec", "last_at", "source", "last_updated", "requests", "inflight_count"},
        )
        self.assertEqual((snap["tokens_per_sec"], snap["active_requests"], snap["source"], snap["last_at"]), (0.0, 0, "idle", None))


class EmulatorAndCollectorTests(unittest.TestCase):
    def setUp(self):
        throughput.reset()

    def test_emulated_chat_reports_simulated_tps_then_idle(self):
        runtime = ServerRuntime(id="emu", model_name="qwen-emu", emulated=True)
        runtime.enabled_capabilities = {}
        before = throughput.snapshot()
        self.assertEqual((before["tokens_per_sec"], before["source"]), (0.0, "idle"))
        payload = DevEmulatorRunner().openai_chat(runtime, {"messages": [{"role": "user", "content": "hi"}]})
        self.assertGreater(payload["timings"]["predicted_per_second"], 10)
        snap = throughput.snapshot()
        self.assertGreater(snap["tokens_per_sec"], 10.0)
        self.assertEqual(snap["source"], "emulated")
        later = throughput.snapshot(time.time() + throughput.HOLD_SECONDS + 2)
        self.assertEqual((later["tokens_per_sec"], later["source"]), (0.0, "idle"))
        self.assertGreater(later["last_tokens_per_sec"], 10.0)

    def test_telemetry_snapshot_and_history_include_throughput(self):
        throughput.record_generation("c", completion_tokens=10, predicted_per_second=25.0)
        snap = collector.take_snapshot()
        self.assertIn("throughput", snap)
        self.assertEqual(snap["throughput"]["tokens_per_sec"], 25.0)
        point = collector.history_point(snap)
        self.assertEqual(point["tokens_per_sec"], 25.0)
        throughput.reset()
        self.assertEqual(collector.take_snapshot()["throughput"]["tokens_per_sec"], 0.0)

    def test_llama_command_enables_metrics(self):
        runtime = ServerRuntime(id="s", port=1240, model="/m/t.gguf", model_name="t", context=2048, layers=0)
        runtime.config = {}
        self.assertIn("--metrics", llama.build_command(Path("/opt/core/llama-server"), runtime))

    def test_poll_metrics_is_safe_without_servers(self):
        asyncio.run(throughput.poll_metrics())
        self.assertEqual(throughput.snapshot()["source"], "idle")


class MetricsDisabledTests(unittest.TestCase):
    def test_501_backs_off_quietly_and_proxy_capture_still_works(self):
        import httpx

        throughput.reset()
        runtime = ServerRuntime(id="old", port=19999, status="running")

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("authorization"), "Bearer k")
            return httpx.Response(501, json={"error": {"message": "metrics disabled"}})

        async def go():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                await throughput._poll_one(client, runtime, {"Authorization": "Bearer k"})
                await throughput._poll_one(client, runtime, {"Authorization": "Bearer k"})  # skipped by backoff

        asyncio.run(go())
        self.assertEqual(throughput.snapshot()["tokens_per_sec"], 0.0)
        throughput.record_from_response("old", {"timings": {"predicted_per_second": 12.5}}, 1.0)
        self.assertEqual(throughput.snapshot()["tokens_per_sec"], 12.5)


FAKE_SERVER = textwrap.dedent(
    """
    import json, os, sys, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    port = int(sys.argv[sys.argv.index("--port") + 1])
    alias = sys.argv[sys.argv.index("--alias") + 1]
    key = os.environ.get("LLAMA_API_KEY", "")
    with_metrics = "--metrics" in sys.argv
    METRICS = open(os.environ["FAKE_METRICS_FILE"]).read() if with_metrics else ""
    print("fake args: " + " ".join(sys.argv[1:]), flush=True)
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def _send(self, payload, code=200, ctype="application/json"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def _ok(self):
            return not key or self.headers.get("Authorization") == "Bearer " + key
        def do_GET(self):
            if self.path == "/health":
                return self._send({"status": "ok"})
            if not self._ok():
                return self._send({"error": {"message": "Invalid API Key"}}, 401)
            if self.path == "/metrics":
                if not with_metrics:
                    return self._send({"error": {"message": "metrics disabled"}}, 501)
                return self._send(METRICS.encode(), ctype="text/plain")
            if self.path == "/v1/models":
                return self._send({"object": "list", "data": [{"id": alias, "object": "model"}]})
            self.send_error(404)
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length) or b"{}")
            if not self._ok():
                return self._send({"error": {"message": "Invalid API Key"}}, 401)
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                def chunk(data):
                    raw = data.encode()
                    self.wfile.write(("%x\\r\\n" % len(raw)).encode() + raw + b"\\r\\n")
                    self.wfile.flush()
                for i in range(6):
                    chunk("data: " + json.dumps({"choices": [{"delta": {"content": "w%d " % i}}]}) + "\\n\\n")
                    time.sleep(0.01)
                chunk("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": {"predicted_per_second": 71.5, "prompt_per_second": 400.0}}) + "\\n\\n")
                chunk("data: [DONE]\\n\\n")
                self.wfile.write(b"0\\r\\n\\r\\n")
                return
            text = (req.get("messages") or [{"content": ""}])[-1]["content"]
            self._send({"object": "chat.completion", "model": alias,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "real:" + text}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 12},
                        "timings": {"predicted_per_second": 33.3, "prompt_per_second": 120.0, "predicted_n": 12}})
        def log_message(self, *a):
            return
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
    """
)


def call(base, path, method="GET", payload=None, headers=None, timeout=30):
    body = json.dumps(payload).encode() if payload is not None else None
    hdrs = dict(headers or {})
    if body:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=body, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
            return resp.status, (json.loads(raw) if raw.startswith(("{", "[")) else raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"detail": raw}


class LiveTelemetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.model = root / "models" / "Tiny-Q4_K_M.gguf"
        cls.model.parent.mkdir(parents=True)
        write_gguf_with_metadata(cls.model, {})
        fake = root / "core" / "llama-server"
        fake.parent.mkdir(parents=True)
        fake.write_text(f"#!{sys.executable}\n" + FAKE_SERVER)
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        (root / "metrics.txt").write_text(METRICS_TEXT)
        env = os.environ.copy()
        env.update(
            {
                "LLM_DASH_DATA_DIR": str(root / "data"),
                "LLM_DASH_LLAMA_SERVER": str(fake),
                "LLM_DASH_LLAMA_CORE_DIR": str(root / "llama-core"),
                "FAKE_METRICS_FILE": str(root / "metrics.txt"),
            }
        )
        cls.base = "http://127.0.0.1:8786"
        cls.proc = Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8786", "--log-level", "warning"],
            cwd=str(ROOT), env=env, stdout=DEVNULL, stderr=DEVNULL,
        )
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                if call(cls.base, "/api/health", timeout=2)[0] == 200:
                    break
            except Exception:
                time.sleep(0.2)
        call(cls.base, "/api/dev-emulator", "POST", {"enabled": False})
        call(cls.base, "/api/settings", "POST", {"unified_router_enabled": True})

    @classmethod
    def tearDownClass(cls):
        try:
            call(cls.base, "/api/servers/tp/stop", "POST", {})
        except Exception:
            pass
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=10)
        except Exception:
            cls.proc.kill()
        cls.tmp.cleanup()

    def tp(self):
        return call(self.base, "/api/telemetry")[1]["current"]["throughput"]

    def wait_tp(self, predicate, timeout=8.0):
        deadline = time.time() + timeout
        last = {}
        while time.time() < deadline:
            last = self.tp()
            if predicate(last):
                return last
            time.sleep(0.25)
        self.fail(f"throughput never matched: {last}")

    def test_end_to_end(self):
        idle = self.tp()
        self.assertEqual((idle["tokens_per_sec"], idle["source"]), (0.0, "idle"))
        status, body = call(self.base, "/api/servers/tp/start", "POST", {"name": "TP", "port": 18811, "model": str(self.model), "model_name": "tiny", "threads": 1})
        self.assertEqual(status, 200, body)
        deadline = time.time() + 20
        while time.time() < deadline:
            runtime = next(s for s in call(self.base, "/api/servers")[1]["servers"] if s["id"] == "tp")
            if runtime["status"] == "running":
                break
            time.sleep(0.2)
        self.assertEqual(runtime["status"], "running")

        # llama-server was launched with --metrics, and its /metrics is polled by the telemetry loop
        logs = " ".join(item["msg"] for item in call(self.base, "/api/logs")[1]["logs"])
        self.assertIn("--metrics", logs)
        snap = self.wait_tp(lambda t: t["tokens_per_sec"] >= 55.0)
        self.assertEqual(snap["tokens_per_sec"], 55.5)
        self.assertEqual(snap["prompt_tokens_per_sec"], 210.5)
        self.assertEqual(snap["active_requests"], 2)
        self.assertEqual(snap["source"], "live")
        self.assertEqual(snap["total_tokens"], 0)

        # built-in Chat tester records timings.predicted_per_second
        status, chat = call(self.base, "/api/servers/tp/v1/chat/completions", "POST", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, chat)
        got = self.wait_tp(lambda t: t["last_tokens_per_sec"] == 33.3)
        self.assertGreaterEqual(got["total_tokens"], 12)

        # unified /v1 streaming SSE (e.g. Open WebUI): timings from the final chunk
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"model": "tiny", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            streamed = resp.read().decode()
        self.assertIn("[DONE]", streamed)
        last = self.wait_tp(lambda t: t["last_tokens_per_sec"] == 71.5)
        self.assertGreaterEqual(last["total_tokens"], 18)

        # the telemetry history carries a tok/s value per sample for the sparkline
        history = call(self.base, "/api/telemetry")[1]["history"]
        self.assertTrue(all("throughput" in item for item in history))

    def test_websocket_payload_has_throughput(self):
        import websockets.sync.client as ws

        with ws.connect("ws://127.0.0.1:8786/ws/telemetry", open_timeout=5) as sock:
            hello = json.loads(sock.recv(timeout=5))
            self.assertEqual(hello["type"], "hello")
            self.assertIn("throughput", hello["current"])
            sample = json.loads(sock.recv(timeout=5))
            self.assertIn("tokens_per_sec", sample["current"]["throughput"])


class FrontendContractTests(unittest.TestCase):
    def test_strip_layout_and_wiring(self):
        index = (ROOT / "frontend/index.html").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        self.assertIn(f'__version__ = "{__version__}"', (ROOT / "backend/__init__.py").read_text())
        self.assertIn(f"Anvil-LLM v{__version__}", index)
        for needle in ('id="throughput-strip"', 'id="throughput-value"', 'id="throughput-state"', 'id="throughput-sub"',
                       'id="throughput-peak"', 'id="throughput-prompt"', 'data-series="tps"', "tok/s"):
            self.assertIn(needle, index)
        # strip sits inside the Telemetry card, below the 2x2 grid
        card = index.split('<article class="card telemetry-card">')[1].split('<article class="card instance-card">')[0]
        self.assertLess(card.index('class="metrics"'), card.index('id="throughput-strip"'))
        order = [index.find(f'data-metric="{name}"') for name in ("gpu", "cpu", "vram", "ram")]
        self.assertEqual(order, sorted(order))
        self.assertIn("function applyThroughput(", app)
        self.assertIn("applyThroughput(snapshot);", app)
        self.assertIn('snapshot.throughput?.tokens_per_sec', app)
        self.assertIn("Last: ${formatTps(last)} tok/s", app)
        self.assertIn("canvas.dataset.height", app)
        block = app.split("function applyThroughput(")[1].split("function seriesFromHistory")[0]
        self.assertNotIn("innerHTML", block)
        self.assertIn("/* ---- v1.4.4:", css)
        self.assertIn("var(--accent)", css.split("/* ---- v1.4.4:")[1])
        for text in (index, app):
            self.assertNotIn("onclick=", text)


if __name__ == "__main__":
    unittest.main()
