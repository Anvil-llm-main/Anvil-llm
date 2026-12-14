"""v1.6.2h: dashboard Usage card: lifetime token totals, per-client breakdown, savings maths, /api/usage/stats."""

from __future__ import annotations

import asyncio
import importlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend
from backend import config, inflight, status_key, throughput, token_usage

v1 = importlib.import_module("backend.runner.router")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "DB_PATH", data / "llm_dash.db")
    token_usage._READY.clear()
    throughput.reset()
    inflight.reset()
    yield data
    token_usage._READY.clear()
    throughput.reset()
    inflight.reset()


@pytest.fixture
def client(env):
    app = FastAPI()
    app.include_router(token_usage.router)
    return TestClient(app)


# ------------------------------------------------------------------------------------- version
def test_version_162h():
    assert backend.__version__ == "1.6.2h"
    assert 'version = "1.6.2h"' in (ROOT / "pyproject.toml").read_text()
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "## v1.6.2h" in changelog and "Usage" in changelog.split("## v1.6.2h")[1].split("## v1.6.2g")[0]
    html = (ROOT / "frontend" / "index.html").read_text()
    assert "app.js?v=1.6.2h" in html and "styles.css?v=1.6.2h" in html
    assert '"version": "1.6.2h"' in (ROOT / "README.md").read_text()


# ------------------------------------------------------------------------------------- savings maths
def test_default_prices_are_an_example(env):
    prices = token_usage.get_prices()
    assert prices["input_per_million"] == 3.0 and prices["output_per_million"] == 15.0
    assert prices["currency"] == "$" and prices["is_default"] is True
    assert "Example" in prices["label"]


def test_savings_maths(env):
    assert token_usage.savings(0, 0) == 0
    assert token_usage.savings(1_000_000, 0) == 3.0
    assert token_usage.savings(0, 1_000_000) == 15.0
    assert token_usage.savings(1_000_000, 1_000_000) == 18.0
    assert token_usage.savings(5_200_000_000, 107_000_000) == pytest.approx(5200 * 3 + 107 * 15)
    assert token_usage.savings(500, 250, {"input_per_million": 10, "output_per_million": 20, "currency": "£"}) == pytest.approx(0.01)
    assert token_usage.savings(-5, -5) == 0


def test_bad_stored_prices_fall_back_to_defaults(env):
    config.set_setting("usage_price_input", "banana")
    config.set_setting("usage_price_output", "-4")
    prices = token_usage.get_prices()
    assert prices["input_per_million"] == 3.0 and prices["output_per_million"] == 15.0


# ------------------------------------------------------------------------------------- persistence
def test_totals_persist_across_restart(env):
    token_usage.record("srv", 1000, 200, model="Qwen", client="Cline")
    token_usage.record("srv", 500, 100, model="Qwen", client="Cline")
    token_usage._READY.clear()  # a fresh process opens the same file again
    totals = token_usage.lifetime()
    assert totals["prompt_tokens"] == 1500 and totals["completion_tokens"] == 300
    assert totals["total_tokens"] == 1800 and totals["requests"] == 2
    assert (env / "token_usage.db").exists()
    rows = token_usage.clients()
    assert len(rows) == 1 and rows[0]["client"] == "Cline" and rows[0]["model"] == "Qwen"
    assert rows[0]["prompt_tokens"] == 1500 and rows[0]["requests"] == 2


def test_per_client_and_model_breakdown(env):
    token_usage.record("srv", 100, 10, model="A", client="Cline")
    token_usage.record("srv", 900, 90, model="A", client="PartsLedger")
    token_usage.record("srv", 50, 5, model="B", client="Cline")
    token_usage.record("srv", 10, 1, model="A", client="")
    rows = {(r["client"], r["model"]): r for r in token_usage.clients()}
    assert set(rows) == {("Cline", "A"), ("PartsLedger", "A"), ("Cline", "B"), ("unknown", "A")}
    assert token_usage.clients()[0]["client"] == "PartsLedger"  # biggest first
    assert rows[("Cline", "B")]["saved"] == pytest.approx((50 * 3 + 5 * 15) / 1e6)
    assert token_usage.lifetime()["prompt_tokens"] == 1060


def test_image_requests_are_not_client_rows(env):
    token_usage.record("img", 0, 0, kind="image", model="sd", client="x")
    assert token_usage.clients() == []
    assert token_usage.lifetime()["requests"] == 1


def test_non_streaming_response_counts_with_client(env):
    payload = {"usage": {"prompt_tokens": 40, "completion_tokens": 12}, "timings": {"predicted_per_second": 20.0}}
    throughput.record_from_response("srv", payload, 1.0, client="curl/8.0")
    assert token_usage.lifetime()["prompt_tokens"] == 40
    assert token_usage.clients()[0]["client"] == "curl/8.0"


def test_streaming_response_counts_with_client(env):
    tracker = throughput.StreamTracker("srv", client="Cline/3.0")
    tracker.feed(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
    tracker.feed(b'data: {"choices":[],"usage":{"prompt_tokens":77,"completion_tokens":9},"timings":{"predicted_per_second":30.5,"prompt_per_second":210.0}}\n\n')
    tracker.feed(b"data: [DONE]\n\n")
    tracker.finish()
    tracker.finish()  # counted once
    totals = token_usage.lifetime()
    assert totals["prompt_tokens"] == 77 and totals["completion_tokens"] == 9 and totals["requests"] == 1
    assert token_usage.clients()[0]["client"] == "Cline/3.0"


def test_router_relay_passes_the_request_client(env):
    class Resp:
        async def aiter_bytes(self):
            yield b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":6}}\n\n'
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            pass

    class Http:
        async def aclose(self):
            pass

    class Runtime:
        id = "srv"

    req = inflight.begin("/v1/chat/completions", model="m", client="ParsLedger-App", stream=True)

    async def run():
        return [chunk async for chunk in v1._relay(Runtime(), Http(), Resp(), req)]

    assert len(asyncio.run(run())) == 2
    row = token_usage.clients()[0]
    assert row["client"] == "ParsLedger-App" and row["prompt_tokens"] == 5 and row["completion_tokens"] == 6


# ------------------------------------------------------------------------------------- endpoint
def test_stats_endpoint_shape_and_savings(client):
    token_usage.record("srv", 2_000_000, 1_000_000, model="Q", client="App")
    data = client.get("/api/usage/stats").json()
    assert data["totals"]["prompt_tokens"] == 2_000_000 and data["totals"]["completion_tokens"] == 1_000_000
    assert data["saved"] == pytest.approx(2 * 3 + 15)
    assert data["prices"]["currency"] == "$"
    assert data["clients"][0]["client"] == "App"
    live = data["live"]
    assert set(live) >= {"read_tps", "write_tps", "active", "servers", "requests"}


def test_stats_endpoint_live_requests(client):
    req = inflight.begin("/v1/chat/completions", model="Q", client="Cline", stream=True)
    live = client.get("/api/usage/stats").json()["live"]
    assert [r["client"] for r in live["requests"]] == ["Cline"]
    inflight.finish(req)


def test_prices_endpoint_saves_and_validates(client):
    data = client.put("/api/usage/prices", json={"input_per_million": 1.5, "output_per_million": 7.25, "currency": "£"}).json()
    assert data["prices"]["input_per_million"] == 1.5 and data["prices"]["output_per_million"] == 7.25
    assert data["prices"]["currency"] == "£" and data["prices"]["is_default"] is False
    assert client.get("/api/usage/stats").json()["prices"]["output_per_million"] == 7.25
    assert client.put("/api/usage/prices", json={"input_per_million": -1}).status_code == 422
    assert client.put("/api/usage/prices", json={"currency": "toolong"}).status_code == 422
    assert client.put("/api/usage/prices", json={"currency": "  "}).status_code == 422
    assert client.put("/api/usage/prices", json={"output_per_million": 1e9}).status_code == 422
    assert client.get("/api/usage/stats").json()["prices"]["input_per_million"] == 1.5


def test_reset_clears_totals_and_clients(client):
    token_usage.record("srv", 10, 10, model="Q", client="App")
    assert client.delete("/api/usage/tokens").json() == {"ok": True}
    data = client.get("/api/usage/stats").json()
    assert data["totals"]["total_tokens"] == 0 and data["saved"] == 0 and data["clients"] == []


def test_stats_endpoint_is_in_the_real_app_behind_auth_rules():
    main = importlib.import_module("backend.main")
    paths = set(main.app.openapi()["paths"])
    assert "/api/usage/stats" in paths and "/api/usage/prices" in paths
    assert "/api/usage/stats" in status_key.STATUS_KEY_ALLOW_GET
    assert "/api/usage/prices" not in status_key.STATUS_KEY_ALLOW_GET  # writes stay session-only


# ------------------------------------------------------------------------------------- frontend
def test_usage_card_sits_under_the_throughput_cards():
    html = (ROOT / "frontend" / "index.html").read_text()
    order = [html.index(marker) for marker in ('id="pp-strip"', 'id="throughput-strip"', 'id="usage-card"', 'class="card instance-card"')]
    assert order == sorted(order)
    for needle in ("usage-read", "usage-written", "usage-saved", "usage-modal", "usage-reset", "usage-price-input", "usage-clients-body"):
        assert needle in html


def test_usage_card_styles_use_theme_variables_only():
    css = (ROOT / "frontend" / "css" / "styles.css").read_text()
    block = css[css.index("v1.6.2h: dashboard Usage card"):]
    assert "color: var(--accent)" in block and "var(--border)" in block and "var(--font)" in block
    assert "@media (max-width: 560px)" in block
    assert "#" not in "".join(line.split(":", 1)[1] for line in block.splitlines() if ":" in line and "color" in line and not line.strip().startswith("/*"))


def test_usage_card_js_wiring():
    js = (ROOT / "frontend" / "js" / "usage_card.js").read_text()
    assert "prefers-reduced-motion" in js and "requestAnimationFrame" in js
    assert "/api/usage/stats" in js and "/api/usage/prices" in js and "window.confirm" in js
    app = (ROOT / "frontend" / "js" / "app.js").read_text()
    assert 'import { initUsageCard } from "./usage_card.js"' in app and "initUsageCard(" in app
    assert "data-rw-chip" in app or "rwChip" in app and "paintServerRwChip" in app


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_compact_number_format(tmp_path):
    src = (ROOT / "frontend" / "js" / "usage_card.js").read_text()
    module = tmp_path / "usage_card.mjs"
    module.write_text(src)
    script = tmp_path / "run.mjs"
    script.write_text(
        'import { compact } from "./usage_card.mjs";\n'
        "console.log(JSON.stringify([compact(5205316238), compact(107009095), compact(0), compact(842), compact(12345), "
        'compact(1500), compact(3.456, {money:true}), compact(99999999999999), compact(1e9)]));\n'
    )
    out = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["5.2B", "107M", "0", "842", "12.3K", "1.5K", "3.46", "100T", "1B"]
