"""Edit and create panels keep the Model section, including the engine picker."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.licence_testing import install_pro, server_cmd  # noqa: E402
CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")


def _wait(url: str, timeout: float = 12) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(0.2)
    raise AssertionError(f"{url} did not start: {last}")


def _put_card(base: str, card: dict) -> None:
    body = json.dumps({"card": card}).encode()
    req = urllib.request.Request(
        f"{base}/api/servers/config/{card['id']}",
        data=body,
        method="PUT",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200


async def _chrome_eval(port: int, expression: str):
    import websockets

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as resp:
        tabs = json.loads(resp.read().decode())
    page = next(tab for tab in tabs if tab.get("type") == "page")
    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=8_000_000) as ws:
        await ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate", "params": {"expression": expression, "awaitPromise": True, "returnByValue": True}}))
        while True:
            message = json.loads(await ws.recv())
            if message.get("id") == 1:
                result = message.get("result", {}).get("result", {})
                if result.get("subtype") == "error":
                    raise AssertionError(result.get("description") or result)
                return result.get("value")


async def _chrome_shot(port: int, path: Path) -> None:
    import base64
    import websockets

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as resp:
        tabs = json.loads(resp.read().decode())
    page = next(tab for tab in tabs if tab.get("type") == "page")
    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=8_000_000) as ws:
        await ws.send(json.dumps({"id": 2, "method": "Page.captureScreenshot", "params": {"format": "png"}}))
        while True:
            message = json.loads(await ws.recv())
            if message.get("id") == 2:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(base64.b64decode(message["result"]["data"]))
                return


@pytest.mark.skipif(not CHROME, reason="Chrome is not installed")
def test_edit_and_create_panels_show_engine_picker(tmp_path):
    import asyncio

    data = tmp_path / "data"
    data.mkdir()
    port = 8766
    debug = 9223
    env = os.environ.copy()
    env["LLM_DASH_DATA_DIR"] = str(data)
    install_pro(data, env)
    server = subprocess.Popen(
        server_cmd(port),
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    chrome = None
    try:
        base = f"http://127.0.0.1:{port}"
        _wait(f"{base}/api/health")
        _put_card(base, {"id": "muse", "name": "Muse", "engine": "llama.cpp", "model": "", "port": 8101})
        _put_card(base, {"id": "strata1", "name": "Strata box", "engine": "strata", "model": "", "port": 8102})
        profile = tmp_path / "chrome"
        chrome = subprocess.Popen(
            [
                CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
                f"--user-data-dir={profile}", f"--remote-debugging-port={debug}",
                "--window-size=1400,1100", f"{base}/",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait(f"http://127.0.0.1:{debug}/json")
        time.sleep(1.5)

        async def check(server_id: str) -> dict:
            await _chrome_eval(debug, f"""
              (async () => {{
                const start = Date.now();
                while (!document.querySelector('[data-server-chevron="{server_id}"]') && Date.now() - start < 8000) {{
                  await new Promise((resolve) => setTimeout(resolve, 100));
                }}
                document.querySelector('[data-server-chevron="{server_id}"]')?.click();
                await new Promise((resolve) => setTimeout(resolve, 400));
                return true;
              }})()
            """)
            return await _chrome_eval(debug, """
              (() => {
                const panel = document.querySelector('.instance-settings-drawer .instance-panel');
                const section = panel?.querySelector('fieldset.ss-model');
                const engine = panel?.querySelector('#instance-engine');
                const model = panel?.querySelector('#instance-model');
                const visible = (node) => Boolean(node) && !node.hidden && !node.closest('[hidden]') && node.getClientRects().length > 0;
                return {
                  sectionVisible: visible(section),
                  engineVisible: visible(engine),
                  modelVisible: visible(model),
                  engineValue: engine?.value || '',
                  legend: section?.querySelector('legend')?.textContent || '',
                };
              })()
            """)

        llama = asyncio.run(check("muse"))
        assert llama["sectionVisible"], llama
        assert llama["engineVisible"], llama
        assert llama["modelVisible"], llama
        assert llama["engineValue"] == "llama.cpp"
        shot = Path("/opt/cursor/artifacts/edit-panel-model-section.png")
        asyncio.run(_chrome_shot(debug, shot))

        strata = asyncio.run(check("strata1"))
        assert strata["sectionVisible"], strata
        assert strata["engineVisible"], strata
        assert strata["engineValue"] == "strata"

        created = asyncio.run(_chrome_eval(debug, """
          (async () => {
            document.getElementById('add-server-btn')?.click();
            const start = Date.now();
            while (!document.querySelector('#new-server-settings #instance-engine') && Date.now() - start < 5000) {
              await new Promise((resolve) => setTimeout(resolve, 100));
            }
            const panel = document.querySelector('#new-server-settings');
            const section = panel?.querySelector('fieldset.ss-model');
            const engine = panel?.querySelector('#instance-engine');
            const visible = (node) => Boolean(node) && !node.hidden && !node.closest('[hidden]') && node.getClientRects().length > 0;
            const select = panel?.querySelector('#instance-engine');
            if (select) {
              select.value = 'strata';
              select.dispatchEvent(new Event('change', { bubbles: true }));
              await new Promise((resolve) => setTimeout(resolve, 300));
            }
            return {
              sectionVisible: visible(section),
              engineVisible: visible(engine),
              strataSectionVisible: visible(section),
              engineValue: engine?.value || '',
            };
          })()
        """))
        assert created["sectionVisible"], created
        assert created["engineVisible"], created
        assert created["strataSectionVisible"], created
    finally:
        if chrome is not None:
            chrome.terminate()
            chrome.wait(timeout=5)
        server.terminate()
        server.wait(timeout=5)


def _boot_panel(tmp_path, port: int, debug: int):
    data = tmp_path / "data"
    data.mkdir()
    env = os.environ.copy()
    env["LLM_DASH_DATA_DIR"] = str(data)
    install_pro(data, env)
    server = subprocess.Popen(
        server_cmd(port),
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    _wait(f"{base}/api/health")
    _put_card(base, {"id": "strata1", "name": "Strata box", "engine": "strata", "model": "", "port": 8102})
    chrome = subprocess.Popen(
        [
            CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
            f"--user-data-dir={tmp_path / 'chrome'}", f"--remote-debugging-port={debug}",
            "--window-size=1400,1100", f"{base}/",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait(f"http://127.0.0.1:{debug}/json")
    time.sleep(1.2)
    return server, chrome


@pytest.mark.skipif(not CHROME, reason="Chrome is not installed")
def test_strata_tensor_parallel_visible(tmp_path):
    import asyncio

    server, chrome = _boot_panel(tmp_path, 8767, 9224)
    try:
        result = asyncio.run(_chrome_eval(9224, """
          (async () => {
            const start = Date.now();
            while (!document.querySelector('[data-server-chevron="strata1"]') && Date.now() - start < 8000) {
              await new Promise((resolve) => setTimeout(resolve, 100));
            }
            document.querySelector('[data-server-chevron="strata1"]')?.click();
            const opened = Date.now();
            while (Date.now() - opened < 8000) {
              const status = document.querySelector('.instance-settings-drawer #instance-basalt-status')?.textContent || '';
              if (status) break;
              await new Promise((resolve) => setTimeout(resolve, 100));
            }
            await new Promise((resolve) => setTimeout(resolve, 200));
            const panel = document.querySelector('.instance-settings-drawer .instance-panel');
            const field = panel?.querySelector('#instance-strata-tp-field');
            const select = panel?.querySelector('#instance-strata-tp');
            const visible = (node) => Boolean(node) && !node.hidden && !node.closest('[hidden]') && node.getClientRects().length > 0;
            return {
              fieldVisible: visible(field),
              selectVisible: visible(select),
              options: [...(select?.options || [])].map((option) => option.textContent),
              value: select?.value || '',
            };
          })()
        """))
        assert result["fieldVisible"], result
        assert result["selectVisible"], result
        assert result["options"] == ["Off", "Auto", "2"], result
        assert result["value"] == "1", result
    finally:
        chrome.terminate()
        chrome.wait(timeout=5)
        server.terminate()
        server.wait(timeout=5)


@pytest.mark.skipif(not CHROME, reason="Chrome is not installed")
def test_q4_lite_per_gpu_reserve_disabled(tmp_path):
    import asyncio

    server, chrome = _boot_panel(tmp_path, 8768, 9225)
    try:
        result = asyncio.run(_chrome_eval(9225, """
          (async () => {
            const original = window.fetch.bind(window);
            window.fetch = async (url, options) => {
              const response = await original(url, options);
              if (!String(url).includes('/api/engines/strata/status')) return response;
              const data = await response.json();
              data.geometry = 'q4_lite';
              data.q4_lite = true;
              data.vram_reserve_note = 'q4-lite takes one VRAM reserve for every GPU. Per-card fields are not passed to this engine. Anvil uses the largest saved reserve.';
              data.gpus = [{ index: 0, name: 'T4' }, { index: 1, name: 'T4' }];
              return new Response(JSON.stringify(data), { status: 200, headers: { 'Content-Type': 'application/json' } });
            };
            const start = Date.now();
            while (!document.querySelector('[data-server-chevron="strata1"]') && Date.now() - start < 8000) {
              await new Promise((resolve) => setTimeout(resolve, 100));
            }
            document.querySelector('[data-server-chevron="strata1"]')?.click();
            const opened = Date.now();
            while (Date.now() - opened < 8000) {
              if (document.querySelectorAll('#instance-strata-vram-cards input').length >= 2) break;
              await new Promise((resolve) => setTimeout(resolve, 100));
            }
            const inputs = [...document.querySelectorAll('#instance-strata-vram-cards input')];
            const note = document.querySelector('#instance-strata-vram-cards .strata-reserve-note');
            return {
              count: inputs.length,
              disabled: inputs.map((input) => input.disabled),
              note: note?.textContent || '',
              noteVisible: Boolean(note) && !note.hidden && note.getClientRects().length > 0,
            };
          })()
        """))
        assert result["count"] >= 2, result
        assert result["disabled"] and all(result["disabled"]), result
        assert "q4-lite" in result["note"], result
        assert result["noteVisible"], result
    finally:
        chrome.terminate()
        chrome.wait(timeout=5)
        server.terminate()
        server.wait(timeout=5)
