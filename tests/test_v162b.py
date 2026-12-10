"""v1.6.2b: Civitai image-model search, civitai.red, proxy fallback, LoRA downloads as marketplace jobs."""

import asyncio
import json

import httpx
import pytest

from backend import net_proxy
from backend.media import loras


@pytest.fixture()
def store(monkeypatch):
    data: dict[str, str] = {}
    import backend.config as config

    monkeypatch.setattr(config, "get_setting", lambda key, default="": data.get(key, default))
    monkeypatch.setattr(config, "set_setting", lambda key, value: data.__setitem__(key, value))
    monkeypatch.setattr(net_proxy, "_socks_ok", lambda: False)
    return data


def test_civitai_hosts_include_red():
    for host in ("civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red", "civitai.green", "image.civitai.com"):
        assert net_proxy.is_civitai_host(host)
    assert not net_proxy.is_civitai_host("evil-civitai.com.example.org")
    assert not net_proxy.is_civitai_host("notcivitai.com")


def test_site_follows_nsfw_switch():
    assert loras.civitai_site(True) == "https://civitai.red"
    assert loras.civitai_site(False) == "https://civitai.com"


def test_rows_show_base_size_and_thumbnail():
    item = {"id": 7, "name": "Cool Model", "type": "Checkpoint", "nsfwLevel": 2, "stats": {"downloadCount": 5},
            "modelVersions": [{"id": 9, "baseModel": "Pony", "images": [{"url": "https://image.civitai.com/x/y/width=450/a.jpeg", "type": "image", "nsfwLevel": 1}],
                               "files": [{"name": "a.safetensors", "sizeKB": 2048, "primary": True}]}]}
    rows = loras._civitai_rows([item], False, "https://civitai.com")
    assert rows[0]["base_model"] == "Pony" and rows[0]["size_bytes"] == 2048 * 1024
    assert rows[0]["preview"].startswith("/api/loras/preview?u=") and "width%3D320" in rows[0]["preview"]
    assert rows[0]["download_url"] == "https://civitai.com/models/7?modelVersionId=9"
    item["nsfwLevel"] = 4  # R rated: hidden unless NSFW is on
    assert loras._civitai_rows([item], False, "https://civitai.com") == []
    assert loras._civitai_rows([item], True, "https://civitai.red")[0]["nsfw"] is True


def test_proxy_fallback_switches_and_saves(store):
    store["download_proxy_url"] = "http://user:secret@1.1.1.1:80"
    store["download_proxy_found"] = json.dumps([{"url": "http://1.1.1.1:80", "ms": 1}, {"url": "http://2.2.2.2:80", "ms": 2},
                                                {"url": "http://3.3.3.3:80", "ms": 3}])
    seen = []

    async def call(proxy):
        seen.append(proxy)
        if proxy in (None, "http://2.2.2.2:80"):
            raise httpx.RemoteProtocolError("dropped")
        return "ok"

    result, note = asyncio.run(net_proxy.run_with_fallback(call))
    assert result == "ok" and seen == [None, "http://2.2.2.2:80", "http://3.3.3.3:80"]
    assert store["download_proxy_url"] == "http://3.3.3.3:80"
    assert "3.3.3.3:80" in note and "secret" not in note and "user" not in note


def test_proxy_fallback_gives_up_after_three_tries(store):
    store["download_proxy_url"] = "http://9.9.9.9:80"
    store["download_proxy_found"] = json.dumps([{"url": f"http://10.0.0.{i}:80", "ms": i} for i in range(1, 6)])
    seen = []

    async def call(proxy):
        seen.append(proxy)
        raise httpx.ConnectTimeout("nope")

    with pytest.raises(httpx.ConnectTimeout):
        asyncio.run(net_proxy.run_with_fallback(call))
    assert len(seen) == 3
    assert store["download_proxy_url"] == "http://9.9.9.9:80"  # unchanged when nothing worked
    assert store.get("download_proxy_failed")


def test_no_fallback_without_proxy_or_for_other_errors(store):
    async def boom(proxy):
        raise httpx.ConnectError("x")

    with pytest.raises(httpx.ConnectError):
        asyncio.run(net_proxy.run_with_fallback(boom))  # no proxy configured: nothing to switch
    store["download_proxy_url"] = "http://9.9.9.9:80"
    store["download_proxy_found"] = json.dumps([{"url": "http://2.2.2.2:80", "ms": 1}])

    async def bad_status(proxy):
        raise ValueError("not a proxy problem")

    with pytest.raises(ValueError):
        asyncio.run(net_proxy.run_with_fallback(bad_status))


def test_host_port_hides_credentials():
    assert net_proxy.host_port("socks5h://bob:pw@4.4.4.4:1080") == "4.4.4.4:1080"


def test_lora_download_endpoint_validates_hosts():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as err:
        asyncio.run(loras.api_download(loras.DownloadBody(url="https://example.com/a.safetensors")))
    assert err.value.status_code == 400
    with pytest.raises(HTTPException) as err:
        asyncio.run(loras.api_download(loras.DownloadBody(url="https://huggingface.co/a/b/resolve/main/c.safetensors", kind="checkpoint")))
    assert err.value.status_code == 400
