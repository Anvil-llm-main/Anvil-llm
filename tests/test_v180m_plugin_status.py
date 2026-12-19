"""v1.8.0m: plugin ctx.status exposes GPU power and live server prompt / busy stats."""

from __future__ import annotations

from backend.plugins import bridge


def test_system_status_forwards_gpu_power(monkeypatch):
    from backend import telemetry

    monkeypatch.setattr(telemetry, "get_payload", lambda *_: {
        "current": {
            "host": {"cpu_percent": 3, "memory": {"used_gb": 4, "total_gb": 16}},
            "gpus": [{
                "index": 1, "name": "GPU1",
                "memory": {"used_mb": 100, "total_mb": 200},
                "temperature_c": 55, "util_percent": 12,
                "power_w": 180.5, "power_limit_w": 350.0,
            }],
        }
    })
    monkeypatch.setattr(bridge, "worker_gpus", lambda: [])
    gpu = bridge.system_status()["gpus"][0]
    assert gpu["name"] == "GPU1" and gpu["vram_used"] == 100 and gpu["util"] == 12
    assert gpu["index"] == 1 and gpu["power_w"] == 180.5 and gpu["power_limit_w"] == 350.0


def test_servers_status_forwards_pp_and_active(monkeypatch):
    from backend import throughput
    from backend.runner import manager

    monkeypatch.setattr(manager, "list_runtimes", lambda: [
        {"id": "s1", "name": "One", "model_name": "m", "status": "running", "port": 8080, "kind": "llama"},
        {"id": "s2", "name": "Two", "model": "idle", "status": "stopped", "port": 8081},
    ])
    monkeypatch.setattr(throughput, "live_stats", lambda: {
        "s1": {"tokens_per_sec": 40.0, "prompt_tokens_per_sec": 210.5, "active_requests": 2, "busy_slots": 2},
    })
    rows = {row["id"]: row for row in bridge.servers_status()}
    assert rows["s1"]["tok_s"] == 40.0 and rows["s1"]["pp_tps"] == 210.5 and rows["s1"]["active_requests"] == 2
    assert rows["s2"]["tok_s"] is None and rows["s2"]["pp_tps"] is None and rows["s2"]["active_requests"] == 0
