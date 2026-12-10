"""v1.6.2e: per-worker telemetry history (for the Telemetry card's worker view)."""

from __future__ import annotations

from backend.cluster import master
from tests.test_v154i import ROOT
from tests.test_v159_cluster import _hb, _join, cluster  # noqa: F401  (cluster is a pytest fixture)

GB = 1024 ** 3


def _tele(cpu, gpus=()):
    return {
        "cpu_percent": cpu, "ram_used": 8 * GB, "ram_total": 32 * GB,
        "gpus": [{"index": i, "name": f"GPU{i}", "util": util, "vram_used": used, "vram_total": 10 * GB} for i, (util, used) in enumerate(gpus)],
    }


def test_history_recorded_from_heartbeat_and_returned_by_api(cluster):  # noqa: F811
    client, store = cluster.client, cluster.store
    joined = _join(client, store)
    wid = joined["worker_id"]
    assert client.get(f"/api/cluster/workers/{wid}/history").json()["cpu"] == []
    _hb(client, joined, telemetry=_tele(10, [(40, 5 * GB), (60, 10 * GB)]))
    _hb(client, joined, telemetry=_tele(20, [(50, 5 * GB), (70, 0)]))
    data = client.get(f"/api/cluster/workers/{wid}/history").json()
    assert data["worker_id"] == wid and data["max_points"] == master.WORKER_HISTORY_POINTS
    assert data["cpu"] == [10.0, 20.0] and data["ram"] == [25.0, 25.0] and len(data["ts"]) == 2
    assert data["gpus"]["0"] == {"util": [40.0, 50.0], "vram": [50.0, 50.0]}
    assert data["gpus"]["1"] == {"util": [60.0, 70.0], "vram": [100.0, 0.0]}
    assert client.get("/api/cluster/workers/w-nope/history").status_code == 404


def test_history_without_gpu_and_with_missing_values(cluster):  # noqa: F811
    client, store = cluster.client, cluster.store
    joined = _join(client, store, name="cpu-only")
    _hb(client, joined, telemetry={"cpu_percent": "bad", "gpus": []})
    _hb(client, joined)  # no telemetry: nothing recorded
    data = client.get(f"/api/cluster/workers/{joined['worker_id']}/history").json()
    assert data["cpu"] == [0.0] and data["ram"] == [0.0] and data["gpus"] == {}


def test_history_is_bounded():
    master._WORKER_HISTORY.clear()
    for i in range(master.WORKER_HISTORY_POINTS + 25):
        master.record_worker_history("w-bound", _tele(i % 100, [(i % 100, GB)]), now=1000.0 + i)
    view = master.worker_history_view("w-bound")
    assert len(view["cpu"]) == master.WORKER_HISTORY_POINTS == len(view["gpus"]["0"]["util"])
    assert view["ts"][0] == 1025.0  # the oldest 25 were dropped
    master.clear_worker_history("w-bound")


def test_history_cleared_on_remove_and_leave(cluster):  # noqa: F811
    client, store = cluster.client, cluster.store
    gone = _join(client, store, name="gone")
    left = _join(client, store, name="left", host="127.0.0.2", rpc_port=50053)
    _hb(client, gone, telemetry=_tele(5))
    _hb(client, left, telemetry=_tele(5))
    assert gone["worker_id"] in master._WORKER_HISTORY and left["worker_id"] in master._WORKER_HISTORY
    assert client.delete(f"/api/cluster/workers/{gone['worker_id']}").status_code == 200
    assert gone["worker_id"] not in master._WORKER_HISTORY
    res = client.post("/api/cluster/leave", headers={"X-Anvil-Worker": left["worker_id"], "Authorization": f"Bearer {left['secret']}"})
    assert res.status_code == 200 and left["worker_id"] not in master._WORKER_HISTORY


def test_frontend_wires_worker_view():
    js = (ROOT / "frontend" / "js" / "cluster.js").read_text()
    assert "/history`" in js and "worker-chart" in js and "paintWorkerMetrics" in js
    app = (ROOT / "frontend" / "js" / "app.js").read_text()
    assert "drawSparkline" in app and 'querySelectorAll(".idle-chart")' in app
