"""Installed engines appear on the Updates overview; a busy engine refuses update."""

from backend.updater import engines


def test_uninstalled_engines_are_listed(monkeypatch):
    monkeypatch.setattr(engines, "installed_names", lambda: [])
    rows = engines.overview()
    assert [row["id"] for row in rows] == ["strata", "qengine", "basalt"]
    assert all(row["is_installed"] is False for row in rows)


def test_busy_engine_names_the_server(monkeypatch):
    class Runtime:
        name = "Qwen"
        id = "srv1"
        status = "running"
        config = {"engine": "strata"}

    monkeypatch.setattr("backend.runner.manager.running_servers", lambda: [Runtime()])
    from backend.runner import strata

    assert "Qwen" in strata._engine_busy("strata")
