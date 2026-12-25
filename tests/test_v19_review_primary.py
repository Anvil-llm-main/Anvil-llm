"""Primary server setting is saved through POST /api/settings."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class PrimaryServerSettingTests(unittest.TestCase):
    def test_settings_endpoint_saves_and_rejects_unknown(self):
        from fastapi.testclient import TestClient
        from backend.main import app
        from backend.servers_store import list_configs

        client = TestClient(app)
        configs = list_configs()
        if not configs:
            from backend.servers_store import upsert_card

            upsert_card({"id": "primary-test", "name": "Primary test", "port": 18081, "model": "/tmp/none.gguf"})
            configs = list_configs()
        server_id = configs[0]["id"]
        ok = client.post("/api/settings", json={"primary_server_id": server_id})
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertEqual(ok.json().get("primary_server_id"), server_id)
        bad = client.post("/api/settings", json={"primary_server_id": "missing-server"})
        self.assertEqual(bad.status_code, 400)
        cleared = client.post("/api/settings", json={"primary_server_id": ""})
        self.assertEqual(cleared.status_code, 200, cleared.text)
        self.assertEqual(cleared.json().get("primary_server_id"), "")
