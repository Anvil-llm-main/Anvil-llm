"""v1.9 /v1/<agent> paths keep the API key check."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.agent_paths import rewrite  # noqa: E402
from backend.inflight import client_from_headers  # noqa: E402


class AgentPathTests(unittest.TestCase):
    def test_rewrite_and_client_order(self):
        from backend import agent_paths

        agent_paths._RESERVED.clear()
        agent_paths._RESERVED.update({"chat", "models", "raw"})
        self.assertEqual(rewrite("/v1/chat/completions"), "/v1/chat/completions")
        self.assertEqual(rewrite("/v1/my-app/chat/completions"), "/v1/chat/completions")
        self.assertEqual(rewrite("/v1/raw/my-app/chat/completions"), "/v1/raw/chat/completions")
        label, _ = client_from_headers({"x-anvil-agent": "hdr", "x-anvil-client": "cli", "user-agent": "UA"}, url_name="url")
        self.assertEqual(label, "url")

    def test_missing_key_refused_on_agent_path(self):
        from fastapi.testclient import TestClient
        from backend import inference_key
        from backend.main import app

        with mock.patch.object(inference_key, "active_key", return_value="secret-key"), mock.patch.object(inference_key, "is_enabled", return_value=True):
            client = TestClient(app)
            plain = client.post("/v1/chat/completions", json={"messages": []})
            named = client.post("/v1/my-app/chat/completions", json={"messages": []})
            raw = client.post("/v1/raw/my-app/chat/completions", json={"messages": []})
        self.assertEqual(plain.status_code, 401)
        self.assertEqual(named.status_code, 401)
        self.assertEqual(raw.status_code, 401)
