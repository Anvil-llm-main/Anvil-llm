"""v1.9.1a: Strata live JSON /metrics fills Anvil's prompt and reply speeds."""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import throughput  # noqa: E402

# Mid-request samples from a live Strata v0.2.42 server.
STRATA_LIVE = {
    "engine": {},
    "live": {
        "state": "reading",
        "queued": 0,
        "phase": "reading the prompt",
        "prompt_tokens": 60121,
        "prompt_read": 16384,
        "prompt_total": 60121,
        "generated": 0,
        "max_tokens": 300,
        "elapsed_s": 10.3,
        "tok_s": None,
        "tok_s_mean": None,
        "prefill_tok_s_mean": 1815.0,
        "reused": 0,
        "tok_s_window_s": None,
    },
    "requests": [],
    "conversation_cache": {},
    "requests_kept": 0,
    "totals": {
        "prompt_tokens": 60363,
        "reused": 60319,
        "output_tokens": 394,
        "prompt_ms": 27514.7,
        "decode_ms": 7897.1,
    },
    "hardware": {},
    "hardware_static": {},
    "history": {},
    "time": 0,
}
STRATA_PROMETHEUS = """\
llamacpp:prompt_tokens_total 60363
llamacpp:prompt_tokens_cached_total 60319
llamacpp:prompt_seconds_total 27.5147
llamacpp:tokens_predicted_total 394
llamacpp:tokens_predicted_seconds_total 7.8971
llamacpp:prompt_tokens_seconds 2193.845471693313
llamacpp:predicted_tokens_seconds 49.89173240809917
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
"""
STRATA_SLOTS = [{"id": 0, "n_ctx": 65536, "is_processing": True, "n_prompt_tokens": 60121}]


class StrataMetricsTests(unittest.TestCase):
    def setUp(self):
        throughput.reset()

    def test_live_json_and_slots_drive_prompt_speed_without_counting_cache(self):
        response = SimpleNamespace(text=json.dumps(STRATA_LIVE), json=lambda: STRATA_LIVE)
        self.assertEqual(throughput.parse_metrics(response.text), {})
        self.assertEqual(throughput.parse_engine_metrics(response), {})

        parsed = throughput.parse_strata_metrics(STRATA_LIVE)
        self.assertEqual(parsed["prompt_tps"], 1815.0)
        self.assertEqual(parsed["predicted_tps"], 0.0)
        self.assertEqual(parsed["requests_processing"], 1.0)
        self.assertEqual(parsed["tokens_predicted_total"], 394.0)
        self.assertEqual(parsed["prompt_tokens_total"], 44.0)  # 60363 - 60319 cached
        self.assertEqual(parsed["strata_prompt_read"], 16384.0)

        cached_live = dict(STRATA_LIVE)
        cached_live["live"] = {**STRATA_LIVE["live"], "prompt_read": 20100, "reused": 4000}
        cached = throughput.parse_strata_metrics(cached_live)
        self.assertEqual(cached["strata_prompt_read"], 16100.0)
        self.assertEqual(cached["strata_prompt_cached"], 4000.0)

        idle = throughput.parse_strata_metrics({
            "live": {"state": "idle", "tok_s": None, "prefill_tok_s_mean": None, "generated": None, "reused": None},
            "totals": {"output_tokens": 394, "prompt_tokens": 60363, "reused": 60319},
        })
        self.assertEqual(idle["requests_processing"], 0.0)
        self.assertEqual(idle["prompt_tps"], 0.0)
        self.assertEqual(idle["predicted_tps"], 0.0)

        promo = throughput.parse_metrics(STRATA_PROMETHEUS)
        self.assertEqual(promo["tokens_predicted_total"], 394.0)
        self.assertEqual(promo["requests_processing"], 1.0)

        item = throughput._inst("strata")
        item.metrics = parsed
        item.metrics_at = time.time()
        item.metrics_baseline = 394.0
        item.slots = throughput.parse_slots(STRATA_SLOTS)
        item.slots_at = item.metrics_at
        self.assertEqual(item.slots[0]["tokens_generated"], 0)
        self.assertEqual(item.slots[0]["prompt_progress_percent"], 0.0)
        throughput._apply_strata_live(item)
        self.assertTrue(item.slots[0]["busy"])
        self.assertEqual(item.slots[0]["prompt_cached"], 0)
        self.assertEqual(item.slots[0]["prompt_processed"], 16384)
        self.assertAlmostEqual(item.slots[0]["prompt_progress_percent"], 27.3, places=1)

        view = throughput._instance_view(item, time.time())
        self.assertEqual(view["prompt"], 1815.0)
        self.assertEqual(view["active"], 1)
        live = throughput._live_view(item, SimpleNamespace(context=65536), time.time())
        self.assertTrue(live["busy"])
        self.assertEqual(live["prompt_tokens_per_sec"], 1815.0)
        self.assertAlmostEqual(live["prompt_progress_percent"], 27.3, places=1)

        item.metrics = idle
        item.slots = throughput.parse_slots([{"id": 0, "n_ctx": 65536, "is_processing": False, "n_prompt_tokens": 60121}])
        throughput._apply_strata_live(item)
        idle_view = throughput._live_view(item, SimpleNamespace(context=65536), time.time())
        self.assertFalse(idle_view["busy"])
        self.assertEqual(idle_view["prompt_tokens_per_sec"], 0.0)
        self.assertEqual(idle_view["tokens_per_sec"], 0.0)
