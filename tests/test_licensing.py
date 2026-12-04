"""Licensing: key format compatibility with the generator, trials, the single gate, deregistration, panel/API."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import licence_testing as lt  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import config, licensing  # noqa: E402
from backend.licensing import deregistration, gate, keys, store  # noqa: E402

REAL_PUBLIC = "ea5bd54e708c90c3a8620ec78c24da345a773321614aec16adf65cc4680cd379"
GENERATOR = Path("/home/box/anvil-licensing/generator")
DAY = 86400


class _Base(unittest.TestCase):
    """Isolated data dir; throwaway key + fixed machine id, so nothing touches the real key or machine."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        data = Path(self.tmp.name) / "data"
        for p in (
            mock.patch.object(config, "DATA_DIR", data),
            mock.patch.object(config, "DB_PATH", data / "llm_dash.db"),
            mock.patch.object(keys, "PUBLIC_KEYS_HEX", (lt.TEST_PUBLIC_HEX,)),
            mock.patch.object(keys, "platform_machine_id", lambda: lt.TEST_MACHINE_ID),
        ):
            p.start()
            self.addCleanup(p.stop)
        config.ensure_layout()


class KeyFormatTests(_Base):
    def test_embedded_public_key_is_the_documented_one(self):
        # Read the source, not the (test-patched) module attribute.
        src = (ROOT / "backend/licensing/keys.py").read_text(encoding="utf-8")
        self.assertIn(f'"{REAL_PUBLIC}"', src)

    def test_no_private_key_material_in_repo_code(self):
        for path in (ROOT / "backend").rglob("*.py"):
            self.assertNotIn("BEGIN PRIVATE KEY", path.read_text(encoding="utf-8"), path)

    def test_machine_code_algorithm(self):
        import hashlib

        digest = hashlib.sha256(b"anvil-hwid-v1|" + lt.TEST_MACHINE_ID.lower().encode()).digest()[:10]
        self.assertEqual(keys.machine_code(), keys.format_hwid(digest))
        self.assertRegex(keys.machine_code(), r"^[0-9A-Z]{4}(-[0-9A-Z]{4}){3}$")
        # whitespace/case in the machine id is normalised exactly like the generator
        self.assertEqual(keys.machine_code_from_id("  ABC  "), keys.machine_code_from_id("abc"))

    def test_valid_perpetual_key(self):
        res = keys.verify_key(lt.issue())
        self.assertTrue(res.ok, res.reason)
        self.assertEqual((res.licence.tier, res.licence.expires, res.licence.is_trial), ("pro", 0, False))

    def test_reader_ignores_case_spaces_dashes_and_confusables(self):
        key = lt.issue()
        mangled = key.lower().replace("-", " \n").replace("0", "o").replace("1", "l")
        self.assertTrue(keys.verify_key(mangled).ok)

    def test_rejections(self):
        key = lt.issue()
        self.assertEqual(keys.verify_key("").state, "malformed")
        self.assertEqual(keys.verify_key("hello").state, "malformed")
        self.assertEqual(keys.verify_key(key[:-4]).state, "malformed")
        flipped = key[:-2] + ("Z" if key[-2] != "Z" else "Y") + key[-1]
        self.assertFalse(keys.verify_key(flipped).ok)
        other = Ed25519PrivateKey.generate()
        self.assertEqual(keys.verify_key(lt.issue(private=other)).state, "bad_signature")
        self.assertEqual(keys.verify_key(lt.issue(hwid="0000-0000-0000-0000")).state, "wrong_machine")
        now = int(time.time())
        self.assertEqual(keys.verify_key(lt.issue(expires=now - 10)).state, "expired")
        self.assertTrue(keys.verify_key(lt.issue(expires=now + DAY)).ok)
        self.assertEqual(keys.verify_key(lt.issue(tier_id=9)).state, "unsupported")

    def test_key_rotation_accepts_either_public_key(self):
        old = Ed25519PrivateKey.generate()
        old_hex = old.public_key().public_bytes_raw().hex()
        both = (old_hex, lt.TEST_PUBLIC_HEX)
        self.assertTrue(keys.verify_key(lt.issue(private=old), public_keys=both).ok)
        self.assertTrue(keys.verify_key(lt.issue(), public_keys=both).ok)
        self.assertFalse(keys.verify_key(lt.issue(private=old)).ok)

    def test_revoked_licence_id(self):
        lid = "11111111-2222-4333-8444-555555555555"
        with mock.patch.object(keys, "REVOKED_LICENCE_IDS", frozenset({lid})):
            self.assertEqual(keys.verify_key(lt.issue(licence_id=lid)).state, "revoked")

    @unittest.skipUnless(GENERATOR.is_dir(), "generator source not on this box")
    def test_compatible_with_the_real_generator_code(self):
        sys.path.insert(0, str(GENERATOR))
        try:
            from anvil_licgen import hwid as g_hwid
            from anvil_licgen import keyformat as g_key
        finally:
            sys.path.remove(str(GENERATOR))
        self.assertEqual(g_hwid.machine_code_from_id(lt.TEST_MACHINE_ID), keys.machine_code())
        text, _ = g_key.issue(lt.TEST_PRIVATE, hwid=keys.machine_code(), expires=int(time.time()) + 5 * DAY)
        res = keys.verify_key(text)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(g_key.verify(lt.issue(), lt.TEST_PUBLIC_HEX, hwid=keys.machine_code()).ok, True)


class TrialTests(_Base):
    def test_trial_is_flag_bit_0_and_other_flag_bits_are_ignored(self):
        now = int(time.time())
        self.assertTrue(keys.verify_key(lt.issue(expires=now + 10 * DAY, flags=1)).licence.is_trial)
        self.assertTrue(keys.verify_key(lt.issue(expires=now + 10 * DAY, flags=0x8001)).licence.is_trial)
        res = keys.verify_key(lt.issue(expires=now + 10 * DAY, flags=0x8000))
        self.assertTrue(res.ok)
        self.assertFalse(res.licence.is_trial)

    def test_trial_without_expiry_is_malformed(self):
        res = keys.verify_key(lt.issue(flags=1, expires=0))
        self.assertEqual((res.ok, res.state), (False, "malformed"))

    def test_dated_pro_key_shows_days_left_but_is_not_a_trial(self):
        store.activate_key(lt.issue(expires=int(time.time()) + 3 * DAY - 50))
        st = store.licence_status()
        self.assertEqual((st["state"], st["days_left"], st["trial"]), ("active", 3, False))
        self.assertEqual(licensing.license_payload()["badge"], "PRO")

    def test_trial_days_left_badge_and_features(self):
        now = int(time.time())
        store.activate_key(lt.issue(flags=1, expires=now + 10 * DAY - 100))
        payload = licensing.license_payload()
        self.assertEqual(payload["tier"], "pro")
        self.assertEqual(payload["licence"]["state"], "trial")
        self.assertEqual(payload["licence"]["days_left"], 10)
        self.assertEqual(payload["badge"], "TRIAL \u00b7 10d left")
        self.assertIn("Trial, 10 days left", payload["licence"]["message"])
        self.assertTrue(payload["features"]["multi_server"])

    def test_one_day_left_is_singular(self):
        store.activate_key(lt.issue(flags=1, expires=int(time.time()) + 3600))
        self.assertEqual(store.licence_status()["message"], "Trial, 1 day left.")

    def test_expired_trial_falls_back_to_free_without_lockout_or_data_loss(self):
        issued = int(time.time()) - 20 * DAY
        key = lt.issue(flags=1, issued=issued, expires=issued + 14 * DAY)
        # activate while it was still valid
        store.activate_key(key, now=issued + DAY)
        marker = config.DATA_DIR / "my-data.txt"
        marker.write_text("keep me")
        config.set_setting("some_setting", "kept")
        payload = licensing.license_payload()
        self.assertEqual(payload["tier"], "free")
        self.assertEqual(payload["badge"], "FREE")
        self.assertEqual(payload["licence"]["state"], "expired")
        self.assertIn("Nothing was deleted", payload["licence"]["message"])
        self.assertFalse(payload["features"]["multi_server"])
        # data untouched, key file left in place, app still serves
        self.assertEqual(marker.read_text(), "keep me")
        self.assertEqual(config.get_setting("some_setting"), "kept")
        self.assertTrue(store.key_path().exists())
        self.assertEqual(TestClient(__import__("backend.main", fromlist=["app"]).app).get("/api/health").status_code, 200)

    def test_expired_key_cannot_be_activated(self):
        with self.assertRaises(keys.LicenceError):
            store.activate_key(lt.issue(expires=int(time.time()) - 5))

    def test_permanent_pro_key_still_works(self):
        store.activate_key(lt.issue())
        p = licensing.license_payload()
        self.assertEqual((p["tier"], p["badge"], p["licence"]["state"]), ("pro", "PRO", "active"))
        self.assertIsNone(p["licence"]["days_left"])


class GateTests(_Base):
    def test_free_without_key_and_pro_with_key(self):
        self.assertFalse(licensing.feature_allowed("multi_server"))
        self.assertEqual(licensing.effective_tier(), "free")
        store.activate_key(lt.issue())
        for name in licensing.FEATURES:
            self.assertTrue(licensing.feature_allowed(name), name)

    def test_unknown_feature_raises(self):
        with self.assertRaises(KeyError):
            licensing.feature_allowed("nope")

    def test_require_feature_403(self):
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as ctx:
            licensing.require_feature("dynamic_switching")
        self.assertEqual(ctx.exception.status_code, 403)

    def test_wrong_machine_key_is_free(self):
        (config.DATA_DIR).mkdir(parents=True, exist_ok=True)
        store.key_path().write_text(lt.issue(hwid="0000-0000-0000-0000"))
        self.assertEqual(licensing.effective_tier(), "free")
        self.assertEqual(store.licence_status()["state"], "wrong_machine")

    def test_garbage_key_file_never_breaks_the_app(self):
        store.key_path().write_text("\x00\x01 not a key")
        self.assertEqual(licensing.license_payload()["tier"], "free")

    def test_no_user_controllable_tier_switch_exists(self):
        import os

        self.assertFalse(hasattr(config, "set_tier"))
        self.assertFalse(hasattr(config, "VALID_TIERS"))
        main_src = (ROOT / "backend" / "main.py").read_text()
        self.assertNotIn('@app.post("/api/license")', main_src)
        for env_name in ("ANVIL_LICENCE_ENFORCE", "ANVIL_TIER", "LLM_DASH_TIER"):
            with mock.patch.dict(os.environ, {env_name: "pro"}):
                self.assertEqual(licensing.effective_tier(), "free")
        config.set_setting("tier", "pro")  # legacy row must be ignored
        self.assertEqual(licensing.effective_tier(), "free")

    def test_backend_callsites_use_the_gate(self):
        from backend.runner import manager

        self.assertFalse(manager.feature_allowed("multi_server"))
        store.activate_key(lt.issue())
        self.assertTrue(manager.feature_allowed("multi_server"))

    def test_frontend_uses_one_feature_gate(self):
        js = (ROOT / "frontend/js/app.js").read_text()
        self.assertIn("function featureAllowed(name)", js)
        self.assertNotIn("tier-switch", js)
        self.assertNotIn("setLicenseTier", js)
        html = (ROOT / "frontend/index.html").read_text()
        for needle in ("licence-hwid", "licence-copy-hwid", "licence-key-input", "licence-activate",
                       "licence-remove", "licence-deregister", "licence-dereg-code", 'id="license-card"', 'id="tier-badge"'):
            self.assertIn(needle, html)
        self.assertNotIn('id="tier-switch"', html)
        self.assertNotIn("Dev toggle", html)


class DeregistrationTests(_Base):
    # Test vector from the generator's DEREGISTRATION-SPEC.md (throw-away signing key, seed = bytes 0..31)
    VEC_KEY = ("ANVIL-8575CC-81048H-248H48-H46CW4-8HANAN-ANANAP-PJEJ00-000000-7K3MQ9-TXR2AB-W4HN00-06SS0A-D27SJE-R3BVCW-"
               "0TDA0K-5R0GC7-XH1GEC-3VDA1G-FKB5Y1-D7CSXN-ZFGWHK-C1SHKR-N57DTM-JZDFZ3-BZWPZN-D5PP93-A2G4C0-NA7JTS-1R")
    VEC_CODE = ("ANVDR-85254C-81248H-249249-1K7124-ANANAN-ANAMYC-EJX7BQ-099FGJ-6NNMPP-50XYBY-3TGM6M-ZZXEY4-NG6413-7XBM")

    def test_spec_test_vector(self):
        self.assertEqual(deregistration.make_code(self.VEC_KEY, now=1800100000), self.VEC_CODE)
        info = deregistration.check_code(self.VEC_CODE, self.VEC_KEY)
        self.assertEqual((info.licence_id, info.hwid, info.deregistered_at),
                         ("11111111-2222-4333-8444-555555555555", "7K3M-Q9TX-R2AB-W4HN", 1800100000))

    def test_code_matches_licence_and_machine(self):
        key = lt.issue()
        store.activate_key(key)
        t = int(time.time())
        out = store.deregister_machine(now=t + 60)
        info = deregistration.check_code(out["code"], key)
        self.assertEqual(info.licence_id, keys.verify_key(key).licence.licence_id)
        self.assertEqual(info.hwid, keys.machine_code())
        self.assertEqual(info.deregistered_at, t + 60)
        self.assertEqual(len(out["code"].replace("-", "")), 5 + 82)

    def test_deregistering_removes_licence_and_drops_to_free_without_touching_data(self):
        store.activate_key(lt.issue())
        config.set_setting("kept", "yes")
        out = store.deregister_machine()
        self.assertFalse(store.key_path().exists())
        status = store.licence_status()
        self.assertEqual(status["state"], "deregistered")
        self.assertEqual(status["deregistered"]["code"], out["code"])  # can be shown again
        self.assertEqual(licensing.effective_tier(), "free")
        self.assertEqual(config.get_setting("kept"), "yes")

    def test_cannot_reactivate_a_deregistered_licence_but_a_new_one_works(self):
        key = lt.issue()
        store.activate_key(key)
        store.deregister_machine()
        with self.assertRaises(keys.LicenceError):
            store.activate_key(key)
        store.activate_key(lt.issue())
        self.assertEqual(licensing.effective_tier(), "pro")
        self.assertIsNone(store.licence_status()["deregistered"])

    def test_code_is_tamper_evident(self):
        key = lt.issue()
        store.activate_key(key)
        code = store.deregister_machine()["code"]
        body = code[len("ANVDR-"):].replace("-", "")
        for pos in (3, 40, 70):  # licence id area, timestamp area, MAC area
            bad = body[:pos] + ("1" if body[pos] != "1" else "2") + body[pos + 1:]
            try:
                deregistration.check_code("ANVDR-" + bad, key)
            except keys.LicenceError:
                continue
            self.fail(f"tampered code accepted at {pos}")

    def test_code_cannot_be_made_without_the_licence_key_text(self):
        victim, other = lt.issue(), lt.issue()
        code = deregistration.make_code(other)  # someone holding a different key
        # the MAC is keyed with the licence key's own signature, so another key's code fails against the victim key
        info, _header, _mac = deregistration.parse_code(code)
        with self.assertRaises(keys.LicenceError):
            deregistration.check_code(code, victim)
        self.assertNotEqual(info.licence_id, keys.verify_key(victim).licence.licence_id)

    def test_nothing_to_deregister(self):
        with self.assertRaises(keys.LicenceError):
            store.deregister_machine()

    def test_wrong_machine_key_cannot_be_deregistered(self):
        store.key_path().write_text(lt.issue(hwid="0000-0000-0000-0000"))
        with self.assertRaises(keys.LicenceError):
            store.deregister_machine()

    def test_expired_trial_cannot_be_transferred_just_removed(self):
        issued = int(time.time()) - 30 * DAY
        store.activate_key(lt.issue(flags=1, issued=issued, expires=issued + DAY), now=issued + 10)
        with self.assertRaises(keys.LicenceError):
            store.deregister_machine()
        self.assertEqual(store.remove_key()["state"], "none")

    def test_key_file_is_private(self):
        import stat

        store.activate_key(lt.issue())
        self.assertEqual(stat.S_IMODE(store.key_path().stat().st_mode) & 0o077, 0)

    @unittest.skipUnless(GENERATOR.is_dir(), "generator source not on this box")
    def test_generator_accepts_our_code(self):
        sys.path.insert(0, str(GENERATOR))
        try:
            from anvil_licgen import dereg as g_dereg
        finally:
            sys.path.remove(str(GENERATOR))
        key = lt.issue()
        store.activate_key(key)
        out = store.deregister_machine()
        info, _hdr, _mac = g_dereg.parse_code(out["code"])
        self.assertEqual(info.licence_id, out["licence_id"])
        row = {"licence_id": out["licence_id"], "key": key, "hwid": keys.machine_code(),
               "issued": int(time.time()) - 5, "status": "active"}
        self.assertTrue(g_dereg.check_code(out["code"], row).ok)
        self.assertEqual(g_dereg.make_code(key, now=1800100000), deregistration.make_code(key, now=1800100000))


class ApiTests(_Base):
    def setUp(self):
        super().setUp()
        from backend.main import app

        self.client = TestClient(app)

    def test_full_flow(self):
        r = self.client.get("/api/license").json()
        self.assertEqual((r["tier"], r["licence"]["state"]), ("free", "none"))
        self.assertEqual(r["licence"]["machine_code"], keys.machine_code())
        bad = self.client.post("/api/license/key", json={"key": "ANVIL-NOPE"})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.client.get("/api/license").json()["tier"], "free")
        ok = self.client.post("/api/license/key", json={"key": lt.issue(flags=1, expires=int(time.time()) + 5 * DAY)})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["badge"].startswith("TRIAL"), True)
        self.assertEqual(self.client.post("/api/license/deregister", json={}).status_code, 400)
        out = self.client.post("/api/license/deregister", json={"confirm": True}).json()
        self.assertEqual(out["tier"], "free")
        self.assertTrue(out["deregistration"]["code"].startswith("ANVDR-"))
        again = self.client.get("/api/license").json()
        self.assertEqual(again["licence"]["deregistered"]["code"], out["deregistration"]["code"])
        self.assertEqual(self.client.post("/api/license/deregister", json={"confirm": True}).status_code, 400)

    def test_remove_key(self):
        self.client.post("/api/license/key", json={"key": lt.issue()})
        r = self.client.delete("/api/license/key").json()
        self.assertEqual((r["tier"], r["licence"]["state"]), ("free", "none"))

    def test_old_tier_endpoint_is_gone(self):
        self.assertIn(self.client.post("/api/license", json={"tier": "pro"}).status_code, (404, 405))
        self.assertIn(self.client.post("/api/license/enforcement", json={"enabled": False}).status_code, (404, 405))


if __name__ == "__main__":
    unittest.main()
