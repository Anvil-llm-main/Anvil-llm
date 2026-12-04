# Anvil-LLM licensing plan (Free vs Pro)

Status: **proposal for Ben's approval.** The code for it is on branch `feature/licensing` (not merged).
Keys are made by the standalone generator (private repo `anvil-llm-license-`, spec in its `SPEC.md` and
`DEREGISTRATION-SPEC.md`). The private signing key is never in this repository; only the public key is.

## Principles

1. **Free is fully usable and generous.** One person running local models at home loses nothing they need.
2. Pro is for running Anvil-LLM as a small server / cluster: several things at once, automatic failover,
   several GPUs, and (planned) Cluster Control.
3. **Never a lockout, never data loss.** No key, an expired trial, a key for another machine, or a deregistered
   machine all mean "Free". Models, settings, servers and chats are never touched.
4. Licensing is always on and offline. There is no switch, setting or environment variable that picks a tier.
   The tier comes only from a valid licence key stored on this machine.

## Proposed split

| Feature | Free | Pro | Notes |
|---|---|---|---|
| Dashboard, live telemetry, logs, notifications | Free | | |
| Model Library, folders, upload, GGUF inspect, favourites | Free | | |
| Marketplace (Hugging Face, Ollama, ModelScope), fast parallel downloads | Free | | |
| GGUF-Radar pre-download checks | Free | | |
| One running llama.cpp server (any model, full settings, MoE options, presets) | Free | | The "primary" server |
| Diffusion / image generation server, Image settings | Free | | |
| OpenAI-compatible API, API key, login, HTTPS/TLS | Free | | Security is never paywalled |
| Unified router (`/v1`) onto the running server | Free | | |
| Backups and restore | Free | | |
| Updates: Stable/Beta channels, llama.cpp core updates, rollback | Free | | |
| Home Assistant MQTT | Free | | Open question below |
| Multiple saved server cards | Free | | You can keep as many cards as you like; Free just runs one at a time |
| **Run several servers at once** (`multi_server`) | | **Pro** | Existing Pro marker |
| **Unlimited saved instances** (`unlimited_instances`) | | **Pro** | Existing Pro marker |
| **Standby / fallback models** (`standby_models`) | | **Pro** | Existing "PRO" badge |
| **Automatic failover** (`failover`) | | **Pro** | Existing Pro marker |
| **Multi-GPU pinning and tensor split** (`multi_gpu`) | | **Pro** | Free uses the primary GPU |
| **Dynamic model switching** (`dynamic_switching`, incl. its webhooks) | | **Pro** | Existing Pro marker |
| **Cluster Control** (`cluster_control`) | | **Pro** | Planned; registered in the gate, not built yet |

"Existing Pro marker" means the app already treated it as Pro before this work, so nobody loses anything
new. Everything in the Free column works today with no key.

## Needs Ben's decision

1. Is this the right line? In particular: Home Assistant MQTT and webhooks (Free or Pro?). I proposed MQTT Free,
   switching webhooks Pro (they only exist with dynamic switching).
2. Price, key lengths and trial length (generator default: 14-day trial).
3. **Ben's own Aibackend**: after this is merged it will be Free until a Pro key for its machine code is installed
   (Settings > Licence). Get that key from the generator first.
4. Cloned VMs share `/etc/machine-id`, so a cloned machine has the same machine code (and could reuse a key).
   If that matters, regenerate the machine id when cloning.

## How it works

* **Key**: `ANVIL-` + Crockford base32 of 42 payload bytes + 64-byte Ed25519 signature (generator `SPEC.md`). Anvil
  embeds the public key `ea5bd54e…cd379` and checks, in order: signature, magic/version, machine code (HWID),
  expiry, revocation list (empty today; can be filled in a later release). Offline, at every use.
* **Machine code**: `SHA-256("anvil-hwid-v1|" + machine id)[:10]` shown as `XXXX-XXXX-XXXX-XXXX`
  (Linux `/etc/machine-id`, Windows `MachineGuid`, macOS `IOPlatformUUID`).
* **Trial**: tier 1, flags bit 0 set, `expires = issued + days*86400`. Shown as "Trial, N days left" in the Licence
  panel and as `TRIAL · Nd left` in the header badge. When it ends: "Trial expired", Free, nothing deleted.
* **One gate**: `backend/licensing/gate.py` holds the feature list. Backend code calls `feature_allowed("name")` /
  `require_feature("name")`; the frontend receives the same answers in `GET /api/license` and reads them through
  `featureAllowed("name")`. To move a feature between Free and Pro, change its line in that one list.
* **Where the key lives**: `<data dir>/licence.key` (mode 0600). Nothing else is stored, except a small notice file
  after deregistration.
* **Settings > Licence**: status, machine code with Copy, paste a key, Remove key, Deregister this machine.
* **Updates**: the updater pip-installs `cryptography` (new requirement). If it is ever missing, Anvil stays up and
  simply stays on Free ("cannot check keys").

## Moving to a new machine: deregistration

1. On the old machine: Settings > Licence > **Deregister this machine** (with a confirmation). Anvil makes the
   code, **deletes the stored licence key**, drops to Free, and shows the code (it keeps the code so it can be shown
   again; the key itself is gone and cannot be re-activated on that machine).
2. The customer sends the code and the new machine's code to the seller.
3. In the generator: **Transfer to new hardware**. It checks the code against the key it issued and issues a new
   key for the new machine.

Code format (identical to the generator's `DEREGISTRATION-SPEC.md`; Anvil copies `make_code`): 51 bytes,
big-endian: magic `ADR1`, version 1, licence id (16), this machine's HWID (10), deregistered-at (u32), and a
16-byte MAC = `HMAC-SHA256(key = the 64-byte Ed25519 signature inside the licence key, msg = the first 35 bytes)`.
Text: `ANVDR-` + Crockford base32, groups of 6 (82 characters). Only someone holding the licence key text can make
the MAC, and the seller recomputes it from the key it issued, so a request to "move" a licence nobody ever held,
or for a different machine than the key is bound to, cannot be faked. The generator also refuses a code for a
licence that is not active any more (no double use), with a wrong HWID, or dated before issue / far in the future.

I first proposed a per-install key pair signing the code. The generator agent's MAC design was simpler and
proves the same thing (holding the key text), without storing another secret, so Anvil follows it.

Honest limit: offline software cannot prove the old install really stopped working. Anvil deleting the key is
what makes it hold in practice. A determined user could copy the key file first. If that is ever a problem, the
seller can ship the licence id in the revocation list (`REVOKED_LICENCE_IDS`) in a later release.
Trials: a transfer never extends the expiry, and an expired trial cannot be transferred.

## Developer notes

* Tests use a throwaway Ed25519 key made at test time (`tests/licence_testing.py`); the product has no hook that
  reads a test key from the environment. Tests needing Pro in a subprocess use `tests/licensed_server.py`.
* `tests/test_licensing.py` also checks Anvil's verifier and deregistration code against the generator's real code
  (skipped if the generator source is not on the box) and the spec's published test vector.
