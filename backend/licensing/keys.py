"""Licence key format v1: verification and machine code (offline).

This is a deliberate copy of the verifier logic in the standalone generator
(github.com/Benny254565/anvil-llm-license-, ``anvil_licgen/keyformat.py`` and ``hwid.py``), so keys
it issues verify here byte for byte. It contains ONLY the public key. The private signing key
lives on the NAS / Vaultwarden and must never be added to this (public) repository.

Payload (42 bytes, big-endian, ``>4sBB16sII10sH``)::

    magic "ANV1" | version u8 = 1 | tier u8 | licence id (16) | issued u32 | expires u32 (0 = never)
    | HWID (10 bytes) | flags u16

Key bytes = payload || Ed25519 signature (64) = 106 bytes.
Text = "ANVIL-" + Crockford base32 of the key bytes, groups of 6 joined by "-".

Key types (generator SPEC.md, "Key types: full Pro and trial"; no new fields, format version stays 1):
full Pro perpetual = tier 1, flags 0, expires 0 | full Pro dated = tier 1, flags 0, expires = unix time |
trial = tier 1, flags bit 0 (0x0001) set, expires = issued + days * 86400 (always non-zero; a trial with
expires 0 is malformed).

flags u16 (format version stays 1; no new payload fields):
  bit 0  (0x0001) trial, unchanged
  bit 1  (0x0002) set when a transfer count is present
  bits 4-7 (mask 0x00F0) transfers left when the key was issued, 0 to 15
  all other bits reserved and ignored
Older keys leave bit 1 unset (no transfer count). Trial keys do not carry a transfer count.
"""

from __future__ import annotations

import hashlib
import platform
import re
import struct
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

# Raw 32-byte Ed25519 public key(s), hex. More than one is allowed for key rotation: accept either
# for one release, reissue keys, then drop the old one.
PUBLIC_KEYS_HEX: tuple[str, ...] = (
    "ea5bd54e708c90c3a8620ec78c24da345a773321614aec16adf65cc4680cd379",
)

# Licence ids that must never be accepted again (deregistered / refunded / leaked). Empty today;
# the seller can ship ids here in an Anvil release. Keys are offline, so this is the only revocation.
REVOKED_LICENCE_IDS: frozenset[str] = frozenset()

MAGIC = b"ANV1"
VERSION = 1
PREFIX = "ANVIL"
PAYLOAD_FMT = ">4sBB16sII10sH"
PAYLOAD_LEN = struct.calcsize(PAYLOAD_FMT)  # 42
SIG_LEN = 64
HWID_BYTES = 10
TIERS = {1: "pro"}  # tier id -> Anvil tier
FLAG_TRIAL = 0x0001
FLAG_TRANSFERS_PRESENT = 0x0002
FLAG_TRANSFERS_MASK = 0x00F0
FLAG_TRANSFERS_SHIFT = 4

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford base32
_DECODE = {ch: i for i, ch in enumerate(ALPHABET)}
_DECODE.update({"I": 1, "L": 1, "O": 0})


class LicenceError(ValueError):
    """Malformed key or machine code."""


# ------------------------------------------------------------------ base32
def b32encode(data: bytes) -> str:
    bits = int.from_bytes(data, "big")
    nbits = len(data) * 8
    pad = (-nbits) % 5
    bits <<= pad
    nchars = (nbits + pad) // 5
    return "".join(ALPHABET[(bits >> (5 * (nchars - 1 - i))) & 31] for i in range(nchars))


def b32decode(text: str, nbytes: int) -> bytes:
    clean = "".join(ch for ch in text.upper() if ch not in "- \t\r\n")
    nchars = (nbytes * 8 + 4) // 5
    if len(clean) != nchars:
        raise LicenceError(f"expected {nchars} characters, got {len(clean)}")
    value = 0
    for ch in clean:
        if ch not in _DECODE:
            raise LicenceError(f"invalid character {ch!r}")
        value = (value << 5) | _DECODE[ch]
    pad = nchars * 5 - nbytes * 8
    if value & ((1 << pad) - 1):
        raise LicenceError("non-zero padding bits")
    return (value >> pad).to_bytes(nbytes, "big")


# ------------------------------------------------------------------ machine code (HWID)
def hwid_bytes(text: str) -> bytes:
    clean = "".join(ch for ch in str(text or "").upper() if ch not in "- \t\r\n")
    if len(clean) != 16:
        raise LicenceError("A machine code is 16 characters, like 7K3M-Q9TX-R2AB-W4HN.")
    return b32decode(clean, HWID_BYTES)


def format_hwid(raw: bytes) -> str:
    s = b32encode(raw)
    return "-".join(s[i:i + 4] for i in range(0, 16, 4))


def machine_code_from_id(machine_id: str) -> str:
    digest = hashlib.sha256(("anvil-hwid-v1|" + machine_id.strip().lower()).encode()).digest()[:HWID_BYTES]
    return format_hwid(digest)


def platform_machine_id() -> str:
    system = platform.system()
    if system == "Linux":
        for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            try:
                value = Path(path).read_text().strip()
                if value:
                    return value
            except OSError:
                pass
    elif system == "Windows":
        import winreg  # type: ignore[import-not-found]

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
                            0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            return str(winreg.QueryValueEx(key, "MachineGuid")[0])
    elif system == "Darwin":
        out = subprocess.run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                             capture_output=True, text=True, timeout=10).stdout
        match = re.search(r'"IOPlatformUUID"\s*=\s*"([^"]+)"', out)
        if match:
            return match.group(1)
    raise RuntimeError("could not read a machine id on this platform")


def machine_code() -> str:
    """This machine's code, 'XXXX-XXXX-XXXX-XXXX'. Raises RuntimeError if no machine id is readable."""
    return machine_code_from_id(platform_machine_id())


# ------------------------------------------------------------------ verification
@dataclass
class Licence:
    licence_id: str
    tier: str
    tier_id: int
    issued: int
    expires: int
    hwid: str
    flags: int = 0

    @property
    def is_trial(self) -> bool:
        return bool(self.flags & FLAG_TRIAL)

    @property
    def transfers_present(self) -> bool:
        return bool(self.flags & FLAG_TRANSFERS_PRESENT)

    @property
    def transfers_left(self) -> int | None:
        """Transfers left at issue time, or None when the key has no count (older keys / trials)."""
        if self.is_trial or not self.transfers_present:
            return None
        return (int(self.flags) & FLAG_TRANSFERS_MASK) >> FLAG_TRANSFERS_SHIFT


@dataclass
class VerifyResult:
    ok: bool
    state: str  # valid | malformed | bad_signature | wrong_machine | expired | unsupported | unavailable
    reason: str
    licence: Licence | None = None


def parse_key(text: str) -> bytes:
    clean = "".join(ch for ch in str(text or "").upper() if ch not in "- \t\r\n")
    if not clean.startswith(PREFIX):
        raise LicenceError("A licence key starts with ANVIL-")
    return b32decode(clean[len(PREFIX):], PAYLOAD_LEN + SIG_LEN)


def _public_keys(public_keys: tuple[str, ...] | list[str] | None):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    return [Ed25519PublicKey.from_public_bytes(bytes.fromhex(h)) for h in (public_keys or PUBLIC_KEYS_HEX)]


def verify_key(key_text: str, *, hwid: str | None = None, now: int | None = None,
               public_keys: tuple[str, ...] | list[str] | None = None) -> VerifyResult:
    """Same checks, same order, as the generator's reference verify() (SPEC.md).

    ``hwid`` defaults to this machine's code. ``public_keys`` is for tests only.
    """
    try:
        data = parse_key(key_text)
    except LicenceError as exc:
        return VerifyResult(False, "malformed", f"That doesn't look like an Anvil-LLM licence key ({exc}).")
    try:
        from cryptography.exceptions import InvalidSignature
        keys = _public_keys(public_keys)
    except ImportError:
        return VerifyResult(False, "unavailable", "The 'cryptography' package is not installed, so keys cannot be checked.")
    payload, sig = data[:PAYLOAD_LEN], data[PAYLOAD_LEN:]
    for pub in keys:
        try:
            pub.verify(sig, payload)
            break
        except InvalidSignature:
            continue
    else:
        return VerifyResult(False, "bad_signature", "Bad signature: this key was not issued by Anvil-LLM, or it was altered.")
    magic, version, tier_id, lid, issued, expires, raw_hwid, flags = struct.unpack(PAYLOAD_FMT, payload)
    if magic != MAGIC:
        return VerifyResult(False, "unsupported", "Not an Anvil-LLM licence key.")
    if version != VERSION:
        return VerifyResult(False, "unsupported", f"Unsupported key version {version}. Update Anvil-LLM.")
    lic = Licence(
        licence_id=str(uuid.UUID(bytes=lid)), tier=TIERS.get(tier_id, ""), tier_id=tier_id,
        issued=issued, expires=expires, hwid=format_hwid(raw_hwid), flags=flags,
    )
    if lic.licence_id in REVOKED_LICENCE_IDS:
        return VerifyResult(False, "revoked", "This licence has been revoked.", lic)
    if not lic.tier:
        return VerifyResult(False, "unsupported", f"This key has a tier ({tier_id}) this version doesn't know. Update Anvil-LLM.", lic)
    try:
        mine = hwid_bytes(hwid) if hwid is not None else hwid_bytes(machine_code())
    except (LicenceError, RuntimeError) as exc:
        return VerifyResult(False, "unavailable", f"Could not work out this machine's code: {exc}", lic)
    if mine != raw_hwid:
        return VerifyResult(False, "wrong_machine", "This licence was issued for a different machine.", lic)
    if lic.is_trial and not expires:
        return VerifyResult(False, "malformed", "Malformed trial key: a trial must have an expiry.", lic)
    t = int(time.time()) if now is None else int(now)
    if expires and t > expires:
        return VerifyResult(False, "expired", "Trial expired." if lic.is_trial else "Licence expired.", lic)
    return VerifyResult(True, "valid", "Valid.", lic)


def key_fingerprint(key_text: str) -> bytes:
    """16-byte fingerprint of the whole licence key (payload + signature): SHA-256(key bytes)[:16].

    Used by deregistration codes to prove the sender held this exact key text.
    """
    return hashlib.sha256(parse_key(key_text)).digest()[:16]
