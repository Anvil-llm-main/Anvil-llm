"""Deregistration codes ("Deregister this machine"): what the seller needs to move a licence to new hardware.

The format is defined by the generator repo (``DEREGISTRATION-SPEC.md``, ``anvil_licgen/dereg.py``). This
is a copy of its ``make_code`` / ``parse_code`` so Anvil needs no import of the generator.

Code bytes (big-endian, 51)::

    magic "ADR1" | version u8 = 1 | licence id (16) | HWID of this machine (10) | deregistered-at u32
    | MAC (16) = HMAC-SHA256(key = the 64-byte Ed25519 signature inside the licence key, msg = the first 35 bytes)[:16]

Text = "ANVDR-" + Crockford base32 of the 51 bytes, groups of 6 joined by "-" (82 characters).

Only someone holding the licence key text can produce the MAC (the signature bytes are never shown), and
the seller keeps every key issued, so it can recompute it. Anvil deletes the stored key when it makes the
code, so the old install drops to Free. Offline keys can't be switched off remotely, so the code proves the
customer held the key on that machine and asked to move it; it can't prove the old install stopped.
"""

from __future__ import annotations

import hashlib
import hmac
import struct
import time
import uuid
from dataclasses import dataclass

from backend.licensing import keys

MAGIC = b"ADR1"
VERSION = 1
PREFIX = "ANVDR-"
HEADER_FMT = ">4sB16s10sI"
HEADER_LEN = struct.calcsize(HEADER_FMT)  # 35
MAC_LEN = 16
CODE_LEN = HEADER_LEN + MAC_LEN  # 51


@dataclass
class Deregistration:
    licence_id: str
    hwid: str
    deregistered_at: int


def _mac(licence_key_text: str, header: bytes) -> bytes:
    sig = keys.parse_key(licence_key_text)[keys.PAYLOAD_LEN:]
    return hmac.new(sig, header, hashlib.sha256).digest()[:MAC_LEN]


def make_code(licence_key_text: str, *, now: int | None = None) -> str:
    """Build the code for the stored licence key (the caller has already checked the key is valid for this machine)."""
    data = keys.parse_key(licence_key_text)
    _magic, _ver, _tier, lid, _issued, _expires, raw_hwid, _flags = struct.unpack(keys.PAYLOAD_FMT, data[:keys.PAYLOAD_LEN])
    header = struct.pack(HEADER_FMT, MAGIC, VERSION, lid, raw_hwid, int(time.time()) if now is None else int(now))
    s = keys.b32encode(header + _mac(licence_key_text, header))
    return PREFIX + "-".join(s[i:i + 6] for i in range(0, len(s), 6))


def parse_code(text: str) -> tuple[Deregistration, bytes, bytes]:
    """Returns (fields, header bytes, mac). Does not check the MAC (that needs the licence key)."""
    clean = "".join(ch for ch in str(text or "").upper() if ch not in "- \t\r\n")
    if not clean.startswith("ANVDR"):
        raise keys.LicenceError("A deregistration code starts with ANVDR-")
    raw = keys.b32decode(clean[5:], CODE_LEN)
    header, mac = raw[:HEADER_LEN], raw[HEADER_LEN:]
    magic, version, lid, hw, ts = struct.unpack(HEADER_FMT, header)
    if magic != MAGIC:
        raise keys.LicenceError("not an Anvil-LLM deregistration code")
    if version != VERSION:
        raise keys.LicenceError(f"unsupported deregistration code version {version}")
    return Deregistration(str(uuid.UUID(bytes=lid)), keys.format_hwid(hw), ts), header, mac


def check_code(code_text: str, licence_key_text: str) -> Deregistration:
    """What the seller does (reference, for tests): the MAC must match the licence key. Raises LicenceError."""
    dereg, header, mac = parse_code(code_text)
    if not hmac.compare_digest(_mac(licence_key_text, header), mac):
        raise keys.LicenceError("bad code (not produced by this licence, or altered)")
    return dereg
