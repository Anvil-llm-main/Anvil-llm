"""Anvil-LLM plugin signatures: verification only (v1.6.0).

Every plugin folder may carry ``plugin.sig`` (JSON). It holds a sha256 for every file in the
folder plus an Ed25519 signature over a canonical manifest::

    {"format": "anvil-plugin-sig", "version": 1, "id", "plugin_version", "tier",
     "files": {"<relative path>": "<sha256 hex>"}, "public_key": "<hex>", "signature": "<base64>"}

Signed bytes: ``b"ANVIL-PLUGIN-SIG-v1\n" + json.dumps(manifest, sort_keys=True, separators=(",", ":"))``
where manifest is the six fields format, version, id, plugin_version, tier, files.

Anvil only ever VERIFIES here. It holds public keys only (the same ones that check licence keys,
``backend.licensing.keys.PUBLIC_KEYS_HEX``). Nothing in Anvil can create a signature.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

SIG_NAME = "plugin.sig"
SIG_FORMAT = "anvil-plugin-sig"
SIG_VERSION = 1
DOMAIN_PREFIX = b"ANVIL-PLUGIN-SIG-v1\n"
MANIFEST_KEYS = ("format", "version", "id", "plugin_version", "tier", "files")
SIG_DOC_KEYS = set(MANIFEST_KEYS) | {"public_key", "signature"}



def trusted_public_keys() -> tuple[str, ...]:
    """Public keys Anvil trusts for plugins: the licence public keys (read live so tests can patch them)."""
    from backend.licensing import keys

    return tuple(k.lower() for k in keys.PUBLIC_KEYS_HEX)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------- helpers
def is_junk(rel_path: str) -> bool:
    """True for files that are never signed and never allowed in a signed zip."""
    parts = PurePosixPath(rel_path).parts
    if any(p in ("__pycache__", ".pytest_cache") for p in parts):
        return True
    return rel_path.endswith(".pyc")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(manifest: Mapping) -> bytes:
    """The exact bytes that are signed / verified."""
    body = json.dumps(dict(manifest), sort_keys=True, separators=(",", ":")).encode()
    return DOMAIN_PREFIX + body


def build_manifest(plugin_id: str, plugin_version: str, tier: str, files: Mapping[str, str]) -> dict:
    return {
        "format": SIG_FORMAT,
        "version": SIG_VERSION,
        "id": plugin_id,
        "plugin_version": plugin_version,
        "tier": tier,
        "files": dict(sorted(files.items())),
    }


# ---------------------------------------------------------------- collecting files
@dataclass
class Collected:
    files: dict[str, str] = field(default_factory=dict)  # rel path -> sha256 (excludes plugin.sig, junk)
    junk: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    sig_bytes: bytes | None = None
    plugin_json_bytes: bytes | None = None


def _safe_rel(rel: str) -> bool:
    if not rel or rel.startswith("/") or "\\" in rel or re.match(r"^[A-Za-z]:", rel):
        return False
    return all(p not in ("", ".", "..") for p in rel.split("/"))


def collect_zip(zip_path: Path, plugin_id: str) -> Collected:
    out = Collected()
    prefix = plugin_id + "/"
    with zipfile.ZipFile(zip_path) as zf:
        seen: set[str] = set()
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.endswith("/"):
                continue
            if name in seen:
                out.problems.append(f"duplicate entry in zip: {name}")
                continue
            seen.add(name)
            if name.split("/", 1)[0] == "__MACOSX":
                continue
            if not name.startswith(prefix):
                out.problems.append(f"file outside the plugin folder {plugin_id}/: {name}")
                continue
            rel = name[len(prefix):]
            if not _safe_rel(rel):
                out.problems.append(f"unsafe path in zip: {name}")
                continue
            data = zf.read(info)
            if rel == SIG_NAME:
                out.sig_bytes = data
                continue
            if is_junk(rel):
                out.junk.append(rel)
                continue
            out.files[rel] = sha256_bytes(data)
            if rel == "plugin.json":
                out.plugin_json_bytes = data
    return out


def collect_folder(folder: Path) -> Collected:
    out = Collected()
    folder = Path(folder)
    for root, dirs, names in os.walk(folder, followlinks=False):
        root_p = Path(root)
        for d in list(dirs):
            if (root_p / d).is_symlink():
                out.problems.append(f"symlink not allowed: {(root_p / d).relative_to(folder).as_posix()}")
                dirs.remove(d)
        for n in names:
            p = root_p / n
            rel = p.relative_to(folder).as_posix()
            if p.is_symlink():
                out.problems.append(f"symlink not allowed: {rel}")
                continue
            data = p.read_bytes()
            if rel == SIG_NAME:
                out.sig_bytes = data
                continue
            if is_junk(rel):
                out.junk.append(rel)
                continue
            out.files[rel] = sha256_bytes(data)
            if rel == "plugin.json":
                out.plugin_json_bytes = data
    return out


# ---------------------------------------------------------------- verification
@dataclass
class VerifyResult:
    ok: bool
    reasons: list[str]
    has_sig: bool = False
    signer: str | None = None  # full hex of the signer public key (if readable)

    @property
    def signer_short(self) -> str | None:
        return self.signer[:16] if self.signer else None


def verify_signature(
    plugin_id: str,
    files: Mapping[str, str],
    sig_bytes: bytes | None,
    plugin_json_bytes: bytes | None,
    trusted_keys: Iterable[str] | None = None,
    extra_problems: Iterable[str] = (),
) -> VerifyResult:
    """Core check. ``files`` maps relative path -> sha256 of every file actually present
    (excluding plugin.sig and junk). Returns every reason found, not just the first."""
    trusted = tuple(k.lower() for k in (trusted_public_keys() if trusted_keys is None else trusted_keys))
    reasons: list[str] = list(extra_problems)
    if sig_bytes is None:
        return VerifyResult(False, ["no plugin.sig in the plugin"] + reasons, has_sig=False)

    try:
        doc = json.loads(sig_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return VerifyResult(False, ["plugin.sig is not valid JSON"] + reasons, has_sig=True)
    if not isinstance(doc, dict):
        return VerifyResult(False, ["plugin.sig must be a JSON object"] + reasons, has_sig=True)

    pub_hex = doc.get("public_key")
    signer = pub_hex.lower() if isinstance(pub_hex, str) and _HEX64.match(pub_hex.lower() or "") else None

    extra_keys = set(doc) - SIG_DOC_KEYS
    missing_keys = SIG_DOC_KEYS - set(doc)
    if missing_keys:
        reasons.append(f"plugin.sig is missing fields: {', '.join(sorted(missing_keys))}")
    if extra_keys:
        reasons.append(f"plugin.sig has unknown fields: {', '.join(sorted(extra_keys))}")
    if reasons and missing_keys:
        return VerifyResult(False, reasons, has_sig=True, signer=signer)

    if doc["format"] != SIG_FORMAT or doc["version"] != SIG_VERSION:
        reasons.append(f"unsupported signature format/version: {doc['format']!r} v{doc['version']!r}")
        return VerifyResult(False, reasons, has_sig=True, signer=signer)

    manifest = {k: doc[k] for k in MANIFEST_KEYS}
    signed_files = manifest["files"]
    if not isinstance(signed_files, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and _HEX64.match(v) for k, v in signed_files.items()
    ):
        reasons.append("plugin.sig 'files' must map paths to sha256 hex strings")
        return VerifyResult(False, reasons, has_sig=True, signer=signer)

    # 1. signer trusted?
    if signer is None:
        reasons.append("signer public_key is not 64 hex characters")
        return VerifyResult(False, reasons, has_sig=True, signer=None)
    if signer not in trusted:
        reasons.append(f"signer key {signer[:16]}... is not trusted by Anvil")

    # 2. signature valid?
    sig_ok = False
    try:
        signature = base64.b64decode(str(doc["signature"]), validate=True)
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(signer)).verify(signature, canonical_bytes(manifest))
        sig_ok = True
    except (InvalidSignature, ValueError, binascii.Error):
        reasons.append("signature is invalid (the signed data does not match the signature)")

    # 3. files match
    for rel, digest in sorted(signed_files.items()):
        if rel not in files:
            reasons.append(f"signed file is missing: {rel}")
        elif files[rel] != digest:
            reasons.append(f"file was changed after the signature was made: {rel}")
    for rel in sorted(set(files) - set(signed_files)):
        reasons.append(f"extra file not covered by the signature: {rel}")

    # 4. identity matches plugin.json
    if manifest["id"] != plugin_id:
        reasons.append(f"signature id {manifest['id']!r} does not match the plugin folder {plugin_id!r}")
    if plugin_json_bytes is None:
        reasons.append("plugin.json is missing")
    else:
        try:
            pj = json.loads(plugin_json_bytes.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            pj = None
            reasons.append("plugin.json is not valid JSON")
        if isinstance(pj, dict):
            if pj.get("id") != manifest["id"]:
                reasons.append(f"plugin.json id {pj.get('id')!r} does not match signed id {manifest['id']!r}")
            if pj.get("tier") != manifest["tier"]:
                reasons.append(f"plugin.json tier {pj.get('tier')!r} does not match signed tier {manifest['tier']!r}")
            if pj.get("version") != manifest["plugin_version"]:
                reasons.append(
                    f"plugin.json version {pj.get('version')!r} does not match signed version {manifest['plugin_version']!r}"
                )

    return VerifyResult(not reasons and sig_ok, reasons, has_sig=True, signer=signer)


def verify_zip(zip_path: Path, plugin_id: str, trusted_keys: Iterable[str] | None = None) -> VerifyResult:
    c = collect_zip(Path(zip_path), plugin_id)
    return verify_signature(plugin_id, c.files, c.sig_bytes, c.plugin_json_bytes, trusted_keys, c.problems)


def verify_folder(folder: Path, trusted_keys: Iterable[str] | None = None) -> VerifyResult:
    """Verify an installed plugin folder (its name is the plugin id)."""
    folder = Path(folder)
    c = collect_folder(folder)
    return verify_signature(folder.resolve().name, c.files, c.sig_bytes, c.plugin_json_bytes, trusted_keys, c.problems)
