"""Minimal valid GGUF header bytes for upload tests."""

GGUF_HEADER_SIZE = 24


def valid_gguf(body: bytes = b"", version: int = 3) -> bytes:
    header = (
        b"GGUF"
        + int(version).to_bytes(4, "little")
        + (0).to_bytes(8, "little")
        + (0).to_bytes(8, "little")
    )
    return header + body


def write_gguf_with_metadata(path, metadata: dict[str, str], body: bytes = b"") -> bytes:
    """Write a tiny GGUF file containing only string metadata keys."""
    payload = bytearray()
    for key, value in metadata.items():
        key_b = key.encode("utf-8")
        val_b = value.encode("utf-8")
        payload += len(key_b).to_bytes(8, "little")
        payload += key_b
        payload += (8).to_bytes(4, "little")  # GGUF string type
        payload += len(val_b).to_bytes(8, "little")
        payload += val_b
    data = (
        b"GGUF"
        + (3).to_bytes(4, "little")
        + (0).to_bytes(8, "little")
        + len(metadata).to_bytes(8, "little")
        + payload
        + body
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data
