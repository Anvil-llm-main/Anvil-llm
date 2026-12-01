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
