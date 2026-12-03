"""Pre-download GGUF-Radar check over HTTP Range requests.

Only the GGUF header / metadata (and a small sample after the last tensor) is
fetched — never the multi-GB weights. Approach adapted from GGUF Radar's
``hf_scanner`` (MIT, @Root0ne, https://github.com/Root0ne/gguf-radar).
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from backend.radar.engine import MAX_HEADER_BYTES, RadarReport, scan_source

USER_AGENT = "Anvil-LLM-GGUF-Radar/1.5.0"
REMOTE_BUDGET = min(MAX_HEADER_BYTES, 64 * 1024 * 1024)
_CONTENT_RANGE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")


class RangeUnsupported(Exception):
    pass


class HttpRangeSource:
    """ByteSource backed by HTTP Range requests with a hard byte budget."""

    def __init__(self, url: str, *, timeout: float = 30.0, budget: int = REMOTE_BUDGET, client: httpx.Client | None = None):
        self.url = url
        self.size: int | None = None
        self.bytes_read = 0
        self.budget = budget + 2 * 1024 * 1024
        self._own = client is None
        self._client = client or httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT})
        self._probe()

    def _fetch(self, start: int, end: int) -> tuple[bytes, int | None, bool]:
        want = end - start + 1
        if self.bytes_read + want > self.budget:
            raise RangeUnsupported("Remote header exceeded the GGUF-Radar Range budget.")
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        with self._client.stream("GET", self.url, headers=headers) as response:
            if response.status_code == 416:
                return b"", self.size, True
            if response.status_code not in (200, 206):
                raise RangeUnsupported(f"Remote server returned HTTP {response.status_code}.")
            partial = response.status_code == 206
            total: int | None = None
            if partial:
                match = _CONTENT_RANGE.search(response.headers.get("content-range", ""))
                if match and match.group(3) != "*":
                    total = int(match.group(3))
            else:
                if start != 0:
                    raise RangeUnsupported("Remote server ignores HTTP Range requests.")
                length = response.headers.get("content-length")
                total = int(length) if length and length.isdigit() else None
            out = bytearray()
            for chunk in response.iter_bytes():
                out += chunk
                if len(out) >= want:
                    break
            data = bytes(out[:want])
        self.bytes_read += len(data)
        return data, total, partial

    def _probe(self) -> None:
        data, total, _ = self._fetch(0, 0)
        self.size = total

    def read_at(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if self.size is not None:
            if offset >= self.size:
                return b""
            length = min(length, self.size - offset)
        data, total, _ = self._fetch(offset, offset + length - 1)
        if total is not None:
            self.size = total
        return data

    def close(self) -> None:
        if self._own:
            self._client.close()


def scan_remote_url(url: str, target: str | None = None, *, timeout: float = 30.0, client: httpx.Client | None = None) -> dict[str, Any]:
    label = target or url
    try:
        source = HttpRangeSource(url, timeout=timeout, client=client)
    except (RangeUnsupported, httpx.HTTPError, OSError) as exc:
        report = RadarReport(target=label, verdict="ERROR", error=f"Remote check failed: {exc}")
        return {**report.to_dict(), "remote": True}
    try:
        report, _ = scan_source(source, label)
    except (RangeUnsupported, httpx.HTTPError, OSError) as exc:
        report = RadarReport(target=label, verdict="ERROR", error=f"Remote check failed: {exc}")
    finally:
        source.close()
    return {**report.to_dict(), "remote": True}
