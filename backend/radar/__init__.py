"""Built-in GGUF-Radar integrity scanner for Anvil-LLM.

Static inspection rules are adapted from GGUF Radar by @Root0ne
(https://github.com/Root0ne/gguf-radar), used under the MIT License.
See ``backend/radar/LICENSE-gguf-radar``.
"""

from backend.radar.engine import (  # noqa: F401
    ATTRIBUTION,
    RadarReport,
    scan_bytes,
    scan_local_file,
    scan_source,
)
