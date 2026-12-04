"""v1.5.5: cache-busting tied to the app version.

Every UI asset URL carries ``?v=<__version__>`` at serve time, so a browser can never mix an
old cached module with a new one after an in-app update:

* HTML shells (``/``, ``/login``, ``/licenses``): every ``/css/*.css`` and ``/js/*.js``
  reference gets ``?v=<version>`` (an outdated ``?v=`` in the file is replaced).
* ES modules under ``/js``: relative imports (``from "./x.js"``, ``import("./x.js")``) get
  the same ``?v=``, so the whole module graph is re-fetched once per version and every module
  resolves to exactly one URL (no duplicate module instances with split state).

Responses carry a strong ETag so ``Cache-Control: no-cache`` revalidation is a cheap 304.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from threading import Lock

from backend import __version__

_HTML_ASSET_RE = re.compile(r'(\b(?:href|src)=")(/(?:css|js)/[A-Za-z0-9_./-]+\.(?:css|js))(?:\?v=[^"]*)?(")')
_JS_IMPORT_RE = re.compile(
    r'''((?:\bfrom\s+|\bimport\s*\(\s*|\bimport\s+)["'])(\.{1,2}/[A-Za-z0-9_./-]+\.js)(?:\?v=[^"']*)?(["'])'''
)
_CACHE: dict[tuple[str, float, int, str], tuple[str, str]] = {}
_LOCK = Lock()


def asset_version() -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "", str(__version__)) or "0"


def version_html(text: str, version: str | None = None) -> str:
    ver = version or asset_version()
    return _HTML_ASSET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}?v={ver}{m.group(3)}", text)


def version_js_imports(text: str, version: str | None = None) -> str:
    ver = version or asset_version()
    return _JS_IMPORT_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}?v={ver}{m.group(3)}", text)


def _render(path: Path, kind: str) -> tuple[str, str]:
    stat = path.stat()
    key = (str(path), stat.st_mtime, stat.st_size, asset_version() + kind)
    with _LOCK:
        hit = _CACHE.get(key)
    if hit:
        return hit
    text = path.read_text(encoding="utf-8")
    body = version_html(text) if kind == "html" else version_js_imports(text)
    etag = '"' + hashlib.sha256(body.encode("utf-8")).hexdigest()[:24] + '"'
    with _LOCK:
        if len(_CACHE) > 256:
            _CACHE.clear()
        _CACHE[key] = (body, etag)
    return body, etag


def render_html(path: Path) -> tuple[str, str]:
    return _render(path, "html")


def render_js(path: Path) -> tuple[str, str]:
    return _render(path, "js")


def safe_js_path(root: Path, raw: str) -> Path | None:
    """Resolve ``raw`` inside ``root`` (no traversal, .js files only)."""
    if not raw or "\x00" in raw or not raw.endswith(".js"):
        return None
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None
