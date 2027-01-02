"""Bundled plugin manifests must pass the real validator."""

import json
from pathlib import Path

from backend.plugins.manifest import validate

ROOT = Path(__file__).resolve().parents[1] / "backend" / "builtin_plugins"


def test_bundled_plugin_manifests_validate():
    manifests = sorted(ROOT.glob("*/plugin.json"))
    assert manifests
    for path in manifests:
        data = json.loads(path.read_text(encoding="utf-8"))
        cleaned = validate(data, folder_name=path.parent.name)
        assert cleaned["id"] == path.parent.name
