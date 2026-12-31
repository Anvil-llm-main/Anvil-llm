"""v2.0: ui.page_label is cleaned and capped like ui.panel_label."""

import pytest

from backend.plugins.manifest import ManifestError, validate


def _manifest(**ui):
    return {
        "id": "notes",
        "name": "Notes",
        "version": "1.0.0",
        "description": "Notes",
        "anvil_min": "2.0.0",
        "tier": "free",
        "entry": "plugin.py",
        "permissions": [],
        "ui": ui,
    }


def test_page_label_is_cleaned_and_capped():
    clean = validate(_manifest(page="ui/page.js", page_label="  My   notes tab that is far too long  "))
    assert clean["ui"]["page"] == "ui/page.js"
    assert clean["ui"]["page_label"] == "My notes tab that is far"
    assert len(clean["ui"]["page_label"]) <= 24
    with pytest.raises(ManifestError):
        validate(_manifest(page="ui/page.js", page_label=12))
