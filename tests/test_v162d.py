"""v1.6.2d: read-only folder browser for mounted shares, plugin ctx.storage, folder_picker widget."""

import asyncio
import os
from pathlib import Path

import pytest

from backend.plugins import manifest as mf
from backend.storage import browse, mounts


@pytest.fixture()
def shares(tmp_path, monkeypatch):
    mount_root = tmp_path / "anvil-mounts"
    share = mount_root / "share-a"
    (share / "Docs").mkdir(parents=True)
    (share / "Docs" / "Invoices").mkdir()
    (share / "Photos").mkdir()
    (share / ".hidden").mkdir()
    (share / "notes.txt").write_text("x")
    stale = mount_root / "share-stale"  # in the table, folder missing
    system = tmp_path / "sys-share"
    (system / "Media").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (share / "escape").symlink_to(outside)

    monkeypatch.setenv("LLM_DASH_MOUNT_ROOT", str(mount_root))
    proc = tmp_path / "proc_mounts"
    proc.write_text(
        "/dev/sda1 / ext4 rw 0 0\n"
        f"//nas/share-a {share} cifs ro 0 0\n"
        f"nas:/sys {system} nfs4 ro 0 0\n"
    )
    real = mounts.read_proc_mounts
    monkeypatch.setattr(mounts, "read_proc_mounts", lambda path=None: real(str(proc)))
    rows = [
        {"name": "share-a", "mount_point": str(share), "read_only": 1},
        {"name": "share-stale", "mount_point": str(stale), "read_only": 1},
    ]
    monkeypatch.setattr(mounts, "list_rows", lambda: rows)
    return {"share": share, "system": system, "outside": outside, "stale": stale}


def test_roots_list_managed_and_system(shares):
    roots = browse.browse(None)["roots"]
    paths = {r["path"] for r in roots}
    assert os.path.realpath(shares["share"]) in paths
    assert os.path.realpath(shares["system"]) in paths
    assert all(set(r) == {"name", "path", "read_only", "mounted"} for r in roots)


def test_lists_subfolders_only_sorted_no_dotfolders_no_escape(shares):
    data = browse.browse(str(shares["share"]))
    assert [d["name"] for d in data["dirs"]] == ["Docs", "Photos"]
    assert data["parent"] is None
    assert data["truncated"] is False
    sub = browse.browse(str(shares["share"] / "Docs"))
    assert sub["parent"] == os.path.realpath(shares["share"])
    assert [d["name"] for d in sub["dirs"]] == ["Invoices"]


def test_escape_attempts_are_refused(shares):
    for bad in (str(shares["share"] / ".." / ".." ), str(shares["share"] / "escape"), str(shares["outside"])):
        with pytest.raises(browse.BrowseError) as err:
            browse.browse(bad)
        assert err.value.status == 403


def test_unmounted_share_message(shares):
    with pytest.raises(browse.BrowseError) as err:
        browse.browse(str(shares["stale"]))
    assert err.value.status == 404
    assert "not mounted" in err.value.message


def test_relative_path_rejected(shares):
    with pytest.raises(browse.BrowseError) as err:
        browse.browse("share-a")
    assert err.value.status == 400


def test_cap_and_truncated(shares, monkeypatch):
    monkeypatch.setattr(browse, "MAX_ENTRIES", 1)
    data = browse.browse(str(shares["share"]))
    assert len(data["dirs"]) == 1 and data["truncated"] is True


def test_manifest_folder_picker():
    item = {"key": "collections", "type": "list", "widget": "folder_picker", "picker_format": "name|path"}
    out = mf.validate_setting(item, 0)
    assert out["widget"] == "folder_picker" and out["picker_format"] == "name|path"
    assert "storage.read" in mf.PERMISSIONS
    with pytest.raises(mf.ManifestError):
        mf.validate_setting({"key": "x", "type": "number", "widget": "folder_picker"}, 0)
    with pytest.raises(mf.ManifestError):
        mf.validate_setting({"key": "x", "type": "list", "picker_format": "path"}, 0)
    assert mf.validate_setting({"key": "n", "type": "number", "widget": "slider"}, 0)["widget"] == "slider"


def test_ctx_storage_requires_permission(shares):
    from backend.plugins.context import _Storage

    class Ctx:
        def __init__(self, perms):
            self.perms = perms

        def _need(self, perm):
            if perm not in self.perms:
                raise PermissionError(perm)

    with pytest.raises(PermissionError):
        asyncio.run(_Storage(Ctx([])).roots())
    data = asyncio.run(_Storage(Ctx(["storage.read"])).browse(str(shares["share"])))
    assert [d["name"] for d in data["dirs"]] == ["Docs", "Photos"]


def test_lora_info_keeps_up_to_50_trigger_words(tmp_path):
    from backend.media import loras

    words = [f"trigger {i}" for i in range(60)]
    body = loras.InfoBody(trigger_words=words[:50])
    assert len(body.trigger_words) == 50
    with pytest.raises(Exception):
        loras.InfoBody(trigger_words=words[:51])
    (tmp_path / f"demo{loras.SUFFIX}").write_bytes(b"")
    info = loras.write_info(tmp_path, "demo", {"trigger_words": ["x" * 250] + words[:49]})
    assert len(info["trigger_words"]) == 50
    assert len(info["trigger_words"][0]) == 200
