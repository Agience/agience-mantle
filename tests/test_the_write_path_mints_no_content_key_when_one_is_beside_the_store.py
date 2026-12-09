"""The write path's key bootstrap mints no `content.key` into `KEYS_DIR` while one sits beside the
store. `db.backend.content_keys_dir` tries `KEYS_DIR` first, so a key minted there would replace
the store's own key at the next start and leave everything already in the CAS unreadable.
"""
from __future__ import annotations

from pathlib import Path

from mantle.db import backend
from mantle.services import content_service
from mantle.shard.content import put_content
from mantle.shard.sqlite_store import FsContentStore


def test_the_write_path_mints_no_content_key_when_one_is_beside_the_store(tmp_path: Path,
                                                                          monkeypatch):
    root = tmp_path / "store"
    content_keys = root / "keys"
    content_keys.mkdir(parents=True)
    put_content(FsContentStore(str(root / "cas")), content_keys, b"seed")   # mints content.key
    key = (content_keys / "content.key").read_bytes()

    service_keys = tmp_path / "service-keys"
    service_keys.mkdir()
    monkeypatch.setenv("KEYS_DIR", str(service_keys))
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(root / "lattice.db"))

    content_service._bootstrap_local_content()

    assert not (service_keys / "content.key").exists()
    assert (content_keys / "content.key").read_bytes() == key
    assert backend.content_keys_dir() == content_keys


def test_the_write_path_still_mints_the_first_content_key(tmp_path: Path, monkeypatch):
    root = tmp_path / "store"
    root.mkdir()
    service_keys = tmp_path / "service-keys"
    service_keys.mkdir()
    monkeypatch.setenv("KEYS_DIR", str(service_keys))
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(root / "lattice.db"))

    content_service._bootstrap_local_content()

    assert (service_keys / "content.key").exists()
    assert backend.content_keys_dir() == service_keys
