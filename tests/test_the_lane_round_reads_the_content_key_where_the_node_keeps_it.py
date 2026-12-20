"""The lane round's segment cipher is the node's content key wherever the node keeps it: beside
the store, or in `KEYS_DIR`, where the platform's init writes it (`scripts.dev_init_keys`). A node
set up that way runs its round with no key written by hand, and the round never mints one."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet

from mantle.mesh import sync
from mantle.shard import content as C


@pytest.fixture(autouse=True)
def _no_cached_key():
    C._KEY_CACHE.clear()
    yield
    C._KEY_CACHE.clear()


def _node(tmp_path: Path, monkeypatch):
    root = tmp_path / "home"
    (root / "keys").mkdir(parents=True)
    service_keys = tmp_path / "service-keys"
    service_keys.mkdir()
    monkeypatch.setenv("KEYS_DIR", str(service_keys))
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(root / "lattice.db"))
    return SimpleNamespace(keys_dir=root / "keys"), service_keys


def test_the_round_reads_the_key_the_platform_s_init_wrote_in_keys_dir(tmp_path, monkeypatch):
    store, service_keys = _node(tmp_path, monkeypatch)
    key = Fernet.generate_key()
    (service_keys / "content.key").write_bytes(key)
    token = Fernet(key).encrypt(b"segment")
    assert sync._fernet(store).decrypt(token) == b"segment"
    assert not (store.keys_dir / "content.key").exists()           # nothing minted beside the store


def test_the_store_s_own_key_comes_first(tmp_path, monkeypatch):
    store, service_keys = _node(tmp_path, monkeypatch)
    own, other = Fernet.generate_key(), Fernet.generate_key()
    (store.keys_dir / "content.key").write_bytes(own)
    (service_keys / "content.key").write_bytes(other)
    assert sync._fernet(store).decrypt(Fernet(own).encrypt(b"x")) == b"x"


def test_a_node_with_no_key_anywhere_is_refused_not_minted(tmp_path, monkeypatch):
    store, service_keys = _node(tmp_path, monkeypatch)
    with pytest.raises(C.ContentKeyMissing):
        sync._fernet(store)
    assert not any(p.name == "content.key" for d in (store.keys_dir, service_keys) for p in d.iterdir())
