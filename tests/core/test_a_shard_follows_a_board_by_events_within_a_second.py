"""A shard follows one root on a source node by events: a note written there is found by search on
the shard within a second.

The source serves its `/core/peer` routes; the shard runs `mantle-follow`'s client against them in
a thread. Both nodes hold a custody of the person's master key, the source holds the mesh
authority key and the shard verifies with its public key. Only the followed root comes across.
"""
from __future__ import annotations

import os
import threading
import time

import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from mantle.core import shard as shard_root
from mantle.core import router as core_router
from mantle.core.peer import CorePeer, follow
from mantle.core.service import Core, NotFound
from mantle.core.store import Store
from mantle.main import app
from mantle.scripts.follow import HttpPeer
from mantle.search.mantle.oracle import FernetMasterKeyStore

WORKSPACE = "application/vnd.agience.workspace+json"


def _raw(key) -> str:
    return key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                             serialization.NoEncryption()).hex()


@pytest.fixture
def nodes(tmp_path, monkeypatch):
    key = Ed25519PrivateKey.generate()
    (tmp_path / "authority.key").write_text(_raw(key), encoding="utf-8")
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_KEY", str(tmp_path / "authority.key"))
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_PUB", key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex())
    custody = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    s1, s2 = os.urandom(32), os.urandom(32)
    source = Core(Store(str(tmp_path / "source.db")), lambda: s1, keyring=custody)
    shard = Core(Store(str(tmp_path / "shard.db")), lambda: s2, keyring=custody)
    monkeypatch.setattr(core_router, "_core", source)
    yield source, shard, key.public_key()
    source.store.close()
    shard.store.close()


def _post(client, path, body):
    r = client.post(path, json=body)
    assert r.status_code < 300, r.text
    return r.json()


def test_a_note_on_the_source_is_found_on_the_shard_within_a_second(nodes):
    source, shard, pub = nodes
    writer, reader = TestClient(app), TestClient(app)
    board = _post(writer, "/core/nodes", {"content_type": WORKSPACE,
                                          "context": {"title": "Board"}})["id"]
    _post(writer, "/core/nodes", {"content_type": WORKSPACE, "context": {"title": "Elsewhere"},
                                  "content": None})
    owner = source.store.owner_of(board)

    follower = CorePeer(shard.store, authority=pub, scope=board, core=shard)
    stop = threading.Event()
    pulls = []
    t = threading.Thread(target=follow, args=(follower, HttpPeer(reader, "", board)),
                         kwargs={"stop": stop, "timeout": 5.0, "on_pull": pulls.append},
                         daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 10
        while not pulls and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pulls, "the first pull never ran"
        assert shard.session(owner).read(board)["context"]["title"] == "Board"

        written = time.monotonic()
        note = _post(writer, "/core/nodes", {"content_type": "text/markdown",
                                             "context": {"title": "Ship the quickstart"},
                                             "content": "the pilot starts on zephyrquill day",
                                             "parent": board})["id"]
        found_at = None
        while time.monotonic() - written < 3:
            hits = shard.session(owner).search("zephyrquill")
            if any(h["id"] == note for h in hits):
                found_at = time.monotonic()
                break
            time.sleep(0.02)
        assert found_at is not None, "the note never reached the shard's search"
        assert found_at - written < 1.0, f"found after {found_at - written:.2f} s"
    finally:
        stop.set()
        t.join(timeout=10)

    own = shard_root.root_of(shard.store)       # the shard's own root stays home
    roots = {n.id for n in shard.store.page(limit=500) if n.root_id == n.id} - {own}
    assert roots == {board}, "a root the shard does not follow came across"
    with pytest.raises(NotFound):
        shard.session("someone-else").read(note)
