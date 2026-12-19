"""A home node dials the node its owner enrolled it from, and the owner's rows reach both ends.

Two cores with no plane, bucket or folder between them: the origin serves its `/core` routes, and
the home node calls them on the owner's sign-in (`mesh.core_plane.dial`). Each round pulls every
root the owner reaches there, then sends back what the owner wrote on the home node, which the
origin applies as the owner's own writes (`core.peer.owners_writes`). The origin holds the mesh
authority key, and the home node verifies its grants with the public key, so a share revoked on
the origin reaches the home node signed. Pharos, peering a local shard with a hosted shard.
"""
from __future__ import annotations

import os

import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from mantle.core import grants
from mantle.core import router as core_router
from mantle.core.peer import _k, owners_writes
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.main import app
from mantle.mesh import core_plane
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
    origin = Core(Store(str(tmp_path / "origin.db")), lambda: s1, keyring=custody)
    home = Core(Store(str(tmp_path / "home.db")), lambda: s2, keyring=custody)
    monkeypatch.setattr(core_router, "_core", origin)
    client = TestClient(app)
    yield origin, home, client
    origin.store.close()
    home.store.close()


def _post(client, path, body):
    r = client.post(path, json=body)
    assert r.status_code < 300, r.text
    return r.json()


def _dial(home, client):
    return core_plane.dial(home, "http://testserver", "", client=client)


def test_a_note_written_on_the_home_node_is_found_on_the_origin(nodes) -> None:
    origin, home, client = nodes
    board = _post(client, "/core/nodes", {"content_type": WORKSPACE,
                                          "context": {"title": "Notes"}})["id"]
    owner = origin.store.owner_of(board)

    _dial(home, client)
    assert home.session(owner).read(board)["context"]["title"] == "Notes"

    note = home.session(owner).create(content_type="text/markdown",
                                      context={"title": "Harbour"},
                                      content="the quartz lighthouse names a marigoldfjord pilot",
                                      parent=board)["id"]
    moved = _dial(home, client)[board]
    assert moved["pushed"]["applied"] >= 2 and moved["pushed"]["refused"] == 0, moved
    hits = origin.session(owner).search("marigoldfjord")
    assert [h["id"] for h in hits] == [note], "the home node's note is not found on the origin"


def test_a_share_revoked_on_the_origin_reaches_the_home_node(nodes) -> None:
    origin, home, client = nodes
    board = _post(client, "/core/nodes", {"content_type": WORKSPACE,
                                          "context": {"title": "Shared"}})["id"]
    share = {"id": "g-bob", "grantee_type": "user", "grantee_id": "bob", "resource_id": board,
             "granted_by": "owner", "effect": "allow", "state": "active", "can_read": True}
    grants.mirror(share, origin.store)
    _dial(home, client)

    def state():
        row = home.store.connect().execute("SELECT state FROM grants WHERE id = ?",
                                           ("g-bob",)).fetchone()
        return row and row[0]
    assert state() == "active"

    grants.mirror({**share, "state": "revoked"}, origin.store)     # as the app's revoke commits
    _dial(home, client)
    assert state() == "revoked", "the revoke did not reach the home node"


def test_the_origin_applies_only_the_owner_s_own_writes_under_the_root(nodes) -> None:
    origin, home, client = nodes
    board = _post(client, "/core/nodes", {"content_type": WORKSPACE,
                                          "context": {"title": "Mine"}})["id"]
    other = _post(client, "/core/nodes", {"content_type": WORKSPACE,
                                          "context": {"title": "Other"}})["id"]
    node = {"id": "n-1", "root_id": board, "content_type": "text/plain", "created_at": 1.0,
            "updated_at": 1.0, "sealed": None, "content_ref": None}
    rows = [
        {"key": _k("grant", "g-x"), "id": "g-x", "grantee": "mallory", "resource": board,
         "mask": 255, "state": "active"},                                # a grant
        {"key": _k("owner", board), "root_id": board, "owner": "mallory"},  # a root's owner
        {**node, "key": _k("node", "n-2"), "id": "n-2", "root_id": other},  # another root
        {**node, "key": _k("node", "n-9")},                              # a key naming another
        {"key": _k("edge", board, other), "src": board, "dst": other, "origin": True,
         "propagate": 1, "pos": 0.0},                                    # an edge out of the root
    ]
    r = client.post(f"/core/peer/{board}/apply", json={"rows": rows})
    assert r.status_code == 200, r.text
    assert r.json() == {"applied": 0, "refused": len(rows)}
    assert origin.store.owner_of(board) != "mallory"
    assert origin.store.node("n-2") is None and origin.store.node("n-9") is None


def test_a_node_the_caller_may_not_update_is_refused(nodes) -> None:
    origin, _, client = nodes
    board = _post(client, "/core/nodes", {"content_type": WORKSPACE,
                                          "context": {"title": "Read only"}})["id"]
    held = origin.store.node(board)
    row = {"key": _k("node", board), "id": board, "root_id": board,
           "content_type": held.content_type, "created_at": held.created_at,
           "updated_at": held.updated_at + 10, "sealed": None, "content_ref": None}
    taken, refused = owners_writes(origin.store, board, [row], lambda nid, action: action == "read")
    assert (taken, refused) == ([], 1)
    taken, refused = owners_writes(origin.store, board, [row], lambda nid, action: True)
    assert (len(taken), refused) == (1, 0)


def test_a_revoke_on_the_origin_wakes_the_home_node_s_round_at_once(nodes) -> None:
    """B-9243: the home node waits on the origin's change mark (`core_plane.watch`), so a revoke there
    starts its round within 2 s, not on the 30 s interval."""
    import threading
    import time

    origin, home, client = nodes
    board = _post(client, "/core/nodes", {"content_type": WORKSPACE,
                                          "context": {"title": "Shared"}})["id"]
    share = {"id": "g-bob", "grantee_type": "user", "grantee_id": "bob", "resource_id": board,
             "granted_by": "owner", "effect": "allow", "state": "active", "can_read": True}
    grants.mirror(share, origin.store)
    _dial(home, client)
    wake, stop = threading.Event(), threading.Event()
    watcher = threading.Thread(target=core_plane.watch, args=("http://testserver", "", wake, stop),
                               kwargs={"client": client}, daemon=True)
    watcher.start()
    assert wake.wait(10), "the watcher never read the origin's change mark"
    wake.clear()

    revoked = time.monotonic()
    grants.mirror({**share, "state": "revoked"}, origin.store)
    assert wake.wait(2), "the revoke did not wake the round within 2 s"
    _dial(home, client)
    row = home.store.connect().execute("SELECT state FROM grants WHERE id = ?", ("g-bob",)).fetchone()
    assert row[0] == "revoked" and time.monotonic() - revoked < 2, "the round did not carry it"
    stop.set()
    grants.mirror({**share, "state": "revoked"}, origin.store)
    watcher.join(10)
