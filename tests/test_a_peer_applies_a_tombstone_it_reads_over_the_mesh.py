"""A peer applies a tombstone it reads over the mesh (Pharos design/local-first-shard.md).

Two on-disk lattices share one spool plane. An artifact and an edge deleted on one are gone from
the other after a round each, and the other's tombstone table holds both at the deleting node's
`(_origin, _seq)`. A delete of a version the peer has since changed leaves the peer's version:
versions from two origins have no order, so a tombstone removes only the version it deleted.
"""
from __future__ import annotations

import pytest
from cryptography.fernet import Fernet

from mantle.db import constants as K
from mantle.mesh import sync

COL = "application/vnd.agience.collection+json"


@pytest.fixture(autouse=True)
def _test_keys(monkeypatch):
    from mantle.services import content_crypto

    monkeypatch.setattr(content_crypto, "_default_master_key",
                        lambda p, c=None, *, may_create=False, creator_id=None: b"\x01" * 32)
    monkeypatch.setattr(content_crypto, "_default_collection_key",
                        lambda p, c, *, may_create=False, creator_id=None: b"\x02" * 32)


@pytest.fixture()
def nodes(tmp_path, monkeypatch):
    from mantle.db import lattice_api as la

    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "content.key").write_bytes(Fernet.generate_key())
    monkeypatch.setenv(sync.MESH_SPOOL_DIR, str(tmp_path / "plane"))
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_KEY", raising=False)
    out = {}
    for name in ("node-a", "node-b"):
        s = la.open_database(str(tmp_path / ("%s.db" % name)), origin=name)
        s.keys_dir = keys
        out[name] = s

    def rounds(times=2):
        for _ in range(times):
            for name, store in out.items():
                monkeypatch.setenv("EMBER_NODE_ID", name)
                sync.reconcile_via_s3(store)

    yield out["node-a"], out["node-b"], rounds
    for s in out.values():
        s.close()


def _note(store, rid, content):
    store.artifacts.put_artifact({"id": rid, "content_type": "text/plain", "state": "live",
                                  "collection_id": "col-1", "created_by": "alice",
                                  "content": content})


def _edge(store, src, dst, label="depends_on"):
    return store.graph.db.read().execute(
        "SELECT _origin, _seq FROM edge WHERE edge_key = ?", (K.edge_key(src, dst, label),)
    ).fetchone()


def _tomb(store, kind, rid):
    row = store.graph.db.read().execute(
        "SELECT _origin, _seq FROM tombstone WHERE kind = ? AND id = ?", (kind, rid)).fetchone()
    return tuple(row) if row else None


def test_an_artifact_and_an_edge_deleted_on_one_node_are_gone_from_its_peer(nodes):
    a, b, rounds = nodes
    a.artifacts.put_artifact({"id": "col-1", "content_type": COL, "state": "live",
                              "created_by": "alice"})
    for rid in ("m1", "m2", "m3"):
        _note(a, rid, "note " + rid)
    a.graph.add_edges([("m2", "m3", "depends_on", {})])
    rounds()
    assert b.artifacts.get_artifact("m1") is not None
    assert _edge(b, "m2", "m3") is not None, "the edge reached the peer"

    a.artifacts.delete_artifact("m1")
    assert a.graph.delete_edge("m2", "m3", "depends_on")
    edge_id = K.edge_key("m2", "m3", "depends_on").hex()
    deleted_at = {"vertex": _tomb(a, "vertex", "m1"), "edge": _tomb(a, "edge", edge_id)}
    assert deleted_at["vertex"][0] == "node-a" and deleted_at["edge"][0] == "node-a"
    rounds()

    assert b.artifacts.get_artifact("m1") is None
    assert _edge(b, "m2", "m3") is None
    assert _tomb(b, "vertex", "m1") == deleted_at["vertex"]
    assert _tomb(b, "edge", edge_id) == deleted_at["edge"]
    assert b.artifacts.get_artifact("m2") is not None, "only what was deleted goes"


def test_a_delete_of_a_version_the_peer_has_changed_leaves_the_peer_s_version(nodes):
    a, b, rounds = nodes
    a.artifacts.put_artifact({"id": "col-1", "content_type": COL, "state": "live",
                              "created_by": "alice"})
    _note(a, "m4", "first")
    rounds()
    assert b.artifacts.get_artifact("m4") is not None
    _note(b, "m4", "changed on b")           # a later version, of b's origin
    a.artifacts.delete_artifact("m4")
    rounds(1)                                # a publishes its delete, then b reads it
    kept = b.artifacts.get_artifact("m4")
    assert kept is not None and kept.get("content") == "changed on b"
    assert _tomb(b, "vertex", "m4") is None
