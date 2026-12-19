"""Mesh peers acknowledge what they have reconciled, in their tree summary
(Pharos design/local-first-shard.md).

A node's summary carries ``pub_seq``, its store's seq when it read its tree, and ``acked``, the
``pub_seq`` of each peer's summary whose differing leaves it applied in full. A delete's tombstone
on one node is acknowledged by its peer only once the peer has applied that node's leaves, so
compaction can read when every peer has seen a delete. A peer whose acknowledgement is below a
node's tombstone floor may still hold a row a compacted tombstone deleted, so the node refuses its
rows and says the peer must rejoin empty.
"""
from __future__ import annotations

import json

from mantle.mesh import sync

from .test_a_peer_applies_a_tombstone_it_reads_over_the_mesh import (  # noqa: F401
    COL, _note, _test_keys, _tomb, nodes)


def _summary(store, name, monkeypatch):
    monkeypatch.setenv("EMBER_NODE_ID", name)
    s3 = sync._mesh_s3(store)
    return json.loads(s3.get("%s%s.json" % (sync._MESH_MERKLE_PREFIX, name)).decode("utf-8"))


def _round(store, name, monkeypatch, **kw):
    monkeypatch.setenv("EMBER_NODE_ID", name)
    return sync.reconcile_via_s3(store, **kw)


def test_a_peer_acknowledges_a_delete_only_once_it_has_applied_the_deleting_node_s_leaf(
        nodes, monkeypatch):  # noqa: F811
    a, b, rounds = nodes
    a.artifacts.put_artifact({"id": "col-1", "content_type": COL, "state": "live",
                              "created_by": "alice"})
    _note(a, "m1", "first")
    rounds()
    a.artifacts.delete_artifact("m1")
    deleted_at = _tomb(a, "vertex", "m1")
    _round(a, "node-a", monkeypatch)                     # a publishes the delete
    assert _summary(a, "node-a", monkeypatch)["pub_seq"] >= deleted_at[1]
    _round(b, "node-b", monkeypatch, max_leaves=0)       # b publishes, and reads none of a's leaves
    assert _summary(b, "node-b", monkeypatch)["acked"].get("node-a", 0) < deleted_at[1]

    _round(b, "node-b", monkeypatch)                     # b applies a's leaf
    _round(b, "node-b", monkeypatch, max_leaves=0)       # and publishes what it acknowledged
    assert b.artifacts.get_artifact("m1") is None
    assert _summary(b, "node-b", monkeypatch)["acked"]["node-a"] >= deleted_at[1]
    monkeypatch.setenv("EMBER_NODE_ID", "node-a")
    assert sync.mesh_acknowledgements(a)["node-b"] >= deleted_at[1]


def test_a_peer_acknowledged_below_the_tombstone_floor_has_its_rows_refused(nodes, monkeypatch):  # noqa: F811
    a, b, rounds = nodes
    a.artifacts.put_artifact({"id": "col-1", "content_type": COL, "state": "live",
                              "created_by": "alice"})
    rounds()
    _note(b, "m9", "written on b")
    _round(b, "node-b", monkeypatch, max_leaves=0)
    behind = _summary(b, "node-b", monkeypatch)["acked"].get("node-a", 0)
    sync.set_tombstone_floor(a, behind + 1000)

    out = _round(a, "node-a", monkeypatch)
    assert a.artifacts.get_artifact("m9") is None, "b's rows are refused"
    assert "must rejoin empty" in out["peers"]["node-b"]["refused"]
