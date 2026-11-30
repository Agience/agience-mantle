"""The light cone reads containment a frontier at a time: one batched edge read per BFS level,
not one per member. The cone it returns is the one the per-node walk returns, with the
propagate prune and the origin-only rule unchanged."""
from __future__ import annotations

import pytest

from mantle.db import lattice_api
from mantle.db.edge import LatticeGraphStore
from mantle.entities.artifact import Artifact

pytestmark = pytest.mark.usefixtures("content_keys")


def _art(db, aid, parent=""):
    lattice_api.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id=parent, name=aid,
                                             content="x", created_by="u-1", modified_by="u-1"))


def _tree(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "cone.db"), origin="node-a")
    for c in ("c-1", "c-2"):
        _art(db, c)
        for i in range(40):
            aid = "%s-%d" % (c, i)
            _art(db, aid, c)
            lattice_api.add_artifact_to_collection(db, c, aid, origin=True)
    _art(db, "sub")
    lattice_api.add_artifact_to_collection(db, "c-1", "sub", origin=True)
    for i in range(5):
        _art(db, "sub-%d" % i, "sub")
        lattice_api.add_artifact_to_collection(db, "sub", "sub-%d" % i, origin=True)
    _art(db, "masked")
    lattice_api.add_artifact_to_collection(db, "c-2", "masked", origin=True, propagate=["update"])
    _art(db, "masked-kid")
    lattice_api.add_artifact_to_collection(db, "masked", "masked-kid", origin=True)
    _art(db, "linked")
    lattice_api.add_artifact_to_collection(db, "c-1", "linked", origin=False)
    return db


def _per_node(db, monkeypatch, roots, action):
    monkeypatch.delattr(LatticeGraphStore, "edges_of_many")
    try:
        return lattice_api.list_origin_descendants(db, roots, action)
    finally:
        monkeypatch.undo()


def test_the_batched_cone_is_the_per_node_cone(tmp_path, monkeypatch):
    db = _tree(tmp_path)
    for action in ("read", "update"):
        batched = lattice_api.list_origin_descendants(db, ["c-1", "c-2"], action)
        assert batched == _per_node(db, monkeypatch, ["c-1", "c-2"], action)
    read = lattice_api.list_origin_descendants(db, ["c-1", "c-2"], "read")
    assert {"sub-0", "sub-4", "c-2-39"} <= read
    assert "masked" not in read and "masked-kid" not in read     # pruned for read
    assert "linked" not in read                                  # not an origin edge
    assert {"masked", "masked-kid"} <= lattice_api.list_origin_descendants(db, ["c-2"], "update")


def test_one_edge_read_per_level_not_per_member(tmp_path, monkeypatch):
    db = _tree(tmp_path)
    calls = {"one": 0, "many": 0}
    one, many = LatticeGraphStore.edges_of, LatticeGraphStore.edges_of_many

    def _one(self, *a, **k):
        calls["one"] += 1
        return one(self, *a, **k)

    def _many(self, *a, **k):
        calls["many"] += 1
        return many(self, *a, **k)

    monkeypatch.setattr(LatticeGraphStore, "edges_of", _one)
    monkeypatch.setattr(LatticeGraphStore, "edges_of_many", _many)
    lattice_api.list_origin_descendants(db, ["c-1", "c-2"], "read")
    assert calls["one"] == 0
    assert calls["many"] <= 4                                    # roots, members, sub's members, leaves


def test_edges_of_many_answers_what_edges_of_answers(tmp_path):
    db = _tree(tmp_path)
    ids = ["c-1", "c-2", "sub", "c-1-0", "nobody"]
    got = db.graph.edges_of_many(ids, label="contains", direction="out", chunk=2)
    for n in ids:
        assert got[n] == db.graph.edges_of(n, label="contains", direction="out")


def test_edges_of_many_refuses_a_clipped_node(tmp_path):
    from mantle.db.edge import EdgesTruncated

    db = _tree(tmp_path)
    with pytest.raises(EdgesTruncated):
        db.graph.edges_of_many(["sub", "c-1"], label="contains", direction="out", limit=5)
    assert len(db.graph.edges_of_many(["sub"], label="contains", limit=5)["sub"]) == 5
