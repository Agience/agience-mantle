"""A collection a node keeps local never leaves it (B-9120).

Home keeps Ember's curriculum as its ontology and must not peer it to prod. A row of a local collection, and an edge
that touches one, sits at `seq.LOCAL_LEAF`: in no leaf digest, no leaf listing (so no leaf object and no resolve
answer), while a public row beside it replicates as before. Proved by comparing digests with a store that holds only
the public rows, for rows written after the collection is marked and for rows a store held already (`keep_local`, the
release step for home)."""
from __future__ import annotations

import os
import tempfile

from mantle.db import open_lattice
from mantle.db import seq as _seq

LOCAL = "stage.0.lexicon"


def _store(tag):
    return open_lattice(os.path.join(tempfile.mkdtemp(prefix="local-%s-" % tag), "lattice.db"), origin="o-1")


def _public(L):
    L.artifacts.put_artifact({"id": "p1", "content_type": "text/markdown", "content": "a note of mine"})
    L.artifacts.put_artifact({"id": "p2", "content_type": "text/markdown", "content": "another"})
    L.graph.add_edges([("p1", "p2", "related_to", {})])


def _curriculum(L):
    L.artifacts.put_artifact({"id": "w1", "content_type": "text/x-wordnet", "content": "dog",
                              "collection_id": LOCAL})
    L.artifacts.put_artifact({"id": "wiki-simple-1", "content_type": "text/markdown", "content": "Dogs are animals.",
                              "collections": ["stage.1.grammar", LOCAL]})
    L.graph.add_edges([("w1", "wiki-simple-1", "related_to", {}), ("p1", "w1", "cites", {})])


def _listed(L):
    ids = set()
    for leaf in range(L.artifacts.leaves):
        ids |= {d["id"] for d in L.artifacts.list_by_leaf(leaf)[0]}
    return ids


def _only_public():
    L = _store("public")
    _public(L)
    return L.artifacts.merkle_leaves()


def test_rows_written_into_a_local_collection_are_in_no_digest_and_no_leaf():
    L = _store("after")
    L.artifacts.keep_local([LOCAL])
    _public(L)
    _curriculum(L)
    assert L.artifacts.merkle_leaves() == _only_public(), "the tree is the public rows' tree"
    assert _listed(L) == {"p1", "p2"}, "no leaf lists a local row, so no leaf object or resolve carries it"
    L.artifacts.rebuild_merkle()
    assert L.artifacts.merkle_leaves() == _only_public(), "a rescan agrees with the incremental tree"
    assert L.artifacts.get_artifact("w1")["content"] == "dog", "the node still holds and reads it"


def test_a_store_that_holds_them_already_keeps_them_from_then_on():
    L = _store("before")
    _public(L)
    _curriculum(L)
    assert L.artifacts.merkle_leaves() != _only_public()
    assert L.artifacts.keep_local([LOCAL]) == 2
    assert L.artifacts.merkle_leaves() == _only_public()
    assert _listed(L) == {"p1", "p2"}
    assert L.artifacts.keep_local([LOCAL]) == 0, "run again, it moves nothing"


def _edge_leaves(L):
    with L.db.write() as cur:
        return sorted(int(r[0]) for r in cur.execute("SELECT _leaf FROM edge"))


def _agrees(L):
    """The incremental tree equals a rescan: no edge's hash is stranded in a leaf it left."""
    kept = L.artifacts.merkle_leaves()
    L.artifacts.rebuild_merkle()
    return kept == L.artifacts.merkle_leaves()


def test_a_row_that_moves_in_or_out_takes_its_edges_with_it():
    L = _store("edges")
    L.artifacts.keep_local([LOCAL])
    _public(L)
    L.artifacts.put_artifact({"id": "p3", "content_type": "text/markdown", "content": "a third"})
    L.graph.add_edges([("p1", "p3", "cites", {})])
    assert _seq.LOCAL_LEAF not in _edge_leaves(L)

    L.artifacts.put_artifact({"id": "p3", "content_type": "text/markdown", "content": "a third",
                              "collection_id": LOCAL})
    assert _edge_leaves(L).count(_seq.LOCAL_LEAF) == 1, "the edge to it went local with it"
    assert _agrees(L)

    L.artifacts.put_artifact({"id": "p3", "content_type": "text/markdown", "content": "a third",
                              "collection_id": "mine"})
    assert _seq.LOCAL_LEAF not in _edge_leaves(L), "back out, its edge replicates again"
    assert _agrees(L)


def test_a_row_moved_out_of_the_local_collection_replicates_again_and_the_local_set_is_this_node_s():
    L = _store("move")
    L.artifacts.keep_local([LOCAL])
    _public(L)
    L.artifacts.put_artifact({"id": "w1", "content_type": "text/x-wordnet", "content": "dog", "collection_id": LOCAL})
    L.artifacts.put_artifact({"id": "w1", "content_type": "text/x-wordnet", "content": "dog", "collection_id": "mine"})
    assert "w1" in _listed(L)
    with L.db.write() as cur:
        assert _seq.local_collections(cur) == frozenset({LOCAL})
    assert _seq.LOCAL_KEY not in {d.get("id") for d in L.artifacts.list_by_leaf(0)[0]}
