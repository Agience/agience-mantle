"""No entry outside the caller's light cone is ever scored (B-1085).

A seeded world: two owners, four collections, each artifact two chunks, all in one anchor cell
per collection. The caller holds an artifact-level grant on one artifact of col-A (its cell also
holds three artifacts it was not granted) and a collection-level grant on col-C. A spy on the rows
the scorer admits records every chunk that reaches the cosine, and a spy on the cell loads records
every cell decrypted. Over twenty query vectors, the scorer sees exactly the cone's chunks, and no
cell outside the cone's collections is opened.
"""
from __future__ import annotations

import numpy as np
import pytest

from mantle.search.mantle import MantleIndexer, MantleQueryEngine
from mantle.search.mantle.stores import InMemoryCellStore
from .helpers import make_oracle, req, self_request

DIM = 16
WORLD = {
    ("o-1", "col-A"): ["a1", "a2", "a3", "a4"],
    ("o-1", "col-B"): ["b1", "b2", "b3"],
    ("o-2", "col-C"): ["c1", "c2", "c3"],
    ("o-2", "col-D"): ["d1", "d2", "d3"],
}
CHUNKS = 2
#: The cone as the light-cone resolver returns it: an artifact grant is that artifact; a
#: collection grant is the collection and every artifact filed under it.
CONE = {"a1", "col-C", "c1", "c2", "c3"}
CONTEXTS = [("o-1", "col-A"), ("o-2", "col-C")]


@pytest.fixture(autouse=True)
def _one_anchor():
    from mantle.search.anchors import store
    from mantle.search.anchors.anchorset import AnchorSet
    from mantle.search.anchors.repo import InMemoryAnchorRepo

    store.set_anchor_repo(InMemoryAnchorRepo())
    aset = AnchorSet("hf:test@1.0", DIM)
    aset.add_text("anchor-0", np.ones(DIM, dtype=np.float32))
    store.save_live_anchorset(aset)
    yield
    store.set_anchor_repo(None)


def _vec(seed):
    return np.random.default_rng(seed).standard_normal(DIM).tolist()


@pytest.fixture
def engine(monkeypatch):
    oracle, cells = make_oracle(), InMemoryCellStore()
    indexer = MantleIndexer(oracle, cells)
    seed = 100
    for (owner, col), arts in WORLD.items():
        for art in arts:
            chunks = []
            for c in range(CHUNKS):
                seed += 1
                chunks.append({"artifact_id": art, "chunk_id": c, "embedding": _vec(seed)})
            indexer.index_artifact(owner, col, chunks, self_request(owner, "update"))
    eng = MantleQueryEngine(oracle, cells)
    eng.scored, eng.opened = set(), set()
    admit, load = MantleQueryEngine._admit, eng._load_cell

    def spy_admit(chunks, dim, authorized):
        ids, vecs = admit(chunks, dim, authorized)
        eng.scored.update(ids)
        return ids, vecs

    def spy_load(principal_id, collection_id, cluster_id, request):
        eng.opened.add((principal_id, collection_id))
        return load(principal_id, collection_id, cluster_id, request)

    monkeypatch.setattr(eng, "_admit", spy_admit)
    monkeypatch.setattr(eng, "_load_cell", spy_load)
    return eng


def test_the_scorer_sees_exactly_the_cone_s_chunks_and_no_cell_outside_it_is_opened(engine):
    for q in range(20):
        hits = engine.search(_vec(q), CONTEXTS, req(), authorized_artifacts=CONE)
        assert {h.artifact_id for h in hits} <= CONE
    assert engine.scored == {(a, c) for a in ("a1", "c1", "c2", "c3") for c in range(CHUNKS)}
    assert engine.opened == set(CONTEXTS)


def test_an_artifact_grant_never_scores_its_cell_mates(engine):
    """a2..a4 decrypt with a1, because a cell is the unit of encryption; none is scored."""
    engine.search(_vec(0), [("o-1", "col-A")], req(), authorized_artifacts={"a1"})
    assert {a for a, _ in engine.scored} == {"a1"}


def test_a_collection_grant_scores_its_whole_collection_and_nothing_beside_it(engine):
    engine.search(_vec(0), [("o-2", "col-C")], req(), authorized_artifacts={"col-C", "c1", "c2", "c3"})
    assert {a for a, _ in engine.scored} == {"c1", "c2", "c3"}
    assert engine.opened == {("o-2", "col-C")}


def test_an_empty_cone_scores_nothing_and_opens_nothing(engine):
    assert engine.search(_vec(0), CONTEXTS, req(), authorized_artifacts=set()) == []
    assert (engine.scored, engine.opened) == (set(), set())
