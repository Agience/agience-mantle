"""A node serves one AnchorSet per embedding space, side by side.

A client re-embeds with no downtime: it loads the new space's set beside the old one, writes each
artifact's vector in the new space while the old vectors keep serving, moves the default, and
drops the old space. A query is routed by the set of the space it names, so it opens that space's
cells only, and a vector in one space never scores against a vector in another. Replacing an
artifact's vector in one space leaves its vector in the other; an erase strips every space.

The cells, the oracle and both indexes are the production ones; the anchor repo is in memory.
"""
from __future__ import annotations

import numpy as np
import pytest
from cryptography.fernet import Fernet

from mantle.api.vectors import VectorIngressError, project_to_anchor_space, validate_vector
from mantle.search.anchors import store
from mantle.search.anchors.anchorset import AnchorSet
from mantle.search.anchors.repo import InMemoryAnchorRepo
from mantle.search.mantle import MantleIndexer, MantleQueryEngine, OracleService
from mantle.search.mantle.oracle import FernetMasterKeyStore, KeyPurpose, KeyRequest
from mantle.search.mantle.stores import InMemoryCellStore

from .test_lexical_narrows_semantic_ranks import (
    ALICE, CELL_PRINCIPAL, COLLECTION, _act, _AliceHoldsTheCollectionKey, _write_request,
)

OLD, NEW = "hf:old-model@1", "hf:new-model@2"
OLD_DIM, NEW_DIM = 16, 8


def _set(model, dim, n=3, seed=1):
    rng = np.random.default_rng(seed)
    s = AnchorSet(model, dim)
    for i in range(n):
        s.add_text(f"{model}-a{i}", rng.standard_normal(dim))
    return s


def _vec(dim, seed):
    return np.random.default_rng(seed).standard_normal(dim).tolist()


@pytest.fixture(autouse=True)
def two_spaces(monkeypatch):
    monkeypatch.delenv(store.DEFAULT_SPACE_ENV, raising=False)
    monkeypatch.delenv(store.MAX_SPACES_ENV, raising=False)
    monkeypatch.setattr(store, "indexed_geometry", lambda *_: None)
    store.set_anchor_repo(InMemoryAnchorRepo())
    store.save_live_anchorset(_set(OLD, OLD_DIM))
    store.save_live_anchorset(_set(NEW, NEW_DIM, seed=2))
    yield
    store.set_anchor_repo(None)


@pytest.fixture
def cells():
    oracle = OracleService(FernetMasterKeyStore(Fernet(Fernet.generate_key())),
                           grant_verifier=_AliceHoldsTheCollectionKey())
    cells = InMemoryCellStore()
    # A fresh engine per read: an engine holds decrypted cells for its TTL.
    return MantleIndexer(oracle, cells), lambda: MantleQueryEngine(oracle, cells)


def _index(indexer, artifact_id, vector, space):
    indexer.index_artifact(CELL_PRINCIPAL, COLLECTION,
                           [{"artifact_id": artifact_id, "chunk_id": 0, "embedding": vector,
                             "text": artifact_id, "model_id": space}],
                           _write_request(), space_id=space)


def _found(engine, vector, space):
    _act(ALICE)
    request = KeyRequest(requester_id=ALICE, purpose=KeyPurpose.GRANT, requester_type="user",
                         action="read")
    hits = engine().search(vector, [(CELL_PRINCIPAL, COLLECTION)], request, space_id=space)
    return {h.artifact_id for h in hits}


def test_both_spaces_are_served_and_the_first_is_the_default(monkeypatch):
    assert store.live_spaces() == [OLD, NEW]
    assert store.default_space() == OLD
    assert store.require_live_anchorset(NEW).dim == NEW_DIM
    assert store.require_live_anchorset().model_id == OLD
    monkeypatch.setenv(store.DEFAULT_SPACE_ENV, NEW)
    assert store.default_space() == NEW and store.live_spaces() == [NEW, OLD]


def test_a_third_space_is_refused_past_the_limit(monkeypatch):
    with pytest.raises(store.TooManySpaces, match="MANTLE_MAX_SPACES"):
        store.save_live_anchorset(_set("hf:third@1", 4, seed=3))
    monkeypatch.setenv(store.MAX_SPACES_ENV, "3")
    store.save_live_anchorset(_set("hf:third@1", 4, seed=3))
    assert len(store.live_spaces()) == 3


def test_a_query_reads_only_its_own_spaces_cells(cells):
    indexer, engine = cells
    a_old, a_new = _vec(OLD_DIM, 10), _vec(NEW_DIM, 11)
    _index(indexer, "in-old", a_old, OLD)
    _index(indexer, "in-new", a_new, NEW)
    assert _found(engine, a_old, OLD) == {"in-old"}
    assert _found(engine, a_new, NEW) == {"in-new"}
    with pytest.raises(store.SpaceNotServed, match="serves"):
        _found(engine, a_new, "hf:never-loaded@0")


def test_a_reembed_keeps_the_old_vector_until_the_old_space_is_dropped(cells, monkeypatch):
    indexer, engine = cells
    v_old, v_new = _vec(OLD_DIM, 20), _vec(NEW_DIM, 21)
    _index(indexer, "doc", v_old, OLD)
    _index(indexer, "doc", v_new, NEW)
    assert _found(engine, v_old, OLD) == {"doc"} and _found(engine, v_new, NEW) == {"doc"}

    # The new space's vector is replaced: only that space's cells lose the old record.
    new_clusters = {a.anchor_id for a in store.require_live_anchorset(NEW).anchors}
    indexer.remove_artifact(CELL_PRINCIPAL, COLLECTION, "doc", _write_request(),
                            clusters=new_clusters)
    assert _found(engine, v_old, OLD) == {"doc"}, "the old space still serves"
    assert _found(engine, v_new, NEW) == set()

    # Cut over, then drop the old space. The default cannot be dropped.
    with pytest.raises(ValueError, match="default space"):
        store.drop_space(OLD)
    monkeypatch.setenv(store.DEFAULT_SPACE_ENV, NEW)
    store.drop_space(OLD)
    assert store.live_spaces() == [NEW]
    with pytest.raises(store.SpaceNotServed):
        store.require_live_anchorset(OLD)


def test_an_erase_strips_the_artifact_from_every_space(cells):
    indexer, engine = cells
    v_old, v_new = _vec(OLD_DIM, 30), _vec(NEW_DIM, 31)
    _index(indexer, "gone", v_old, OLD)
    _index(indexer, "gone", v_new, NEW)
    assert indexer.remove_artifact(CELL_PRINCIPAL, COLLECTION, "gone", _write_request()) == 2
    assert _found(engine, v_old, OLD) == set() and _found(engine, v_new, NEW) == set()


def test_a_query_vector_is_placed_in_the_space_it_names():
    assert project_to_anchor_space(validate_vector(_vec(NEW_DIM, 1), NEW)) == _vec(NEW_DIM, 1)
    assert project_to_anchor_space(validate_vector(_vec(OLD_DIM, 1), OLD)) == _vec(OLD_DIM, 1)
    with pytest.raises(VectorIngressError, match="width|dimension"):
        validate_vector(_vec(OLD_DIM, 1), NEW)
    with pytest.raises(VectorIngressError) as e:
        project_to_anchor_space(validate_vector(_vec(4, 1), "hf:never-loaded@0"))
    assert OLD in str(e.value) and NEW in str(e.value), "the refusal names every served space"
