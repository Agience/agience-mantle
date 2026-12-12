"""`system.seed_world` makes a prod-shaped world through the store's own write path: each owner's
collections in that owner's workspace, the account given read on every one, and in each an artifact
whose title carries the seed's term. A search for the term as the account narrows over every
collection, grouped under one key principal per owner, and finds every artifact. A second run on
the same store makes nothing. Small world, temporary store, fake KEK.
"""
from __future__ import annotations

import pytest

from mantle.db import lattice_api as la
from mantle.search.mantle import oracle as o
from mantle.services import content_crypto as cc
from mantle.services.acting_principal import acting_as

from .test_a_split_master_key_needs_two_custodians import _FakeKek

ACCOUNT = "reader-1"


@pytest.fixture
def node(tmp_path, monkeypatch):
    from mantle.search.ingest import pipeline_unified
    from mantle.search.mantle import wiring
    from mantle.search.mantle.principal import resolve_cell_principal
    from mantle.search.mantle.sse.indexer import SseIndexer
    from mantle.search.mantle.sse.posting import InMemoryPostingStore
    from mantle.services import workspace_service as ws

    db = la.LatticeDatabase(str(tmp_path / "w.db"), origin="w")
    oracle = o.OracleService(o.LatticeMasterKeyStore(_FakeKek(), lambda: db),
                             grant_verifier=o.LightConeGrantVerifier(db, ttl_s=0))
    monkeypatch.setattr(wiring, "_build_oracle", lambda: oracle)
    monkeypatch.setattr(ws, "_store_content_in_s3",
                        lambda artifact_id, content, context_str, **_: (
                            f"artifacts/{artifact_id}.content", content, None))
    postings = InMemoryPostingStore()

    def index(entity, collection_id, *, tenant_id=None, **_kw):
        req = o.KeyRequest(requester_id=tenant_id, purpose=o.KeyPurpose.GRANT, action="create")
        SseIndexer(oracle, postings).index_artifact(
            resolve_cell_principal(db, collection_id), collection_id, entity.root_id,
            {"title": entity.name}, req)

    monkeypatch.setattr(pipeline_unified, "enqueue_index_artifact", index)
    yield db, oracle, postings
    cc.wait_minted()


def _search(db, oracle, postings, term):
    from mantle.db.access import granted_resources
    from mantle.search.mantle.principal import resolve_cell_principals
    from mantle.search.mantle.sse.narrowing import TokenNarrower

    reached = granted_resources(db, ACCOUNT)
    principals = resolve_cell_principals(db, reached)
    pairs = [(principals[c], c) for c in reached]
    with acting_as(ACCOUNT, principal_type="user"):
        found = TokenNarrower(oracle, postings).lookup_for(term, o.KeyRequest(
            requester_id=ACCOUNT, purpose=o.KeyPurpose.GRANT, action="read"))(pairs)
    return reached, {p for p, _ in pairs}, set(found)


def test_the_account_searches_every_collection_of_the_world(node):
    from mantle.system.seed_world import seed_world

    db, oracle, postings = node
    counts = seed_world(db, ACCOUNT, owners=3, collections=7, term="glacier")
    assert counts == {"owners": 3, "collections": 7, "made": 7, "grants": 7, "artifacts": 7}

    reached, principals, found = _search(db, oracle, postings, "glacier")
    assert len(reached) == 7
    assert len(principals) == 3, "one key principal per owner, as on prod"
    assert len(found) == 7, "every collection's artifact is found"


def test_a_second_run_makes_nothing(node):
    from mantle.system.seed_world import seed_world

    db, _oracle, _postings = node
    seed_world(db, ACCOUNT, owners=3, collections=7)
    again = seed_world(db, ACCOUNT, owners=3, collections=7)
    assert again == {"owners": 3, "collections": 7, "made": 0, "grants": 0, "artifacts": 0}


def test_a_larger_world_adds_only_the_missing_collections(node):
    from mantle.system.seed_world import seed_world

    db, _oracle, _postings = node
    seed_world(db, ACCOUNT, owners=2, collections=4)
    grown = seed_world(db, ACCOUNT, owners=2, collections=6)
    assert grown == {"owners": 2, "collections": 6, "made": 2, "grants": 2, "artifacts": 2}
