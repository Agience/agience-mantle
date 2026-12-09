"""A collection key minted inside a write that rolls back is not kept in memory: its row went with
the write. A co-signed write runs its block twice, the first run rolled back, so the first content
written into a new collection is sealed in the run that commits, under the key that run stores,
and it opens once every cached key is gone."""
from __future__ import annotations

import pytest

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.search.mantle import oracle as o
from mantle.services import content_crypto as cc
from mantle.services.acting_principal import acting_as

from .test_a_split_master_key_needs_two_custodians import _FakeKek

OWNER = "W"


class _RolledBack(Exception):
    pass


@pytest.fixture
def node(tmp_path, monkeypatch):
    from mantle.search.mantle import wiring

    db = la.LatticeDatabase(str(tmp_path / "k.db"), origin="k")
    la.add_artifact_to_collection(db, OWNER, "C", origin=True)
    la.create_grant(db, Grant(id="g-w", resource_id="C", grantee_type="user", grantee_id=OWNER,
                              granted_by=OWNER, **{f"can_{a}": True for a in ACTIONS}))
    store = o.LatticeMasterKeyStore(_FakeKek(), lambda: db)
    oracle = o.OracleService(store, grant_verifier=o.LightConeGrantVerifier(db, ttl_s=0))
    monkeypatch.setattr(wiring, "_build_oracle", lambda: oracle)
    return db, oracle, store


def _seal(text):
    return cc.encrypt_content(OWNER, text.encode(), collection_id="C", creator_id=OWNER)


def test_the_first_note_in_a_new_collection_opens_after_a_rolled_back_first_run(node):
    db, oracle, store = node
    with acting_as(OWNER, principal_type="user"):
        with pytest.raises(_RolledBack):
            with db.artifacts.db.write():
                _seal("first note")                       # the co-signed block's first run
                raise _RolledBack
        assert store.get(o.collection_key_id("C")) is None
        with db.artifacts.db.write():
            blob = _seal("first note")                    # the run that commits
        oracle.forget_cache()
        assert cc.decrypt_content(OWNER, blob, collection_id="C") == b"first note"


def test_a_key_minted_in_a_write_that_commits_is_kept(node):
    db, oracle, store = node
    with acting_as(OWNER, principal_type="user"):
        with db.artifacts.db.write():
            _seal("note")
            assert oracle._cached(o.collection_key_id("C")) is None
        assert oracle._cached(o.collection_key_id("C")) == store.get(o.collection_key_id("C"))
