"""A search's key checks read the store in a few batched statements, whatever the number of
collections the reader reaches, and decide exactly as before.

A search opens the key of every collection the reader reaches, and each open is checked against
the reader's grants on that collection's chain. Asked one collection at a time, the check read a
grant, a doc, an edge set, a key row and a seal row per collection, and derived and verified the
collection's Add seal: for a reader of thousands of collections, a first search spent its whole
budget there. The reads now come from one prefetch per search, and a search key's open does not
check the Add seal, which only a writer's drop needs. Every grant, deny and revocation still
decides each key as it did.
"""
from __future__ import annotations

import uuid

import pytest

from mantle.attenuation import ACTIONS
from mantle.db import backend
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.search.mantle import oracle as O
from mantle.search.mantle.oracle import (GrantDenied, KeyPurpose, KeyRequest,
                                         LatticeMasterKeyStore, LightConeGrantVerifier,
                                         OracleService, one_read)
from mantle.services.acting_principal import acting_as

from .test_a_split_master_key_needs_two_custodians import _FakeKek

OWNER, READER = "user-owner", "user-reader"
N = 40


def _grant(resource_id, effect="allow"):
    return la._to_grant_doc(Grant(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user", grantee_id=READER,
        granted_by=OWNER, effect=effect, state=Grant.STATE_ACTIVE,
        **{f"can_{a}": a == "read" for a in ACTIONS}))


@pytest.fixture
def world(tmp_path):
    db = la.LatticeDatabase(str(tmp_path / "live.db"), origin="batched-key-checks")
    kek = _FakeKek()
    ids = [str(uuid.uuid4()) for _ in range(N)]
    denied, ungranted = ids[1], ids[2]
    db.artifacts.put_many([{"id": c, "root_id": c, "created_by": OWNER, "state": "live",
                            "content_type": "application/vnd.agience.workspace+json",
                            "context": "{}"} for c in ids])
    db.artifacts.put_many([_grant(c) for c in ids if c != ungranted] + [_grant(denied, "deny")])
    mint = OracleService(LatticeMasterKeyStore(kek, lambda: db),
                         grant_verifier=LightConeGrantVerifier(db, ttl_s=0))
    with acting_as(OWNER, principal_type="user"):
        for c in ids:
            mint.get_or_create_collection_key(OWNER, c, KeyRequest(
                requester_id=OWNER, purpose=KeyPurpose.SELF, requester_type="user",
                action="update", may_create=True, creator_id=OWNER))
    oracle = OracleService(LatticeMasterKeyStore(kek, lambda: db),
                           grant_verifier=LightConeGrantVerifier(db, ttl_s=0))
    return db, oracle, ids, denied, ungranted


def _request():
    return KeyRequest(requester_id=READER, purpose=KeyPurpose.GRANT, requester_type="user",
                      action="read")


def _open_all(oracle, ids, *, prefetch=True):
    keys, refused = {}, set()
    with acting_as(READER, principal_type="user"), one_read():
        if prefetch:
            oracle.prefetch(READER, "user", ids)
        for c in ids:
            try:
                keys[c] = oracle.derive_sse_key(OWNER, _request(), collection_id=c)
            except GrantDenied:
                refused.add(c)
    return keys, refused


def _counting(monkeypatch, db, oracle):
    reads = {"grant": 0, "doc": 0, "edges": 0, "seal_check": 0}

    def wrap(obj, name, what):
        real = getattr(obj, name)

        def counted(*a, **k):
            reads[what] += 1
            return real(*a, **k)
        monkeypatch.setattr(obj, name, counted)

    wrap(backend, "get_active_grants_for_principal_resource", "grant")
    wrap(db.artifacts, "get_artifact", "doc")
    wrap(db.graph, "edges_of", "edges")
    wrap(oracle, "_check_drop_key", "seal_check")
    return reads


def test_a_search_opens_every_collection_with_no_read_per_collection(world, monkeypatch):
    db, oracle, ids, denied, ungranted = world
    reads = _counting(monkeypatch, db, oracle)
    keys, refused = _open_all(oracle, ids)
    assert refused == {denied, ungranted}
    assert set(keys) == set(ids) - refused
    assert reads == {"grant": 0, "doc": 0, "edges": 0, "seal_check": 0}, reads


def test_the_keys_and_the_refusals_are_the_ones_the_unbatched_checks_give(world):
    db, oracle, ids, denied, ungranted = world
    batched = _open_all(oracle, ids)
    O._ONE_READ.set(None)
    one_by_one = _open_all(oracle, ids, prefetch=False)
    assert batched == one_by_one


def test_a_grant_revoked_before_the_search_refuses_its_key(world):
    db, oracle, ids, denied, ungranted = world
    gone = ids[3]
    for doc in la._grant_docs_by(db, "resource_id", gone):
        if doc.get("grantee_id") == READER:
            doc["state"] = "revoked"
            db.artifacts.put_artifact(doc)
    keys, refused = _open_all(oracle, ids)
    assert gone in refused and gone not in keys


def test_a_prefetched_row_is_read_once_so_a_later_read_sees_the_store(world):
    db, oracle, ids, denied, ungranted = world
    row = LatticeMasterKeyStore._id(O.collection_key_id(ids[0]))
    with one_read():
        O._prefetch_docs(db, [row, "absent-row"])
        assert O._scoped_doc(db, "absent-row") is None
        db.artifacts.put_artifact({"id": "absent-row", "content_type": "x"})
        assert O._scoped_doc(db, "absent-row") is not None
        assert O._scoped_doc(db, row) is not None


def test_a_key_minted_by_the_search_path_still_writes_its_first_seal(world, monkeypatch):
    db, oracle, ids, denied, ungranted = world
    fresh = str(uuid.uuid4())
    db.artifacts.put_artifact({"id": fresh, "root_id": fresh, "created_by": OWNER,
                               "state": "live", "context": "{}",
                               "content_type": "application/vnd.agience.workspace+json"})
    reads = _counting(monkeypatch, db, oracle)
    with acting_as(OWNER, principal_type="user"):
        oracle.derive_sse_key(OWNER, KeyRequest(
            requester_id=OWNER, purpose=KeyPurpose.SELF, requester_type="user", action="update",
            may_create=True, creator_id=OWNER), collection_id=fresh)
    assert reads["seal_check"] == 1
    assert oracle._seal_row(fresh)
