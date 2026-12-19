"""The tightest grant an outside reader can hold, such as an authority that must see pilot content,
is an ordinary read-only grant (B-9029): it names one principal and one collection, reaches nothing
else in the store, ends at its expiry and at its revoke on the next request, and lets its holder
neither write nor hand any of it on. Every read its holder makes of the collection's content leaves a
receipt its grantor lists: who read which artifact and when, with nothing of what was asked.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException

import asyncio

from mantle.db import access, lattice_api, read_receipts
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.routers import grants_router
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext, check_access

pytestmark = pytest.mark.usefixtures("content_keys")

OWNER, READER, STRANGER = "u-owner", "u-authority", "u-stranger"
SHARED, KEPT = "col-pilot", "col-private"
MEMO, DIARY = "memo-pilot", "diary-private"


@pytest.fixture
def store(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "tight.db"), origin="node-a")
    for col, art in ((SHARED, MEMO), (KEPT, DIARY)):
        lattice_api.create_artifact(db, Artifact(id=col, collection_id="", name=col, content="",
                                                 created_by=OWNER))
        lattice_api.create_artifact(db, Artifact(id=art, root_id=art, collection_id=col, name=art,
                                                 content="", created_by=OWNER, modified_by=OWNER))
        lattice_api.add_artifact_to_collection(db, col, art)
    return db


def _iso(delta: timedelta) -> str:
    return (datetime.now(timezone.utc) + delta).isoformat()


def _read_only(store, *, expires_at=None, gid="g-authority"):
    return lattice_api.create_grant(store, Grant(
        id=gid, resource_id=SHARED, grantee_type="user", grantee_id=READER, granted_by=OWNER,
        can_read=True, expires_at=expires_at, state="active"))


def _who(user):
    return AuthContext(principal_id=user, principal_type="user", user_id=user)


def _may(store, user, action, target=MEMO) -> bool:
    try:
        check_access(_who(user), target, action, store)
        return True
    except HTTPException:
        return False


def test_it_names_one_principal_and_one_collection_and_reaches_nothing_else(store):
    _read_only(store)
    assert _may(store, READER, "read")
    assert not _may(store, READER, "read", DIARY), "another collection in the same store"
    assert not _may(store, STRANGER, "read"), "another principal"
    assert SHARED in access.granted_resources(store, READER)
    assert KEPT not in access.granted_resources(store, READER)


def test_it_ends_at_its_expiry(store):
    lapsed = _read_only(store, expires_at=_iso(timedelta(hours=1)))
    assert _may(store, READER, "read")
    lapsed.expires_at = _iso(-timedelta(seconds=1))
    lattice_api.update_grant(store, lapsed)
    assert not _may(store, READER, "read"), "a read after its expiry is refused"


def test_a_revoke_ends_it_at_the_next_request(store):
    g = _read_only(store)
    assert _may(store, READER, "read")
    g.state = "revoked"
    lattice_api.update_grant(store, g)
    assert not _may(store, READER, "read")


def test_its_holder_can_neither_write_nor_hand_any_of_it_on(store):
    _read_only(store)
    for action in ("create", "update", "delete", "add", "share", "admin", "evict"):
        assert not _may(store, READER, action), action
        assert not _may(store, READER, action, SHARED), action
    with pytest.raises(HTTPException) as refused:
        grants_router._require_admin(_who(READER), SHARED, store)
    assert refused.value.status_code == 403, "issuing or widening a grant needs admin on it"


def _read_body(store, user, kind="user", artifact=MEMO):
    """One request in which `user` opens `artifact`'s body, and the receipts it wrote."""
    token, queue = read_receipts.begin()
    try:
        with acting_as(user, principal_type=kind):
            got = lattice_api.get_artifact(store, artifact)
    finally:
        read_receipts.end(token)
    read_receipts.write(queue, db=store)
    return got


def _receipts(store, user=OWNER):
    return asyncio.run(grants_router.receipt_list(store, _who(user), SHARED))


@pytest.fixture
def with_a_body(store):
    # The owner administers the collection, as its creator does on a real node (the grant its
    # create makes): `created_by` alone grants nothing.
    lattice_api.create_grant(store, Grant(
        id="g-owner", resource_id=SHARED, grantee_type="user", grantee_id=OWNER, granted_by=OWNER,
        can_read=True, can_update=True, can_admin=True, state="active"))
    with acting_as(OWNER, principal_type="user"):
        memo = lattice_api.get_artifact(store, MEMO)
        memo.content = "the pilot's plan"
        lattice_api.update_artifact(store, memo)
    return store


def test_each_read_through_it_leaves_a_receipt_its_grantor_lists(with_a_body):
    store = with_a_body
    _read_only(store)
    assert _read_body(store, READER).content == "the pilot's plan"
    _read_body(store, OWNER)                       # the owner's own read leaves none
    _read_body(store, "node", kind="service")      # nor does the node's own
    got = _receipts(store)
    assert [(r["artifact_id"], r["reader_id"], r["reader_type"]) for r in got] == [
        (MEMO, READER, "user")]
    assert set(got[0]) == {"id", "collection_id", "artifact_id", "reader_id", "reader_type", "at"}, \
        "who, what and when, and nothing of what was asked"


def test_a_read_outside_any_request_leaves_no_receipt(with_a_body):
    store = with_a_body
    _read_only(store)
    with acting_as(READER, principal_type="user"):
        lattice_api.get_artifact(store, MEMO)
    assert _receipts(store) == []


def test_only_an_admin_of_the_collection_lists_its_receipts(with_a_body):
    store = with_a_body
    _read_only(store)
    _read_body(store, READER)
    for user in (READER, STRANGER):
        with pytest.raises(HTTPException) as refused:
            _receipts(store, user)
        assert refused.value.status_code == 403, user
