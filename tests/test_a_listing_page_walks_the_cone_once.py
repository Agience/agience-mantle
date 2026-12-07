"""A listing page opens its members' bodies with one walk of the caller's cone, not one per member.

Each member's body asks the oracle for its collection's key, and each ask authorizes the caller
against the collection and the member (`LightConeGrantVerifier.authorized`). A member page holds
members of one collection, so inside one `one_read()` scope the collection's answer is worked out
once and every later member is answered from it. Without that, each member walked the caller's
cone again, and on a store with tens of thousands of grants one page held a request lane for
minutes.

The answers do not change: a member under a collection the caller cannot read is still opened by
a grant on the member alone, and refused without one.
"""
from __future__ import annotations

import pytest

from mantle.db import lattice_api as api
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant as GrantEntity
from mantle.search.mantle.oracle import LightConeGrantVerifier
from mantle.search.mantle.request_scope import one_read

pytestmark = pytest.mark.usefixtures("content_keys")

OWNER = "user-owner"
ALICE = "user-alice"
MEMBERS = 12


@pytest.fixture()
def db(tmp_path):
    store = api.open_database(str(tmp_path / "mantle-lattice.db"), origin="test-mantle")
    api.create_artifact(store, Artifact(id="col-0", name="col-0"))
    api.create_artifact(store, Artifact(id="col-1", name="col-1"))
    return store


def _grant(store, gid: str, resource: str, **kw) -> None:
    flags = {"can_read": True}
    flags.update(kw)
    api.create_grant(store, GrantEntity(
        id=gid, resource_id=resource, grantee_type=GrantEntity.GRANTEE_USER, grantee_id=ALICE,
        granted_by=OWNER, state=GrantEntity.STATE_ACTIVE, **flags))


def _counting(verifier) -> list:
    asked: list = []
    inner = verifier._resolve_visible

    def counted(requester_id, requester_type, wanted, action):
        asked.append(list(wanted))
        return inner(requester_id, requester_type, wanted, action)

    verifier._resolve_visible = counted
    return asked


def _ask(verifier, collection: str, member: str) -> bool:
    return verifier.authorized(requester_id=ALICE, requester_type="user", principal_id=OWNER,
                               collection_id=collection, action="read", artifact_id=member)


def test_a_page_of_one_collection_walks_the_cone_once(db):
    _grant(db, "g-0", "col-0")
    verifier = LightConeGrantVerifier(db)
    walks = _counting(verifier)
    with one_read():
        assert all(_ask(verifier, "col-0", f"m-{i}") for i in range(MEMBERS))
    assert walks == [["col-0"]], walks


def test_outside_a_scope_each_ask_walks(db):
    _grant(db, "g-0", "col-0")
    verifier = LightConeGrantVerifier(db)
    walks = _counting(verifier)
    for i in range(3):
        assert _ask(verifier, "col-0", f"m-{i}")
    assert len(walks) == 3


def test_a_member_granted_alone_still_opens_and_others_do_not(db):
    api.create_artifact(db, Artifact(id="m-granted", name="m-granted"))
    _grant(db, "g-m", "m-granted")
    verifier = LightConeGrantVerifier(db)
    with one_read():
        assert _ask(verifier, "col-1", "m-granted") is True
        assert _ask(verifier, "col-1", "m-other") is False
        assert _ask(verifier, "col-1", None) is False


def test_a_deny_on_the_collection_still_refuses_inside_a_scope(db):
    _grant(db, "g-0", "col-0")
    _grant(db, "g-deny", "col-0", effect="deny")
    verifier = LightConeGrantVerifier(db)
    with one_read():
        assert not any(_ask(verifier, "col-0", f"m-{i}") for i in range(3))
