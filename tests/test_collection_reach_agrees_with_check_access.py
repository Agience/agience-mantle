"""Which collections a principal reaches (`db.access`) is the light cone's answer, so it changes
exactly as `check_access` does.

A deny on a child collection takes the child out of `reachable_collections` as it makes
`check_access` refuse it, and a link that does not carry read never brings its collection in. The
same holds for a grant key, which carries its issuer's denies: the key reaches what its issuer
reaches through the key's grant, less what the issuer is denied.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from mantle.db import access
from mantle.db import lattice_api as la
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.services import grant_key_service
from mantle.services.dependencies import AuthContext, check_access

pytestmark = pytest.mark.usefixtures("content_keys")

COLLECTION = "application/vnd.agience.collection+json"
OWNER, READER = "u-owner", "u-reader"


def _collection(db, cid):
    la.create_artifact(db, Artifact(id=cid, root_id=cid, collection_id="", name=cid,
                                    content_type=COLLECTION, content="",
                                    created_by=OWNER, modified_by=OWNER))


def _grant(db, resource_id, who=READER, *, effect=Grant.EFFECT_ALLOW, **flags):
    la.create_grant(db, Grant(resource_id=resource_id, grantee_type="user", grantee_id=who,
                              granted_by=OWNER, effect=effect,
                              **({"can_read": True} | flags)))


@pytest.fixture
def world(tmp_path):
    """`top` holds `child` by its creation edge and links `linked` with an edge that conducts
    update only; READER holds read on `top`."""
    db = la.LatticeDatabase(str(tmp_path / "reach.db"), origin="node-reach")
    for cid in ("top", "child", "linked", "elsewhere"):
        _collection(db, cid)
    la.add_artifact_to_collection(db, "top", "child", origin=True, propagate=None)
    la.add_artifact_to_collection(db, "top", "linked", origin=False, propagate=["update"])
    _grant(db, "top")
    return db


def _user(who):
    return AuthContext(principal_id=who, principal_type="user", user_id=who)


def _key(db, root):
    return AuthContext(principal_id=root.id, principal_type="grant_key", user_id=None,
                       grants=grant_key_service.resolve(db, root), grant_key_id=root.id,
                       bearer_grant=root)


def _reads(auth, rid, db) -> bool:
    try:
        check_access(auth, rid, "read", db)
        return True
    except HTTPException as exc:
        assert exc.status_code in (403, 404)
        return False


def _agree(db, auth, principal, principal_type="user"):
    """The collections `reachable_collections` names, checked one by one against `check_access`."""
    reached = access.reachable_collections(db, principal, principal_type=principal_type)
    for cid in ("top", "child", "linked", "elsewhere"):
        assert (cid in reached) == _reads(auth, cid, db), (cid, reached)
    return reached


def test_a_grant_reaches_its_collection_and_the_child_it_created(world):
    assert _agree(world, _user(READER), READER) == {"top", "child"}


def test_a_link_that_does_not_carry_read_brings_nothing_in(world):
    assert "linked" not in _agree(world, _user(READER), READER)
    _grant(world, "top", can_update=True)
    assert "linked" not in access.reachable_collections(world, READER), (
        "an update link brought a collection into the read cone")


def test_a_deny_on_the_child_takes_it_out_as_check_access_refuses_it(world):
    _grant(world, "child", effect=Grant.EFFECT_DENY)
    assert _agree(world, _user(READER), READER) == {"top"}
    assert access.granted_resources(world, READER) == ["top"]


def test_a_deny_on_the_granted_collection_takes_everything_out(world):
    _grant(world, "top", effect=Grant.EFFECT_DENY)
    assert _agree(world, _user(READER), READER) == set()
    assert access.granted_resources(world, READER) == []


def test_a_grant_key_carries_its_issuer_s_deny_on_the_child(world):
    root, _raw = grant_key_service.mint(world, user_id=READER, name="agent", resource_id="top",
                                        flags={"can_read": True})
    assert _agree(world, _key(world, root), root.id, "grant_key") == {"top", "child"}
    _grant(world, "child", effect=Grant.EFFECT_DENY)
    assert _agree(world, _key(world, root), root.id, "grant_key") == {"top"}, (
        "a key reached a collection its issuer is denied")


def test_invoke_is_the_cone_s_too(world):
    """`may_invoke` asks the invoke cone: a read grant fires nothing, an invoke grant on `top`
    reaches the child it created, and a deny below takes the child out."""
    assert not access.may_invoke(world, "top", READER)
    _grant(world, "top", can_read=False, can_invoke=True)
    assert access.may_invoke(world, "top", READER) and access.may_invoke(world, "child", READER)
    assert not access.may_invoke(world, "linked", READER)
    _grant(world, "child", effect=Grant.EFFECT_DENY, can_read=False, can_invoke=True)
    assert not access.may_invoke(world, "child", READER)
    assert access.invokable_resources(world, READER) == {"top"}
    assert access.DischargeAuthority(world).may_discharge(READER, "top")
