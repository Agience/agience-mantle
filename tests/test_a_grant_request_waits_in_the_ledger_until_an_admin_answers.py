"""A grant or revoke request through the API waits, `requested`, until an admin of the resource
answers it, and the ledger holds each step: the request, then the grant applied on approval, or
the request dropped on refusal. A request confers nothing while it waits.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.db import reach_journal
from mantle.entities.grant import Grant
from mantle.routers import grant_requests_router as R
from mantle.services import authority_ledger, grant_service
from mantle.services.acting_principal import ForwardedCredential, acting_as
from mantle.services.dependencies import AuthContext

from .test_reach_changes_go_to_origin import FakeOrigin

RESOURCE = "C1"


@pytest.fixture
def db(tmp_path):
    return la.LatticeDatabase(str(tmp_path / "r.db"), origin="r")


@pytest.fixture
def origin(db):
    # Alice administers the resource and Bob reads it, before the ledger is watched.
    la.create_grant(db, _grant("g-admin", "alice", ("read", "update", "share", "admin")))
    la.create_grant(db, _grant("g-bob", "bob", ("read",)))
    fake = FakeOrigin()
    reach_journal.install(authority_ledger.Submitter(fake, "record"))
    yield fake
    reach_journal.uninstall()


def _grant(gid, grantee, actions):
    return Grant(id=gid, resource_id=RESOURCE, grantee_type="user", grantee_id=grantee,
                 granted_by="alice", **{f"can_{a}": a in actions for a in ACTIONS})


def _auth(who):
    return AuthContext(principal_id=who, principal_type="user", user_id=who)


async def _as(who, call, *args, **kw):
    with acting_as(who, principal_type="user", source="request",
                   credential=ForwardedCredential(f"{who}-token")):
        return await call(*args, auth=_auth(who), **kw)


async def _file(db, who, **body):
    return await _as(who, R.file_request, R.GrantRequestBody(**body), store_db=db)


async def _approve(db, who, rid):
    return await _as(who, R.approve_request, rid, store_db=db)


async def _refuse(db, who, rid):
    return await _as(who, R.refuse_request, rid, store_db=db)


def _states(origin, grant_id):
    return [e["state"] for e in origin.entries if e.get("grant_id") == grant_id]


async def test_a_grant_request_is_pending_until_approved_then_applied(db, origin):
    asked = await _file(db, "bob", resource_id=RESOURCE, can_update=True, notes="to edit the plan")
    rid = asked["id"]
    assert asked["state"] == "requested"
    # Pending in the ledger, and it confers nothing.
    assert _states(origin, rid) == ["requested"]
    assert not grant_service.user_has_any_action(db, "bob", RESOURCE, "update")

    # Only an admin of the resource approves it.
    with pytest.raises(HTTPException) as no:
        await _approve(db, "bob", rid)
    assert no.value.status_code == 404

    made = await _approve(db, "alice", rid)
    assert made["state"] == "active" and made["granted_by"] == "alice"
    assert _states(origin, rid) == ["requested", "active"]
    assert grant_service.user_has_any_action(db, "bob", RESOURCE, "update")

    # Answered once.
    with pytest.raises(HTTPException) as again:
        await _refuse(db, "alice", rid)
    assert again.value.status_code == 409


async def test_a_refused_request_is_dropped_and_nothing_is_granted(db, origin):
    rid = (await _file(db, "bob", resource_id=RESOURCE, can_update=True))["id"]
    dropped = await _refuse(db, "alice", rid)
    assert dropped["state"] == "refused"
    assert _states(origin, rid) == ["requested", "refused"]
    assert not grant_service.user_has_any_action(db, "bob", RESOURCE, "update")
    with pytest.raises(HTTPException) as late:
        await _approve(db, "alice", rid)
    assert late.value.status_code == 409


async def test_the_one_who_asked_may_withdraw_it(db, origin):
    rid = (await _file(db, "bob", resource_id=RESOURCE, can_update=True))["id"]
    assert (await _refuse(db, "bob", rid))["state"] == "refused"
    assert _states(origin, rid) == ["requested", "refused"]


async def test_a_revoke_request_revokes_the_grant_only_on_approval(db, origin):
    asked = await _file(db, "bob", revokes="g-bob", notes="I left the project")
    rid = asked["id"]
    assert asked["state"] == "requested"
    assert _states(origin, rid) == ["requested"]
    assert _states(origin, "g-bob") == []                       # the grant is untouched
    assert grant_service.user_has_any_action(db, "bob", RESOURCE, "read")

    assert (await _approve(db, "alice", rid))["state"] == "applied"
    assert _states(origin, "g-bob") == ["revoked"]
    assert _states(origin, rid) == ["requested", "applied"]
    assert not grant_service.user_has_any_action(db, "bob", RESOURCE, "read")


async def test_a_refused_revoke_request_leaves_the_grant(db, origin):
    rid = (await _file(db, "bob", revokes="g-bob"))["id"]
    await _refuse(db, "alice", rid)
    assert _states(origin, "g-bob") == []
    assert _states(origin, rid) == ["requested", "refused"]
    assert grant_service.user_has_any_action(db, "bob", RESOURCE, "read")


async def test_one_who_holds_nothing_there_cannot_ask(db, origin):
    with pytest.raises(HTTPException) as no:
        await _file(db, "carol", resource_id=RESOURCE, can_read=True)
    assert no.value.status_code == 403
    with pytest.raises(HTTPException) as hidden:
        await _file(db, "carol", revokes="g-bob")
    assert hidden.value.status_code == 404
    assert origin.entries == []


async def test_an_approval_gives_no_more_than_the_approver_holds(db, origin):
    rid = (await _file(db, "bob", resource_id=RESOURCE, can_update=True, can_delete=True))["id"]
    made = await _approve(db, "alice", rid)
    assert made["can_update"] is True and made["can_delete"] is False
