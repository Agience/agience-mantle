"""The grant request routes over HTTP, through the app: a person who holds something on a resource
asks (`POST /grants/requests`), an admin of the resource approves one request
(`POST /grants/requests/{id}/approve`) and refuses another (`POST /grants/requests/{id}/refuse`),
and a stranger is refused at each. The ledger holds each step, as the service test shows.
"""
from __future__ import annotations

import pytest

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.db import reach_journal
from mantle.entities.grant import Grant
from mantle.main import app
from mantle.services import authority_ledger, grant_service
from mantle.services.acting_principal import ForwardedCredential, acting_as
from mantle.services.dependencies import AuthContext, get_auth, get_store_db

from .test_reach_changes_go_to_origin import FakeOrigin

RESOURCE = "C1"


def _grant(gid, grantee, actions):
    return Grant(id=gid, resource_id=RESOURCE, grantee_type="user", grantee_id=grantee,
                 granted_by="alice", **{f"can_{a}": a in actions for a in ACTIONS})


@pytest.fixture
def world(tmp_path):
    """Alice administers the resource and Bob reads it; Carol holds nothing there. `as_(who)` sets
    who the next request is made by."""
    db = la.LatticeDatabase(str(tmp_path / "r.db"), origin="r")
    la.create_grant(db, _grant("g-admin", "alice", ("read", "update", "share", "admin")))
    la.create_grant(db, _grant("g-bob", "bob", ("read",)))
    origin = FakeOrigin()
    reach_journal.install(authority_ledger.Submitter(origin, "record"))
    who = {"id": "bob"}

    async def _auth():
        with acting_as(who["id"], principal_type="user", source="request",
                       credential=ForwardedCredential(f"{who['id']}-token")):
            yield AuthContext(principal_id=who["id"], principal_type="user", user_id=who["id"])

    app.dependency_overrides[get_auth] = _auth
    app.dependency_overrides[get_store_db] = lambda: db

    def as_(person):
        who["id"] = person
    yield db, origin, as_
    reach_journal.uninstall()


def _states(origin, grant_id):
    return [e["state"] for e in origin.entries if e.get("grant_id") == grant_id]


async def test_a_request_is_asked_approved_and_refused_over_http(client, world):
    db, origin, as_ = world

    as_("bob")
    r = await client.post("/grants/requests", json={"resource_id": RESOURCE, "can_update": True,
                                                    "notes": "to edit the plan"})
    assert r.status_code == 201, r.text
    approved = r.json()["id"]
    assert r.json()["state"] == "requested"
    r = await client.post("/grants/requests", json={"resource_id": RESOURCE, "can_delete": True})
    assert r.status_code == 201, r.text
    refused = r.json()["id"]

    as_("alice")
    r = await client.post(f"/grants/requests/{approved}/approve")
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "active"
    assert _states(origin, approved) == ["requested", "active"]
    assert grant_service.user_has_any_action(db, "bob", RESOURCE, "update")

    r = await client.post(f"/grants/requests/{refused}/refuse")
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "refused"
    assert _states(origin, refused) == ["requested", "refused"]
    assert not grant_service.user_has_any_action(db, "bob", RESOURCE, "delete")

    r = await client.post(f"/grants/requests/{approved}/approve")
    assert r.status_code == 409, "a request is answered once"


async def test_a_stranger_is_refused_at_each_route(client, world):
    db, origin, as_ = world

    as_("carol")
    r = await client.post("/grants/requests", json={"resource_id": RESOURCE, "can_read": True})
    assert r.status_code == 403, r.text

    as_("bob")
    rid = (await client.post("/grants/requests", json={"resource_id": RESOURCE,
                                                       "can_update": True})).json()["id"]
    as_("carol")
    assert (await client.post(f"/grants/requests/{rid}/approve")).status_code == 404
    assert (await client.post(f"/grants/requests/{rid}/refuse")).status_code == 404
    assert _states(origin, rid) == ["requested"]
    assert not grant_service.user_has_any_action(db, "bob", RESOURCE, "update")


async def test_an_admin_lists_the_requests_they_may_answer_with_the_entry_to_prove(client, world):
    db, origin, as_ = world

    as_("bob")
    rid = (await client.post("/grants/requests", json={"resource_id": RESOURCE, "can_update": True,
                                                       "notes": "to edit the plan"})).json()["id"]
    r = await client.get("/grants/requests")
    assert r.status_code == 200, r.text
    assert r.json()["items"] == [], "one who administers nothing there answers nothing"

    as_("carol")
    assert (await client.get("/grants/requests")).json()["items"] == []

    as_("alice")
    items = (await client.get("/grants/requests")).json()["items"]
    assert [i["id"] for i in items] == [rid]
    assert items[0]["notes"] == "to edit the plan"
    assert items[0]["entry"] == {
        "kind": "grant", "grant_id": rid, "grantee_id": "bob", "grantee_type": "user",
        "resource_id": RESOURCE, "actions": ["update"], "effect": "allow", "state": "active",
        "expires_at": None, "target": None, "max_claims": None}

    await client.post(f"/grants/requests/{rid}/approve")
    assert (await client.get("/grants/requests")).json()["items"] == [], "an answered one is gone"
