"""An agent acting for a person needs the person's permission slip wherever its write widens what
someone can reach: a grant, a change to one, an invite's new link, a key or a key's member. The
route names the request by its operation, path and body; without a slip that permits it, the
request is put in the person's Inbox and the write is refused. The person's own session passes."""
from __future__ import annotations

import json

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from mantle.routers import grants_router
from mantle.services import agent_slip, dependencies
from mantle.services.dependencies import AuthContext

from .test_a_permission_slip_is_checked_offline_from_public_keys import passkey_sign
from .test_an_agents_share_needs_the_persons_slip import AGENT, PERSON, _asked, world  # noqa: F401


def _routes():
    return {(r.path, m): r for r in grants_router.router.routes for m in getattr(r, "methods", ())}


@pytest.mark.parametrize("path,method,op", [
    ("/grants/{grant_id}", "PATCH", "change grant"),
    ("/grants/{grant_id}/resend", "POST", "resend invite"),
    ("/grants/keys", "POST", "grant key"),
    ("/grants/keys/{key_id}/members", "POST", "grant key member"),
])
def test_each_route_that_widens_reach_asks_an_agent_for_the_slip(path, method, op):
    routes = _routes()
    route = routes.get((path, method)) or routes.get((path.removeprefix("/grants"), method))
    assert route is not None, (path, method)
    names = [getattr(d.call, "__qualname__", "") for d in route.dependant.dependencies]
    assert any("needed.<locals>.check" in n for n in names), (path, names)


def _app(db, auth):
    app = FastAPI()

    @app.patch("/grants/{grant_id}", dependencies=[Depends(agent_slip.needed("change grant", "grant_id"))])
    def change(grant_id: str):
        return {"changed": grant_id}
    app.dependency_overrides[dependencies.get_auth] = lambda: auth
    app.dependency_overrides[dependencies.get_store_db] = lambda: db
    return TestClient(app)


def test_an_agents_change_without_a_slip_is_refused_and_asked(world):  # noqa: F811
    db, _ = world
    agent = AuthContext(principal_id=PERSON, principal_type="user", user_id=PERSON, actor=AGENT)
    r = _app(db, agent).patch("/grants/g-1", json={"actions": ["read", "update"]})
    assert r.status_code == 403 and r.json()["detail"]["error"] == "slip_required"
    asked = _asked(db)
    assert len(asked) == 1 and asked[0]["on"] == "g-1"


def test_the_persons_own_change_needs_no_slip(world):  # noqa: F811
    db, _ = world
    me = AuthContext(principal_id=PERSON, principal_type="user", user_id=PERSON)
    assert _app(db, me).patch("/grants/g-1", json={"actions": ["read"]}).status_code == 200
    assert _asked(db) == []


def test_the_slip_the_person_signed_for_the_change_lets_it_through_once(world):  # noqa: F811
    db, passkey = world
    agent = AuthContext(principal_id=PERSON, principal_type="user", user_id=PERSON, actor=AGENT)
    client = _app(db, agent)
    assert client.patch("/grants/g-1", json={"actions": ["read", "update"]}).status_code == 403
    signed = json.dumps(passkey_sign(_asked(db)[0], passkey))
    ok = client.patch("/grants/g-1", json={"actions": ["read", "update"]}, headers={agent_slip.HEADER: signed})
    assert ok.status_code == 200
    again = client.patch("/grants/g-1", json={"actions": ["read", "update"]}, headers={agent_slip.HEADER: signed})
    assert again.status_code == 403
    other = client.patch("/grants/g-1", json={"actions": ["admin"]}, headers={agent_slip.HEADER: signed})
    assert other.status_code == 403
