"""A share made on a node that does not sign grants is a request: pending there, and active on both
ends once the origin has signed it. A standalone node's share is active at once.

The origin and alice's home node share one spool plane, as in the upward-lane test; only the origin
holds the mesh authority key. Alice shares her collection with bob on the home node, through the
same route a share takes anywhere.
"""
from __future__ import annotations

import asyncio

import pytest

from mantle.db import access
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.mesh import home_lane

from .test_a_home_node_s_writes_reach_the_origin import (  # noqa: F401  (fixtures)
    _authority, _rounds, _seed, _test_keys, pair)

ADMIN = ("read", "create", "update", "share", "admin")


def _share(store, grantee="bob"):
    """Alice shares `col-a` with `grantee` for reading, through the grants route."""
    from mantle.routers import grants_router
    from mantle.services.acting_principal import acting_as
    from mantle.services.dependencies import AuthContext

    auth = AuthContext(principal_id="alice", principal_type="user", user_id="alice")
    body = grants_router.CreateGrantRequest(resource_id="col-a", grantee_type="user",
                                            grantee_id=grantee, can_read=True)
    with acting_as("alice", principal_type="user"):
        made = asyncio.run(grants_router.create_grant_endpoint(body=body, auth=auth, store_db=store))
    return made["id"]


def _state(store, gid):
    doc = store.artifacts.get_artifact(gid)
    return doc.get("state") if doc else None


def test_a_share_on_the_home_node_is_pending_there_until_the_origin_signs_it(pair) -> None:
    origin, home, act_as = pair
    _seed(origin, actions=ADMIN)
    _rounds(act_as, ("origin", origin), ("home-1", home))

    act_as("home-1")
    gid = _share(home)
    assert _state(home, gid) == Grant.STATE_PENDING
    assert not access.may(home, "col-a", "bob", "read"), "a pending share reached bob"

    _rounds(act_as, ("home-1", home), ("origin", origin))
    answer = home_lane._answer_id(gid)
    signed = origin.artifacts.get_artifact(answer)
    assert signed["state"] == Grant.STATE_ACTIVE and signed["answers"] == gid
    assert access.may(origin, "col-a", "bob", "read")

    _rounds(act_as, ("origin", origin), ("home-1", home))
    assert _state(home, answer) == Grant.STATE_ACTIVE, "the origin's signed grant did not arrive"
    assert _state(home, gid) == Grant.STATE_APPLIED
    assert access.may(home, "col-a", "bob", "read")

    # Settled: further rounds grant nothing again and refuse nothing.
    _rounds(act_as, ("home-1", home))
    act_as("origin")
    out = home_lane.pull_lanes(origin)["home-1"]
    assert out["granted"] == 0 and out["refused"] == 0


def test_a_request_the_owner_may_not_grant_stays_off_the_origin(pair) -> None:
    origin, home, act_as = pair
    _seed(origin)                                     # alice may read, create and update; no admin
    _rounds(act_as, ("origin", origin), ("home-1", home))
    act_as("home-1")
    g = Grant(id="g-asked", resource_id="col-a", grantee_type="user", grantee_id="bob",
              granted_by="alice", can_read=True, state=Grant.STATE_PENDING)
    la.create_grant(home, g)
    _rounds(act_as, ("home-1", home))
    act_as("origin")
    out = home_lane.pull_lanes(origin)["home-1"]
    assert out["granted"] == 0 and out["refused"] >= 1
    assert _state(origin, "g-asked") is None
    assert not access.may(origin, "col-a", "bob", "read")


def test_a_standalone_node_s_share_is_active_at_once(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_KEY", raising=False)
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_PUB", raising=False)
    store = la.open_database(str(tmp_path / "alone.db"), origin="alone")
    _seed(store, actions=ADMIN)
    gid = _share(store)
    assert _state(store, gid) == Grant.STATE_ACTIVE
    assert access.may(store, "col-a", "bob", "read")


@pytest.mark.parametrize("pub,key,pending", [("ab", "", True), ("ab", "k", False), ("", "", False)])
def test_only_a_node_that_verifies_and_cannot_sign_makes_shares_pending(monkeypatch, pub, key,
                                                                        pending) -> None:
    from mantle.mesh import authority
    for name, value in (("MANTLE_MESH_AUTHORITY_PUB", pub), ("MANTLE_MESH_AUTHORITY_KEY", key)):
        monkeypatch.setenv(name, value)
    assert authority.signs_elsewhere() is pending
