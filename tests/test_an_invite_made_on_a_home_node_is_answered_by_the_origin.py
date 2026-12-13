"""An invite made on a node that does not sign grants is pending there, and reaches the origin as a
request: the origin answers it with an invite of its own, active, under the same token hash and the
target's digest (the address stays sealed on the node that typed it). The invitee claims at the
origin with the token the inviter was given and reads the resource there. A standalone node's
invite works at once.

The origin and alice's home node share one spool plane, as in the upward-lane test; only the origin
holds the mesh authority key.
"""
from __future__ import annotations

from mantle.db import access
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.mesh import home_lane
from mantle.services import grant_service

from .test_a_home_node_s_writes_reach_the_origin import (  # noqa: F401  (fixtures)
    _authority, _rounds, _seed, _test_keys, pair)

ADMIN = ("read", "create", "update", "share", "admin")
BOB = "bob@example.test"


def _state(store, gid):
    doc = store.artifacts.get_artifact(gid)
    return doc.get("state") if doc else None


def test_an_invite_made_on_the_home_node_is_claimed_at_the_origin(pair) -> None:
    origin, home, act_as = pair
    _seed(origin, actions=ADMIN)
    _rounds(act_as, ("origin", origin), ("home-1", home))

    act_as("home-1")
    invite, token = grant_service.create_invite(home, user_id="alice", resource_id="col-a",
                                                target_email=BOB)
    assert _state(home, invite.id) == Grant.STATE_PENDING
    try:
        grant_service.claim_invite(home, "bob", token, claimant_email=BOB)
        raise AssertionError("a pending invite was claimed")
    except grant_service.InviteNotFound:
        pass

    _rounds(act_as, ("home-1", home), ("origin", origin))
    answer = la.get_grant_by_id(origin, home_lane._answer_id(invite.id))
    assert answer is not None and answer.state == Grant.STATE_ACTIVE
    assert answer.grantee_type == Grant.GRANTEE_INVITE and not answer.target_entity

    claimed = grant_service.claim_invite(origin, "bob", token, claimant_email=BOB)
    assert claimed.state == Grant.STATE_ACTIVE
    assert access.may(origin, "col-a", "bob", "read")

    _rounds(act_as, ("origin", origin), ("home-1", home))
    assert _state(home, invite.id) == Grant.STATE_APPLIED
    assert access.may(home, "col-a", "bob", "read")


def test_the_origin_s_answer_refuses_another_claimant(pair) -> None:
    origin, home, act_as = pair
    _seed(origin, actions=ADMIN)
    _rounds(act_as, ("origin", origin), ("home-1", home))
    act_as("home-1")
    _, token = grant_service.create_invite(home, user_id="alice", resource_id="col-a",
                                           target_email=BOB)
    _rounds(act_as, ("home-1", home), ("origin", origin))
    try:
        grant_service.claim_invite(origin, "mallory", token, claimant_email="mallory@example.test")
        raise AssertionError("the invite went to someone it does not name")
    except grant_service.InviteIdentityMismatch:
        pass
    assert not access.may(origin, "col-a", "mallory", "read")


def test_a_standalone_node_s_invite_works_at_once(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_KEY", raising=False)
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_PUB", raising=False)
    store = la.open_database(str(tmp_path / "alone.db"), origin="alone")
    _seed(store, actions=ADMIN)
    invite, token = grant_service.create_invite(store, user_id="alice", resource_id="col-a",
                                                target_email=BOB)
    assert _state(store, invite.id) == Grant.STATE_ACTIVE
    grant_service.claim_invite(store, "bob", token, claimant_email=BOB)
    assert access.may(store, "col-a", "bob", "read")
