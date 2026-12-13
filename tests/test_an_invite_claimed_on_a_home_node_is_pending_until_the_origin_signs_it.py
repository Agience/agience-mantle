"""An invite claimed on a node that does not sign grants gives a pending grant there, answered by
the origin's own grant, active on both ends once it is signed. A standalone node's claim is active
at once.

The origin and alice's home node share one spool plane, as in the upward-lane test; only the origin
holds the mesh authority key. Alice invites bob to her collection on the home node, and bob claims
it there.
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


def _claim(store, answered=lambda: None) -> str:
    """Alice invites to `col-a` as a viewer, and bob claims it: the claimed grant's id.
    `answered` runs between the two: on a home node, the rounds that bring the origin's answer to
    the invite (an invite made there is pending until then)."""
    _, token = grant_service.create_invite(store, user_id="alice", resource_id="col-a")
    answered()
    return grant_service.claim_invite(store, "bob", token).id


def _state(store, gid):
    doc = store.artifacts.get_artifact(gid)
    return doc.get("state") if doc else None


def test_a_claim_on_the_home_node_is_pending_there_until_the_origin_signs_it(pair) -> None:
    origin, home, act_as = pair
    _seed(origin, actions=ADMIN)
    _rounds(act_as, ("origin", origin), ("home-1", home))

    act_as("home-1")

    def answered():
        _rounds(act_as, ("home-1", home), ("origin", origin), ("origin", origin), ("home-1", home))

    gid = _claim(home, answered)
    assert _state(home, gid) == Grant.STATE_PENDING
    assert not access.may(home, "col-a", "bob", "read"), "a pending claim reached bob"

    _rounds(act_as, ("home-1", home), ("origin", origin))
    answer = home_lane._answer_id(gid)
    assert _state(origin, answer) == Grant.STATE_ACTIVE
    assert access.may(origin, "col-a", "bob", "read")

    _rounds(act_as, ("origin", origin), ("home-1", home))
    assert _state(home, answer) == Grant.STATE_ACTIVE, "the origin's signed grant did not arrive"
    assert _state(home, gid) == Grant.STATE_APPLIED
    assert access.may(home, "col-a", "bob", "read")


def test_a_standalone_node_s_claim_is_active_at_once(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_KEY", raising=False)
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_PUB", raising=False)
    store = la.open_database(str(tmp_path / "alone.db"), origin="alone")
    _seed(store, actions=ADMIN)
    gid = _claim(store)
    assert _state(store, gid) == Grant.STATE_ACTIVE
    assert access.may(store, "col-a", "bob", "read")
