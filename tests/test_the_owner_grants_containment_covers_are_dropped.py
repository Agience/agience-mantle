"""The collapse pass drops each owner grant a person's grants on containers already cover, and
changes no one's reach (Pharos design/ownership-from-containment.md, Migration step 2).

The seeded world: P owns workspace W. In it P made collection C, items a1 and a2, collection C2
inside C and item b inside C2, each with P's own owner grant, as every create used to issue. L was
made in W by a creation edge that carries only read, so its grant gives more than W does there and
is kept. Q shared Q's artifact Y with P (a share, kept), P shared C with R, P holds a deny of
update on a2 (kept), and P's read grants on X1 and X2 cover each other through secondary edges, so
only one of them may go.
"""
from __future__ import annotations


import pytest

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.system import collapse_grants as cg

pytestmark = pytest.mark.usefixtures("content_keys")

OWNER = ACTIONS


def _node(db, nid, collection=None):
    la.create_artifact(db, Artifact(id=nid, root_id=nid, collection_id=collection, name=nid,
                                    content="x", created_by="P", modified_by="P"))


def _grant(db, gid, who, on, actions=OWNER, *, by="P", effect="allow"):
    flags = {f"can_{a}": (a in actions) for a in ACTIONS}
    la.create_grant(db, Grant(id=gid, resource_id=on, grantee_type="user", grantee_id=who,
                              granted_by=by, effect=effect, state="active", **flags))


@pytest.fixture
def world(tmp_path):
    db = la.open_database(str(tmp_path / "lat.db"), origin="test-collapse")
    for nid, parent in (("W", None), ("C", "W"), ("a1", "C"), ("a2", "C"), ("C2", "C"),
                        ("b", "C2"), ("L", "W"), ("V", None), ("Y", "V"), ("X1", None),
                        ("X2", None)):
        _node(db, nid, parent)
        if parent:
            prop = ["read"] if nid == "L" else None
            la.add_artifact_to_collection(db, parent, nid, origin=True, propagate=prop)
    la.add_artifact_to_collection(db, "X1", "X2", origin=False, propagate=None)
    la.add_artifact_to_collection(db, "X2", "X1", origin=False, propagate=None)
    for nid in ("W", "C", "a1", "a2", "C2", "b", "L"):
        _grant(db, "g-" + nid, "P", nid)
    _grant(db, "g-V", "Q", "V", by="Q")
    _grant(db, "share-Y", "P", "Y", ("read", "update"), by="Q")
    _grant(db, "share-C", "R", "C", ("read",))
    _grant(db, "deny-a2", "P", "a2", ("update",), effect="deny")
    _grant(db, "g-X1", "P", "X1", ("read",))
    _grant(db, "g-X2", "P", "X2", ("read",))
    return db


def _active(db, who):
    return {g.id for g in la.active_reach_grants(db, who, "user")}


DROPPED = {"g-C", "g-a1", "g-a2", "g-C2", "g-b", "g-X1"}
KEPT = {"g-W", "g-L", "share-Y", "deny-a2", "g-X2"}


def test_a_dry_run_counts_what_it_would_drop_and_writes_nothing(world):
    before = _active(world, "P")
    rep = cg.collapse(world, "P", dry_run=True)
    assert (rep.grants_read, rep.candidates, rep.dropped, rep.shares, rep.denies) == (
        11, 9, len(DROPPED), 1, 1)
    assert rep.reach_ok, rep.as_dict()
    assert _active(world, "P") == before


def test_the_covered_grants_go_and_reach_is_unchanged(world):
    rep = cg.collapse(world, "P")
    assert rep.reach_ok, rep.as_dict()
    assert rep.written == len(DROPPED)
    assert _active(world, "P") == KEPT
    assert rep.grantees == 1 and not rep.grantees_changed
    assert _active(world, "R") == {"share-C"}
    from mantle.services import grant_service
    for node in ("C", "a1", "C2", "b"):
        assert grant_service.can_admin(world, "P", node), node
        assert grant_service.can_share(world, "P", node), node
    assert not grant_service.effective_flags(world, "P", "a2")["can_update"]   # the deny holds


def test_a_second_run_finds_nothing_left(world):
    cg.collapse(world, "P")
    rep = cg.collapse(world, "P")
    assert (rep.dropped, rep.written) == (0, 0)
    assert rep.reach_ok


def test_a_run_stopped_part_way_goes_on_where_it_stopped(world, monkeypatch):
    real = la.update_grant
    calls = []

    def stop_after_two(db, g):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(g.id)
        return real(db, g)

    monkeypatch.setattr(la, "update_grant", stop_after_two)
    with pytest.raises(KeyboardInterrupt):
        cg.collapse(world, "P")
    monkeypatch.setattr(la, "update_grant", real)
    rep = cg.collapse(world, "P")
    assert rep.reach_ok
    assert rep.written == len(DROPPED) - 2
    assert _active(world, "P") == KEPT


def test_every_person_is_found(world):
    assert set(cg.people(world)) == {"P", "Q", "R"}
