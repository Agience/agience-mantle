"""A grant written for the caller since its grants were read is read alone and folded into them.

Every create writes its creator an owner grant, so a stream appended to every few seconds writes
one per segment. Reading every grant the caller holds again after each would make each append cost
more than the last. A grant step logs the grant's id, so the held grants take in the grants named
since, read by id, and answer as a whole read would: a grant made, revoked, or turned into a deny
is seen by the next check. A grant deleted leaves no id in its step, and its grantee's grants are
read whole again.
"""
from __future__ import annotations

import pytest

from mantle.attenuation import ACTIONS
from mantle.db import backend
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.search.mantle.lightcone import LightConeResolver

from .test_an_access_check_reads_the_callers_grants_once import _board, _visible
from .test_there_is_no_promotion_state import USER, OTHER, real_node


@pytest.fixture
def reads(monkeypatch):
    """How often the caller's own grants are read whole (the public principal's are read apart)."""
    seen = {"whole": 0}
    whole = backend.active_reach_grants

    def counted(db, who, *a, **k):
        if who == OTHER:
            seen["whole"] += 1
        return whole(db, who, *a, **k)
    monkeypatch.setattr(backend, "active_reach_grants", counted)
    return seen


def _held(db, who):
    return LightConeResolver(db).grants_by_resource(who, "user")


def _as_read_whole(db, who):
    """What a fresh read of every grant gives: {resource: grant ids}, and each action's sets."""
    from mantle.search.mantle.lightcone import _by_resource
    return _by_resource(la.active_reach_grants(db, who, "user"))


def _same(a, b):
    assert {r: sorted(str(g.id) for g in gs) for r, gs in a.items()} == \
        {r: sorted(str(g.id) for g in gs) for r, gs in b.items()}
    for action in ACTIONS:
        assert a.allows(action) == b.allows(action), action
        assert a.denies(action) == b.denies(action), action


async def test_a_grant_made_for_the_caller_is_read_alone(tmp_path, monkeypatch, reads):
    db = real_node(tmp_path, monkeypatch)
    _board_id, ids, _grant = await _board(db, 3)
    reads.update(whole=0)
    assert _visible(db, ids) == ids
    for i, member in enumerate(ids):
        la.create_grant(db, Grant(id="g-own-%d" % i, resource_id=member, grantee_type="user",
                                  grantee_id=OTHER, granted_by=USER, can_read=True,
                                  can_update=True))
        assert _visible(db, ids) == ids
    assert reads["whole"] == 1, reads
    _same(_held(db, OTHER), _as_read_whole(db, OTHER))


async def test_a_revoke_and_a_deny_are_folded_in(tmp_path, monkeypatch, reads):
    db = real_node(tmp_path, monkeypatch)
    _board_id, ids, grant = await _board(db, 4)
    reads.update(whole=0)
    assert _visible(db, ids) == ids
    la.create_grant(db, Grant(id="g-deny", resource_id=ids[1], grantee_type="user",
                              grantee_id=OTHER, granted_by=USER, can_read=True,
                              effect=Grant.EFFECT_DENY))
    assert _visible(db, ids) == [ids[0], ids[2], ids[3]]
    _same(_held(db, OTHER), _as_read_whole(db, OTHER))
    grant.state = "revoked"
    la.update_grant(db, grant)
    assert _visible(db, ids) == []
    _same(_held(db, OTHER), _as_read_whole(db, OTHER))
    assert reads["whole"] == 1, reads


async def test_a_grant_changed_in_place_gives_what_it_now_carries(tmp_path, monkeypatch, reads):
    """The grant is the only one on its resource: taken out and put back in one fold."""
    db = real_node(tmp_path, monkeypatch)
    board, ids, grant = await _board(db, 2)
    assert _visible(db, ids) == ids
    assert board not in _held(db, OTHER).allows("update")
    reads.update(whole=0)
    grant.can_update = True
    la.update_grant(db, grant)
    assert _visible(db, ids) == ids
    assert board in _held(db, OTHER).allows("update")
    _same(_held(db, OTHER), _as_read_whole(db, OTHER))
    assert reads["whole"] == 0, reads


async def test_a_grant_moved_to_another_grantee_leaves_the_caller(tmp_path, monkeypatch, reads):
    db = real_node(tmp_path, monkeypatch)
    _board_id, ids, grant = await _board(db, 2)
    assert _visible(db, ids) == ids
    grant.grantee_id = "someone-else"
    la.update_grant(db, grant)
    assert _visible(db, ids) == []
    _same(_held(db, OTHER), _as_read_whole(db, OTHER))


async def test_a_grant_deleted_reads_the_grants_whole_again(tmp_path, monkeypatch, reads):
    db = real_node(tmp_path, monkeypatch)
    _board_id, ids, grant = await _board(db, 2)
    assert _visible(db, ids) == ids
    reads.update(whole=0)
    assert la.delete_artifact(db, grant.id)
    assert _visible(db, ids) == []
    assert reads["whole"] == 1, reads
