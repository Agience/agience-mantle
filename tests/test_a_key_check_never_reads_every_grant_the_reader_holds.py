"""A key check for one collection asks the diamond resolver, which reads the reader's grants once per request from the
grant reach index, never by parsing every grant document the reader holds.

An operator holding tens of thousands of grants asked the oracle for a content key on each artifact it opened, and
each ask parsed all of them, which held its workspace for minutes. The key check is `visible_of` over the collection:
the reader's seeds come from one range read of the reach index, shared by every check in a `one_read()` scope, and
the walk from both ends costs what the targets reach, not what the reader holds elsewhere.
"""
from __future__ import annotations

import uuid

import pytest

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.entities.grant import Grant
from mantle.search.mantle import lightcone
from mantle.search.mantle.oracle import LightConeGrantVerifier, one_read
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import OTHER, USER, real_node

CEILING = 8


def _grant(db, resource_id, effect="allow"):
    la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
                              grantee_id=OTHER, granted_by=USER, effect=effect, state=Grant.STATE_ACTIVE,
                              **{f"can_{a}": a == "read" for a in ACTIONS}))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A shared collection, a refused one, and a reader holding many grants elsewhere, whose grant docs must never
    be parsed whole."""
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        shared = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Shared").id
        refused = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Refused").id
        mine = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Mine").id
    _grant(db, shared)
    _grant(db, refused)
    _grant(db, refused, effect="deny")
    for _ in range(CEILING * 3):
        _grant(db, "elsewhere-" + uuid.uuid4().hex)

    def every_grant_doc(*a, **k):
        raise AssertionError("a key check parsed every grant %s holds" % OTHER)

    monkeypatch.setattr(lightcone.db_store, "get_active_grants_for_grantee", every_grant_doc)
    return db, shared, refused, mine


def _key(verifier, collection_id):
    return verifier.authorized(requester_id=OTHER, requester_type="user", principal_id=USER,
                               collection_id=collection_id, action="read")


@pytest.mark.parametrize("ttl_s", [0, 30])
def test_a_shared_collection_opens_and_a_refused_one_does_not(world, ttl_s):
    db, shared, refused, mine = world
    verifier = LightConeGrantVerifier(db, ttl_s=ttl_s)
    assert _key(verifier, shared)
    assert not _key(verifier, refused)
    assert not _key(verifier, mine)


def test_a_page_of_key_checks_reads_the_grant_index_once(world, monkeypatch):
    db, shared, refused, _ = world
    verifier = LightConeGrantVerifier(db, ttl_s=30)

    reads = []
    real = lightcone.db_store.active_reach_grants

    def counting(*a, **k):
        reads.append(a[1])
        return real(*a, **k)

    near = []
    real_near = la.active_reach_grants_on

    def counting_near(*a, **k):
        near.append((a[1], frozenset(a[2])))
        return real_near(*a, **k)

    monkeypatch.setattr(lightcone.db_store, "active_reach_grants", counting)
    monkeypatch.setattr(la, "active_reach_grants_on", counting_near)
    with one_read():
        for _ in range(20):
            assert _key(verifier, shared)
            assert not _key(verifier, refused)
    # The grants near each key are read once in the request, and every grant the reader holds
    # never.
    assert reads == [], reads
    assert len(near) == len(set(near)) <= 2 and {who for who, _ in near} == {OTHER}, near


def test_a_revoked_share_stops_opening_on_the_next_request(world):
    db, shared, _, _ = world
    verifier = LightConeGrantVerifier(db, ttl_s=30)
    assert _key(verifier, shared)
    _grant(db, shared, effect="deny")
    assert not _key(verifier, shared)
