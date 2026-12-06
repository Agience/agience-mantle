"""A grant route answers a caller who may not act on the grant with one 404, whether or not the
grant exists.

Preparing a revoke, preparing a change, changing, revoking, accepting and reading a grant each
decide through one helper (`grants_router._grant_for`): the grant is found only for its grantee
or granter where the route lets them act, or for an admin of its resource. A stranger gets the
404 a random id gets, before anything about the grant's state, so it learns neither which grant
ids exist nor what state they are in.
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from mantle.db import lattice_api
from mantle.entities.grant import Grant
from mantle.routers import grants_router as G

from .test_grants_are_managed_through_mcp import (  # noqa: F401 (fixtures)
    CONTAINER, OWNER, READER, _user, fresh_claims, store)

pytestmark = pytest.mark.usefixtures("content_keys")

PENDING = "g-pending"


@pytest.fixture
def world(store):
    lattice_api.create_grant(store, Grant(
        id=PENDING, resource_id=CONTAINER, grantee_type="user", grantee_id=READER,
        granted_by=OWNER, can_read=True, state="pending_accept"))
    return store


def _answer(call):
    try:
        asyncio.run(call)
    except HTTPException as exc:
        return exc.status_code, exc.detail
    return 200, None


def _routes(db, grant_id, auth):
    change = G.ChangeGrantRequest(can_update=True)
    return {
        "prepare-revoke": G.prepare_revoke_endpoint(grant_id=grant_id, auth=auth, store_db=db),
        "prepare-change": G.prepare_change_endpoint(grant_id=grant_id, body=change, auth=auth,
                                                    store_db=db),
        "change": G.change_grant_endpoint(grant_id=grant_id, body=change, auth=auth, store_db=db,
                                          grant_proof=None),
        "revoke": G.revoke_grant(grant_id=grant_id, auth=auth, store_db=db, grant_proof=None),
        "accept": G.accept_grant(grant_id=grant_id, auth=auth, store_db=db),
        "read": G.read_grant(grant_id=grant_id, auth=auth, store_db=db),
    }


def test_a_stranger_gets_one_404_for_a_real_grant_and_a_random_id(world):
    stranger = _user("u-stranger")
    real = {name: _answer(c) for name, c in _routes(world, PENDING, stranger).items()}
    none = {name: _answer(c) for name, c in _routes(world, "no-such-grant", stranger).items()}
    assert real == none, "a real grant and a random id are answered alike"
    assert all(status == 404 for status, _ in real.values()), real
    assert lattice_api.get_grant_by_id(world, PENDING).state == "pending_accept", \
        "nothing a stranger sent changed the grant"


def test_those_who_may_act_on_the_grant_still_reach_it(world):
    assert _answer(G.read_grant(grant_id=PENDING, auth=_user(OWNER), store_db=world))[0] == 200
    assert _answer(G.read_grant(grant_id=PENDING, auth=_user(READER), store_db=world))[0] == 200
    assert _answer(G.accept_grant(grant_id=PENDING, auth=_user(READER), store_db=world))[0] == 200
    assert lattice_api.get_grant_by_id(world, PENDING).state == "active"
