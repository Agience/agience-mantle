"""An access check reads the caller's grants once, through the light-cone resolver, and a grant
written since answers the next check.

`check_access` walks an artifact's chain and asks, at each node, what the caller holds there. The
answer comes from `LightConeResolver.grants_by_resource`: the caller's grants, read once and held
per store until a grant step names the caller, so a page of members, every action of
`allowed_actions` and a later request all read none, and no node of any walk is a grant read.
A grant made, revoked or turned into a deny moves the reach generation with a step naming its
grantee and the grant, so the next check reads that grant and folds it into the held ones
(`test_a_grant_written_since_is_folded_into_the_held_grants`). A grant key's grants were resolved and masked
at authentication, so its checks never ask the resolver.
"""
from __future__ import annotations

import json

import pytest
from fastapi import HTTPException
from fastapi.responses import Response
from starlette.requests import Request

from mantle.db import backend
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.search.mantle.lightcone import LightConeResolver
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext, check_access

from .test_there_is_no_promotion_state import USER, OTHER, real_node


def _auth(who):
    return AuthContext(principal_id=who, principal_type="user", user_id=who)


def _req():
    return Request({"type": "http", "method": "GET", "headers": [], "path": "/", "query_string": b""})


async def _board(db, n):
    """A collection of `n` members that OTHER may read through one grant on the collection."""
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                    name="Agency").id
        board = (await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(USER), store_db=db,
            body=artifacts.CreateArtifactRequest(
                container_id=space, content_type="application/vnd.agience.collection+json",
                name="Board")))["id"]
        ids = [(await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(USER), store_db=db,
            body=artifacts.CreateArtifactRequest(
                container_id=board, content="x", context=json.dumps({"title": "t %d" % i}),
                content_type="text/markdown")))["id"] for i in range(n)]
    grant = Grant(id="g-" + board, resource_id=board, grantee_type="user", grantee_id=OTHER,
                  granted_by=USER, can_read=True)
    la.create_grant(db, grant)
    return board, ids, grant


@pytest.fixture
def reads(monkeypatch):
    """How often the caller's grants are read whole, and how often one resource's are sought."""
    seen = {"whole": 0, "sought": 0}
    whole, sought = backend.active_reach_grants, la.get_active_grants_for_principal_resource

    def counted_whole(*a, **k):
        seen["whole"] += 1
        return whole(*a, **k)

    def counted_sought(*a, **k):
        seen["sought"] += 1
        return sought(*a, **k)
    monkeypatch.setattr(backend, "active_reach_grants", counted_whole)
    monkeypatch.setattr(la, "get_active_grants_for_principal_resource", counted_sought)
    return seen


def _visible(db, ids):
    return [c["id"] for c in artifacts._readable_members([{"id": i} for i in ids], _auth(OTHER), db)]


async def test_a_page_and_every_action_read_the_grants_once(tmp_path, monkeypatch, reads):
    db = real_node(tmp_path, monkeypatch)
    _board_id, ids, _grant = await _board(db, 8)
    reads.update(whole=0, sought=0)
    assert _visible(db, ids) == ids
    docs = [{"id": i} for i in ids]
    artifacts._attach_allowed_actions(db, _auth(OTHER), docs)
    assert all("read" in d["allowed_actions"] for d in docs)
    assert _visible(db, ids) == ids
    assert reads == {"whole": 1, "sought": 0}, reads


async def test_a_revoked_grant_answers_the_next_check(tmp_path, monkeypatch, reads):
    db = real_node(tmp_path, monkeypatch)
    _board_id, ids, grant = await _board(db, 3)
    assert _visible(db, ids) == ids
    grant.state = "revoked"
    la.update_grant(db, grant)
    assert _visible(db, ids) == []
    with pytest.raises(HTTPException):
        check_access(_auth(OTHER), ids[0], "read", db)


async def test_a_deny_written_since_hides_its_member_under_the_held_allow(tmp_path, monkeypatch,
                                                                          reads):
    db = real_node(tmp_path, monkeypatch)
    _board_id, ids, _grant = await _board(db, 4)
    assert _visible(db, ids) == ids
    la.create_grant(db, Grant(id="g-deny", resource_id=ids[1], grantee_type="user",
                              grantee_id=OTHER, granted_by=USER, can_read=True,
                              effect=Grant.EFFECT_DENY))
    assert _visible(db, ids) == [ids[0], ids[2], ids[3]]


async def test_another_callers_grant_keeps_the_held_grants(tmp_path, monkeypatch, reads):
    db = real_node(tmp_path, monkeypatch)
    board, ids, _grant = await _board(db, 2)
    reads.update(whole=0, sought=0)
    assert _visible(db, ids) == ids
    la.create_grant(db, Grant(id="g-third", resource_id=board, grantee_type="user",
                              grantee_id="someone-else", granted_by=USER, can_read=True))
    assert _visible(db, ids) == ids
    assert reads["whole"] == 1, reads


def test_a_grant_key_never_asks_the_resolver_for_its_own_grants(monkeypatch):
    """A key's grants were masked at authentication; the resolver would read them unmasked. Its
    issuer's grants are read only for their denies (`test_a_grant_key_carries_its_issuer_s_denies`)."""
    from unittest.mock import MagicMock, patch

    def refuse(_self, principal_id, principal_type="user", *_a, **_k):
        if principal_type == "grant_key" or principal_id == "key-grant-1":
            raise AssertionError("a grant key's check asked the resolver for the key's grants")
        return {}
    monkeypatch.setattr(LightConeResolver, "grants_by_resource", refuse)
    key_grant = Grant("res-1", Grant.GRANTEE_GRANT_KEY, "hash", "owner", can_read=True)
    auth = AuthContext(principal_id="key-grant-1", principal_type="grant_key", user_id=None,
                       grants=[key_grant], grant_key_id="key-grant-1", bearer_grant=key_grant)
    with patch("mantle.db.backend.get_raw_artifact",
               return_value={"id": "res-1", "root_id": "res-1"}), \
            patch("mantle.db.backend.get_origin_parent", return_value=None):
        assert check_access(auth, "res-1", "read", MagicMock()).can_read
