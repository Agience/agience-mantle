"""A grant key carries its issuer's denies.

A key acts for its issuer, so what the issuer is denied the key is denied too: the one deny rule
beats every allow for a key as for a person. A deny the issuer holds below one of the key's
members, or one put on the issuer after the key was minted, reaches the key at its next request.
Each deny case is run for a person, a group member and a key a person minted, so no principal
kind can skip the rule.
"""
from __future__ import annotations

import time

import pytest
from fastapi import HTTPException

from mantle.db import group_claims
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.services import grant_key_service
from mantle.services.dependencies import AuthContext, check_access

from .test_an_access_check_reads_the_callers_grants_once import _auth, _board
from .test_there_is_no_promotion_state import USER, OTHER, real_node


def _key_auth(db, root):
    """The AuthContext authentication builds for a key: its grants resolved now."""
    return AuthContext(principal_id=root.id, principal_type="grant_key", user_id=None,
                       grants=grant_key_service.resolve(db, root), grant_key_id=root.id,
                       bearer_grant=root)


TENANT = "https://idp.example.test"
GROUP = group_claims.group_id(TENANT, "Readers")
MEMBER = "u-group-member"


def _deny(db, resource_id, who=OTHER):
    la.create_grant(db, Grant(resource_id=resource_id, grantee_type="user", grantee_id=who,
                              granted_by=USER, can_read=True, effect=Grant.EFFECT_DENY))


def _member():
    group_claims.record(MEMBER, group_claims.ids_from_claim(TENANT, ["Readers"]), time.time() + 3600)
    return AuthContext(principal_id=MEMBER, principal_type="user", user_id=MEMBER, authority=TENANT)


def _reads(auth, artifact_id, db) -> bool:
    try:
        check_access(auth, artifact_id, "read", db)
        return True
    except HTTPException as exc:
        assert exc.status_code == 404
        return False


@pytest.fixture
async def world(tmp_path, monkeypatch):
    """OTHER reads a board of two through one grant on it, and has minted a key for the board;
    MEMBER reads it through a grant to a group they are in."""
    group_claims.clear()
    db = real_node(tmp_path, monkeypatch)
    board, ids, _ = await _board(db, 2)
    la.create_grant(db, Grant(resource_id=board, grantee_type="group", grantee_id=GROUP,
                              granted_by=USER, can_read=True))
    root, _raw = grant_key_service.mint(db, user_id=OTHER, name="agent", resource_id=board,
                                        flags={"can_read": True})
    yield db, board, ids, root
    group_claims.clear()


def _callers(db, root):
    """Each caller, made afresh per request, and whose denies decide for it."""
    return {"person": (lambda: _auth(OTHER), OTHER), "group member": (_member, MEMBER),
            "key": (lambda: _key_auth(db, root), OTHER)}


KINDS = ["person", "group member", "key"]


@pytest.mark.parametrize("who", KINDS)
async def test_a_deny_below_the_member_reaches_the_issuer_and_the_key(world, who):
    db, board, ids, root = world
    caller, denied = _callers(db, root)[who]
    assert _reads(caller(), ids[0], db) and _reads(caller(), ids[1], db)
    _deny(db, ids[0], denied)       # put after the key was minted: the next request sees it
    assert not _reads(caller(), ids[0], db), f"a {who} read what the issuer is denied"
    assert _reads(caller(), ids[1], db), "the deny reaches only what it names"


@pytest.mark.parametrize("who", KINDS)
async def test_a_deny_on_the_member_itself_reaches_its_artifacts(world, who):
    db, board, ids, root = world
    caller, denied = _callers(db, root)[who]
    _deny(db, board, denied)
    assert not any(_reads(caller(), i, db) for i in ids), f"a {who} read under a denied board"
