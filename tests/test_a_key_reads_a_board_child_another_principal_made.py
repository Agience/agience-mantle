"""A key that may read a collection reads each of its children, whoever made them.

A Board role key reads the Board through its issuer's grant on it. A child another person made
there is listed to the key (`get_children`), so the key reads it by id too: one homed in the Board,
and one made with no home collection and linked in, as a create over MCP makes it.
"""
from __future__ import annotations

import json

import pytest
from fastapi import HTTPException

from mantle.db import lattice_api as la
from mantle.entities.artifact import Artifact
from mantle.services import grant_key_service
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import check_access

from .test_a_grant_key_carries_its_issuer_s_denies import _key_auth
from .test_an_access_check_reads_the_callers_grants_once import _board
from .test_there_is_no_promotion_state import OTHER, USER, real_node


@pytest.fixture
async def world(tmp_path, monkeypatch):
    """USER's Board, which OTHER reads through a grant and has minted a key for."""
    db = real_node(tmp_path, monkeypatch)
    board, ids, _ = await _board(db, 1)
    root, _raw = grant_key_service.mint(db, user_id=OTHER, name="board role", resource_id=board,
                                        flags={"can_read": True})
    return db, board, ids, root


def _reads(auth, artifact_id, db) -> bool:
    try:
        check_access(auth, artifact_id, "read", db)
        return True
    except HTTPException as exc:
        assert exc.status_code == 404
        return False


async def test_the_key_reads_a_child_homed_in_the_board_by_another_principal(world):
    db, board, ids, root = world
    assert _reads(_key_auth(db, root), ids[0], db)


async def test_the_key_reads_a_child_made_with_no_home_and_linked_into_the_board(world):
    db, board, _, root = world
    with acting_as(USER, principal_type="user"):
        memo = la.create_artifact(db, Artifact(content_type="text/markdown", content="# memo",
                                               context=json.dumps({"title": "Advisory memo"}),
                                               created_by=USER))
        la.add_artifact_to_collection(db, board, memo.id)
    assert not (db.artifacts.get_artifact(memo.id) or {}).get("collection_id")
    assert _reads(_key_auth(db, root), memo.id, db)


async def test_a_key_for_another_collection_does_not(world):
    db, board, ids, _ = world
    other_root, _ = grant_key_service.mint(db, user_id=USER, name="elsewhere", resource_id="col-elsewhere",
                                           flags={"can_read": True})
    assert not _reads(_key_auth(db, other_root), ids[0], db)
