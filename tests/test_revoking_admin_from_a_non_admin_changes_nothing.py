"""Revoking admin changes only an existing admin grant.

Revoke rewrites the user's grant on the authority collection to read only. Against an id that
holds no grant there is nothing to revoke: the answer is 404 and no grant is written, so a
mistyped id is not handed read on the authority collection.
"""
from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from mantle.db import backend as db_store
from mantle.routers import system_router

from .test_platform_admin_predicate import ALICE, AUTHORITY, OPERATOR, _grant, db  # noqa: F401

ADMIN = "user-admin"


def _revoke(db, user_id):
    with patch.object(system_router, "require_platform_admin", return_value=ADMIN), \
         patch.object(system_router, "_authority_id", return_value=AUTHORITY), \
         patch.object(system_router, "resolve_operator_id", return_value=OPERATOR):
        return asyncio.run(system_router.revoke_platform_admin(
            user_id=user_id, auth=object(), store_db=db))


def _grants(db, user_id):
    return db_store.get_active_grants_for_principal_resource(
        db, grantee_id=user_id, resource_id=AUTHORITY)


def test_revoking_a_user_with_no_grant_is_404_and_writes_none(db):
    with pytest.raises(HTTPException) as refused:
        _revoke(db, ALICE)
    assert refused.value.status_code == 404
    assert _grants(db, ALICE) == []


def test_revoking_a_user_who_only_reads_changes_nothing(db):
    _grant(db, ALICE, can_read=True)
    before = [(g.id, g.can_read, g.can_admin) for g in _grants(db, ALICE)]
    _revoke(db, ALICE)
    assert [(g.id, g.can_read, g.can_admin) for g in _grants(db, ALICE)] == before


def test_revoking_an_admin_leaves_them_read_only(db):
    _grant(db, ALICE, can_read=True, can_update=True, can_admin=True)
    assert _revoke(db, ALICE).status == "revoked"
    [g] = _grants(db, ALICE)
    assert (g.can_read, g.can_update, g.can_admin) == (True, False, False)
