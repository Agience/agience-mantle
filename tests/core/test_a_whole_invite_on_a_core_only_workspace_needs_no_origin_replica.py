"""The whole invite to a workspace made on the core runs with Origin's replica empty.

The share dialog's preview, the invite, the claim and the invitee's first read each asked Origin
about the workspace, which its replica never sees, and each was refused in turn (rc.13 to rc.16
Build 4: the co-sign, the parent, then the preview). For a node only the core holds, Mantle answers
every step from the core: the preview and its digest, the invite made on that preview, and the
claim Origin hands over with the claimant's verified address digest; the invitee then reads the
workspace through the core. No authority is installed here, so nothing can be asked of Origin
.
"""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace as NS

import pytest
from fastapi import HTTPException

from mantle.core import router as core_router
from mantle.core.service import Core, NotFound
from mantle.core.store import Store
from mantle.db import lattice_api as la, reach_journal
from mantle.routers import grants_router
from mantle.services.grant_key_service import hash_token
from mantle.services.dependencies import AuthContext

WORKSPACE = "application/vnd.agience.workspace+json"
ADDRESS = "bob@example.test"


@pytest.fixture
def world(tmp_path, monkeypatch):
    reach_journal.uninstall()
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    ann = core.session("ann")
    desk = ann.create(content_type=WORKSPACE, context={"title": "Desk"})["id"]
    ann.create(content_type="text/markdown", context={"title": "Note"}, parent=desk)
    db = la.LatticeDatabase(str(tmp_path / "lattice.db"), origin="t")
    # The invite goes out by Origin's mail; Mantle sends none.
    monkeypatch.setattr(grants_router, "_verified_sender", lambda auth, store_db: "")
    yield db, core, desk
    core.store.close()


def _person(who):
    return AuthContext(principal_id=who, principal_type="user", user_id=who)


def _origin():
    return AuthContext(principal_id="origin", principal_type="service", authority="origin")


def _invite(desk, preview):
    return grants_router.CreateGrantRequest(
        resource_id=desk, grantee_type="invite", target_entity_type="email",
        target_digest=reach_journal.target_digest("email", ADDRESS), can_read=True,
        max_claims=1, preview=preview)


def _run(coro):
    return asyncio.run(coro)


def test_preview_invite_claim_and_read_with_no_origin(world):
    db, core, desk = world
    with pytest.raises(NotFound):
        core.session("bob").read(desk)

    shown = _run(grants_router.preview_endpoint(NS(resource_id=desk), _person("ann"), db))
    assert shown["resource_id"] == desk and shown["parents"] == []
    assert shown["resource_detail"]["members"] == 1 and shown["preview"]

    made = _run(grants_router.create_grant_endpoint(_invite(desk, shown["preview"]),
                                                    _person("ann"), db))
    token = made["claim_token"]
    assert token

    claimed = _run(grants_router.claim_for_origin_endpoint(
        grants_router.OriginClaimRequest(
            invite_hash=hash_token(token), principal_id="bob",
            address_digest=reach_journal.target_digest("email", ADDRESS)),
        _origin(), db))
    assert claimed["grantee_id"] == "bob"

    assert core.session("bob").read(desk)["id"] == desk


def test_an_invite_on_a_preview_that_changed_is_refused(world):
    db, _core, desk = world
    with pytest.raises(HTTPException) as refused:
        _run(grants_router.create_grant_endpoint(_invite(desk, "0" * 64), _person("ann"), db))
    assert refused.value.status_code == 409


def test_a_claim_for_another_address_is_refused(world):
    db, _core, desk = world
    shown = _run(grants_router.preview_endpoint(NS(resource_id=desk), _person("ann"), db))
    token = _run(grants_router.create_grant_endpoint(_invite(desk, shown["preview"]),
                                                     _person("ann"), db))["claim_token"]
    with pytest.raises(HTTPException) as refused:
        _run(grants_router.claim_for_origin_endpoint(
            grants_router.OriginClaimRequest(
                invite_hash=hash_token(token), token=token, principal_id="eve",
                address_digest=reach_journal.target_digest("email", "eve@example.test")),
            _origin(), db))
    assert refused.value.status_code == 403


def test_only_origin_hands_over_a_claim(world):
    db, _core, _desk = world
    with pytest.raises(HTTPException) as refused:
        _run(grants_router.claim_for_origin_endpoint(
            grants_router.OriginClaimRequest(invite_hash=hash_token("t"), principal_id="bob"),
            _person("bob"), db))
    assert refused.value.status_code == 403


def test_a_token_that_is_not_the_invite_s_is_refused(world):
    db, _core, desk = world
    shown = _run(grants_router.preview_endpoint(NS(resource_id=desk), _person("ann"), db))
    token = _run(grants_router.create_grant_endpoint(_invite(desk, shown["preview"]),
                                                     _person("ann"), db))["claim_token"]
    with pytest.raises(HTTPException) as refused:
        _run(grants_router.claim_for_origin_endpoint(
            grants_router.OriginClaimRequest(
                invite_hash=hash_token(token), token="not-" + token, principal_id="bob",
                address_digest=reach_journal.target_digest("email", ADDRESS)),
            _origin(), db))
    assert refused.value.status_code == 403
