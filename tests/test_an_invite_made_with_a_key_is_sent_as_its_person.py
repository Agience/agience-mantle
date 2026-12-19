"""An invite made with a Key is sent as the Key's person, no wider than the Key.

Share is the right to invite, and an agent acts for a person (architecture section 44). A Key's
token carries no address, so the Key keeps the one the person's issuer verified in the session that
made it, sealed to them (its rule's ``sender`` field): an invite sent with the Key names its sender
by it, and grants no more than the Key may do. A Key made with no verified address keeps none, and
its invites are refused. A direct grant to a person stays Admin's, which a Key at Share is not.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from fastapi.responses import Response

from mantle.db import reach_journal
from mantle.routers import artifacts_router as artifacts
from mantle.routers import grants_router
from mantle.services import artifact_tokens, grant_service, type_offers
from mantle.services import dependencies as D
from mantle.services.acting_principal import acting_as

from . import test_a_card_shared_alone_opens_for_its_reader as _card
from .test_a_timer_s_delegation_reaches_only_its_grant import _space
from .test_there_is_no_promotion_state import USER

db = _card.db

KEY = "application/vnd.example.key+json"
RULE = {"stamp": "token", "prefix": "agk_", "hint": "hint", "reach": "collections",
        "actions": "actions", "ends": "expires_at", "sender": "sender"}
ADDRESS = "ann@example.test"


@pytest.fixture
def keyed(db, monkeypatch):
    reach_journal.uninstall()
    type_offers.set_definitions({KEY: {"content_type": KEY,
                                       "fields": {"token_hash": {"on_create": RULE}}}})
    sent = []
    monkeypatch.setattr(grant_service, "send_invite_email",
                        lambda *a, from_email, **k: sent.append(from_email) or True)
    yield db, sent
    type_offers.set_definitions({})


async def _key(db, collection, *, verified=True):
    person = D.AuthContext(principal_id=USER, principal_type="user", user_id=USER,
                           email=ADDRESS, email_verified=verified)
    ctx = {"content_type": KEY, "title": "agent key", "collections": [collection],
           "actions": ["read", "share"],
           "expires_at": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()}
    with acting_as(USER, principal_type="user"):
        out = await artifacts.create_artifact(
            request=_card._req(), response=Response(), auth=person, store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=collection, content_type=KEY,
                                                 name="agent key", context=json.dumps(ctx),
                                                 content=""))
    return out, artifact_tokens.auth_of(db, out["issued"]["token_hash"])


def _invite(resource, **over):
    return grants_router.CreateGrantRequest(**{
        "resource_id": resource, "grantee_type": "invite", "target_entity_type": "email",
        "target_entity": "bob@example.test", "role": "editor", **over})


async def test_a_key_at_share_sends_an_invite_as_its_person_by_a_sealed_address(keyed):
    db, sent = keyed
    _, runs, _, _, _ = await _space(db)
    out, key = await _key(db, runs)
    stored = json.dumps(db.artifacts.versions_of(out["id"])[-1].get("context"))
    assert "sender" in stored and ADDRESS not in stored

    with acting_as(USER, principal_type="user"):
        made = await grants_router.grant_issue(db, key, _invite(runs))
    assert sent == [ADDRESS] and made["email_sent"] is True


async def test_the_invite_grants_no_more_than_the_key_may_do(keyed):
    db, _ = keyed
    _, runs, _, _, _ = await _space(db)
    _, key = await _key(db, runs)
    with acting_as(USER, principal_type="user"):
        made = await grants_router.grant_issue(db, key, _invite(runs))
    assert made["can_read"] is True
    assert not any(made[f] for f in ("can_create", "can_update", "can_delete", "can_evict"))


async def test_a_key_made_with_no_verified_address_sends_no_invite(keyed):
    db, sent = keyed
    _, runs, _, _, _ = await _space(db)
    out, key = await _key(db, runs, verified=False)
    assert "sender" not in json.dumps(db.artifacts.versions_of(out["id"])[-1].get("context"))
    with acting_as(USER, principal_type="user"), pytest.raises(HTTPException) as refused:
        await grants_router.grant_issue(db, key, _invite(runs))
    assert refused.value.status_code == 403 and "new Key" in refused.value.detail
    assert sent == []


async def test_a_key_at_share_makes_no_direct_grant(keyed):
    db, _ = keyed
    _, runs, _, _, _ = await _space(db)
    _, key = await _key(db, runs)
    with acting_as(USER, principal_type="user"), pytest.raises(HTTPException) as refused:
        await grants_router.grant_issue(db, key, grants_router.CreateGrantRequest(
            resource_id=runs, grantee_type="user", grantee_id="u-bob", can_read=True))
    assert refused.value.status_code == 403
