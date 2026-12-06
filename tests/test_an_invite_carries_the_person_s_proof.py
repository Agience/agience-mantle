"""An invite made and closed here carries the person's proof to the authority.

`POST /grants/prepare` with `grantee_type: invite` returns the entry the invite would make and its
id, with nothing written. The invite's claim token comes from that id under the node's key, so the
entry carries its hash before the token is shown. The person proves the entry in their Origin
session, and the invite is sent again with the id and the proof; only then is it written and its
claim token shown. A missing, replayed, expired or mismatched proof is refused and nothing is
written, in `record` and under threshold (`enforce`). The invite is closed the same way, through
`prepare-revoke`.
"""
from __future__ import annotations

import asyncio

import pytest

from mantle.db.lattice_api import get_grant_by_id
from mantle.entities.grant import Grant as GrantEntity
from mantle.routers import grants_router
from mantle.routers.grants_router import CreateGrantRequest
from mantle.services import grant_service
from mantle.services.dependencies import AuthContext
from .test_a_grant_change_carries_the_person_s_proof import _Authority
from .test_grants_are_managed_through_mcp import (  # noqa: F401  (fixtures)
    CONTAINER, OWNER, ledger, refused_change, store)

pytestmark = pytest.mark.usefixtures("content_keys")

MODES = ["record", "enforce"]
INVITEE = "invitee@example.test"


def _inviter() -> AuthContext:
    auth = AuthContext(principal_id=OWNER, principal_type="user", user_id=OWNER)
    auth.email, auth.email_verified = "owner@example.test", True
    return auth


def _body(**kw):
    return CreateGrantRequest(resource_id=CONTAINER, grantee_type="invite", role="viewer",
                              target_entity=INVITEE, target_entity_type="email", **kw)


def _prepare(store):
    return asyncio.run(grants_router.prepare_grant_endpoint(_body(), _inviter(), store))


def _create(store, prepared, proof):
    return asyncio.run(grants_router.create_grant_endpoint(
        _body(grant_id=prepared["grant_id"], proof=proof), _inviter(), store))


def _written(store, grant_id) -> bool:
    return get_grant_by_id(store, grant_id) is not None


def _refused(fn):
    with refused_change():
        fn()


@pytest.mark.parametrize("mode", MODES)
def test_prepare_writes_nothing_and_the_proved_invite_is_the_prepared_entry(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    prepared = _prepare(store)
    entry = prepared["entry"]
    assert entry["grantee_type"] == "invite" and entry["target"]["kind"] == "email"
    assert "claim_token" not in prepared and not _written(store, prepared["grant_id"])
    assert authority.entries == []

    made = _create(store, prepared, authority.prove(entry))
    sent, proof = authority.entries[-1]
    assert sent == entry and proof == {"person": "proof-0"}
    assert made["id"] == prepared["grant_id"] and _written(store, made["id"])
    assert grant_service.hash_token(made["claim_token"]) == entry["grantee_id"]
    assert made["claim_token"] == grant_service.prepared_claim_token(made["id"])


def test_a_prepared_token_is_the_id_s_alone_and_not_one_the_caller_can_read(store):
    first, second = (grant_service.prepared_claim_token(g) for g in ("g-1", "g-2"))
    assert first == grant_service.prepared_claim_token("g-1") and first != second
    assert "g-1" not in first


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("how", ["missing", "mismatched", "expired", "replayed"])
def test_an_invite_without_a_good_proof_is_refused_and_not_written(store, ledger, mode, how):
    authority = ledger(_Authority(), mode)
    if how == "replayed":
        spent = _prepare(store)
        proof = authority.prove(spent["entry"])
        _create(store, spent, proof)
    prepared = _prepare(store)
    proof = {"missing": lambda: None,
             "mismatched": lambda: authority.prove(dict(prepared["entry"], actions=["read",
                                                                                     "admin"])),
             "expired": lambda: authority.prove(prepared["entry"], expired=True),
             "replayed": lambda: proof}[how]()
    _refused(lambda: _create(store, prepared, proof))
    assert not _written(store, prepared["grant_id"])


@pytest.mark.parametrize("mode", MODES)
def test_an_invite_is_closed_on_the_person_s_proof(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    prepared = _prepare(store)
    made = _create(store, prepared, authority.prove(prepared["entry"]))
    gone = asyncio.run(grants_router.prepare_revoke_endpoint(made["id"], _inviter(), store))
    assert gone["entry"]["state"] == "revoked" and gone["entry"]["grantee_type"] == "invite"
    _refused(lambda: asyncio.run(grants_router.revoke_grant(made["id"], _inviter(), store,
                                                            grant_proof=None)))
    assert get_grant_by_id(store, made["id"]).state == GrantEntity.STATE_ACTIVE
    asyncio.run(grants_router.revoke_grant(made["id"], _inviter(), store,
                                           grant_proof=authority.prove(gone["entry"])))
    assert authority.entries[-1][0] == gone["entry"]
    assert get_grant_by_id(store, made["id"]).state == GrantEntity.STATE_REVOKED


# An invite Origin mails: its address reaches Mantle only as Origin digests it (review 19).

def _by_digest(**kw):
    from mantle.db import reach_journal
    return CreateGrantRequest(resource_id=CONTAINER, grantee_type="invite", role="viewer",
                              target_entity_type="email",
                              target_digest=reach_journal.target_digest("email", INVITEE), **kw)


def test_an_invite_by_digest_holds_no_address_and_sends_no_mail(store, ledger, monkeypatch):
    from mantle.db import reach_journal
    authority = ledger(_Authority(), "enforce")
    mailed = []
    monkeypatch.setattr(grant_service, "send_invite_email", lambda *a, **k: mailed.append(a) or True)
    prepared = asyncio.run(grants_router.prepare_grant_endpoint(_by_digest(), _inviter(), store))
    digest = reach_journal.target_digest("email", INVITEE)
    assert prepared["entry"]["target"] == {"kind": "email", "digest": digest}
    made = asyncio.run(grants_router.create_grant_endpoint(
        _by_digest(grant_id=prepared["grant_id"], proof=authority.prove(prepared["entry"])),
        _inviter(), store))
    assert made["email_sent"] is False and mailed == []
    held = get_grant_by_id(store, made["id"])
    assert held.target_entity is None and held.target_digest == digest
    # Closed through Mantle, its entry names the same target.
    gone = asyncio.run(grants_router.prepare_revoke_endpoint(made["id"], _inviter(), store))
    assert gone["entry"]["target"] == prepared["entry"]["target"]


def test_an_invite_by_digest_is_claimed_only_by_its_address_and_not_once_revoked(store, ledger):
    authority = ledger(_Authority(), "enforce")
    prepared = asyncio.run(grants_router.prepare_grant_endpoint(_by_digest(), _inviter(), store))
    made = asyncio.run(grants_router.create_grant_endpoint(
        _by_digest(grant_id=prepared["grant_id"], proof=authority.prove(prepared["entry"])),
        _inviter(), store))
    token = made["claim_token"]
    with pytest.raises(grant_service.InviteIdentityMismatch):
        grant_service.claim_invite(store, "u-other", token, claimant_email="other@example.test")
    gone = asyncio.run(grants_router.prepare_revoke_endpoint(made["id"], _inviter(), store))
    asyncio.run(grants_router.revoke_grant(made["id"], _inviter(), store,
                                           grant_proof=authority.prove(gone["entry"])))
    with pytest.raises(grant_service.InviteClaimError):
        grant_service.claim_invite(store, "u-invitee", token, claimant_email=INVITEE)


@pytest.mark.parametrize("bad", [dict(target_digest="nothex"),
                                 dict(target_entity=INVITEE, target_digest="a" * 64)])
def test_a_malformed_digest_or_one_beside_an_address_is_refused(store, bad):
    from fastapi import HTTPException
    body = CreateGrantRequest(resource_id=CONTAINER, grantee_type="invite", role="viewer",
                              target_entity_type="email", **bad)
    with pytest.raises(HTTPException) as got:
        asyncio.run(grants_router.prepare_grant_endpoint(body, _inviter(), store))
    assert got.value.status_code == 400


def test_an_invite_by_digest_is_claimed_by_its_own_address(store, ledger):
    authority = ledger(_Authority(), "enforce")
    prepared = asyncio.run(grants_router.prepare_grant_endpoint(_by_digest(), _inviter(), store))
    made = asyncio.run(grants_router.create_grant_endpoint(
        _by_digest(grant_id=prepared["grant_id"], proof=authority.prove(prepared["entry"])),
        _inviter(), store))
    held = get_grant_by_id(store, made["id"])
    # The claimant's verified address matches, however it is cased or spaced; another does not.
    grant_service._verify_target_match(store, "u-invitee", held, " Invitee@Example.test ")
    with pytest.raises(grant_service.InviteIdentityMismatch):
        grant_service._verify_target_match(store, "u-other", held, "other@example.test")
    with pytest.raises(grant_service.InviteIdentityMismatch):
        grant_service._verify_target_match(store, "u-none", held, "")


@pytest.mark.parametrize("asked,actions", [
    (dict(can_read=True), ["read"]),
    (dict(can_read=True, can_update=True), ["read", "update"]),
])
def test_an_invite_grants_the_actions_asked_where_no_role_names_them(store, asked, actions):
    """Actions a role grants exactly make that role's invite; others are made as asked, never
    as another role's."""
    from mantle.db import reach_journal
    body = CreateGrantRequest(resource_id=CONTAINER, grantee_type="invite",
                              target_entity_type="email",
                              target_digest=reach_journal.target_digest("email", INVITEE), **asked)
    prepared = asyncio.run(grants_router.prepare_grant_endpoint(body, _inviter(), store))
    assert prepared["entry"]["actions"] == actions
