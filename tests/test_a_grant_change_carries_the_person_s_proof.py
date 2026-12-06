"""A direct grant change made here carries the person's proof to the authority.

`POST /grants/prepare` (and `/grants/{id}/prepare-revoke`) returns the entry the change would
make, with nothing written. The person proves that entry in their Origin session; the change is
sent again with the id and the proof, and the proof goes to the authority with the entry. The
authority takes the change only on a proof for that entry, unspent and unexpired; anything else
is refused, and a refused change is not written, in `record` and under threshold (`enforce`).
"""
from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from mantle.routers import grants_router
from mantle.routers.grants_router import CreateGrantRequest
from .test_grants_are_managed_through_mcp import (  # noqa: F401  (fixtures)
    CONTAINER, OWNER, READER, _allowed, _grant_ids, _receipt, _user, fresh_claims, ledger,
    refused_change, store)

pytestmark = pytest.mark.usefixtures("content_keys")


def _digest(entry: dict) -> str:
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


class _Authority:
    """Origin's co-signer as far as the proof goes: a grant entry is taken only on a proof issued
    for its digest, spent once, and not expired."""

    def __init__(self):
        self.entries, self.issued, self.spent = [], {}, set()

    def prove(self, entry: dict, *, expired: bool = False) -> str:
        token = f"proof-{len(self.issued)}"
        self.issued[token] = (_digest(entry), expired)
        return token

    def submit_entry(self, entry, *, credential, proof=None, compensates=None, batch=None):
        from mantle.clients.origin_key_share_client import AuthorityRefused

        token = (proof or {}).get("person")
        digest, expired = self.issued.get(token, (None, False))
        if token is None or digest != _digest(entry) or expired or token in self.spent:
            raise AuthorityRefused(403, "the grant change is not proved")
        self.spent.add(token)
        self.entries.append((entry, proof))
        n = len(self.entries)
        return {"seq": n, "entry_hash": "h" * 64, "signature": "sig", "kid": "origin-1",
                "head_seq": n, "outcome": "appended"}


def _body(**kw):
    return CreateGrantRequest(resource_id=CONTAINER, grantee_id=READER, **kw)


def _prepare(store):
    return asyncio.run(grants_router.prepare_grant_endpoint(_body(), _user(OWNER), store))


def _create(store, prepared, proof):
    return asyncio.run(grants_router.create_grant_endpoint(
        _body(grant_id=prepared["grant_id"], proof=proof), _user(OWNER), store))


def _refused(fn):
    with refused_change():
        fn()


MODES = ["record", "enforce"]


@pytest.mark.parametrize("mode", MODES)
def test_prepare_writes_nothing_and_names_the_entry_the_grant_makes(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    prepared = _prepare(store)
    assert prepared["entry"]["kind"] == "grant" and prepared["entry"]["grantee_id"] == READER
    assert list(_grant_ids(store)) == ["g-owner"] and authority.entries == []
    made = _create(store, prepared, authority.prove(prepared["entry"]))
    sent, proof = authority.entries[-1]
    assert sent == prepared["entry"] and made["id"] == prepared["grant_id"]
    assert proof == {"person": "proof-0"}


@pytest.mark.parametrize("mode", MODES)
def test_a_valid_proof_is_admitted(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    prepared = _prepare(store)
    made = _create(store, prepared, authority.prove(prepared["entry"]))
    assert _receipt(store, made["id"])["seq"] == 1 and _allowed(store, _user(READER))


@pytest.mark.parametrize("mode", MODES)
def test_a_proof_for_another_digest_is_refused(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    prepared = _prepare(store)
    other = dict(prepared["entry"], actions=["read", "admin"])
    _refused(lambda: _create(store, prepared, authority.prove(other)))
    assert list(_grant_ids(store)) == ["g-owner"] and not _allowed(store, _user(READER))


@pytest.mark.parametrize("mode", MODES)
def test_a_replayed_proof_is_refused(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    prepared = _prepare(store)
    proof = authority.prove(prepared["entry"])
    made = _create(store, prepared, proof)
    gone = asyncio.run(grants_router.prepare_revoke_endpoint(made["id"], _user(OWNER), store))
    _refused(lambda: asyncio.run(grants_router.revoke_grant(
        made["id"], _user(OWNER), store, grant_proof=proof)))
    assert gone["entry"]["state"] == "revoked" and _allowed(store, _user(READER))


@pytest.mark.parametrize("mode", MODES)
def test_an_expired_proof_is_refused(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    prepared = _prepare(store)
    _refused(lambda: _create(store, prepared, authority.prove(prepared["entry"], expired=True)))
    assert list(_grant_ids(store)) == ["g-owner"]


@pytest.mark.parametrize("mode", MODES)
def test_no_proof_is_refused(store, ledger, mode):
    ledger(_Authority(), mode)
    prepared = _prepare(store)
    _refused(lambda: _create(store, prepared, None))
    assert list(_grant_ids(store)) == ["g-owner"] and not _allowed(store, _user(READER))


@pytest.mark.parametrize("mode", MODES)
def test_a_proved_revoke_takes_the_grant_away(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    prepared = _prepare(store)
    made = _create(store, prepared, authority.prove(prepared["entry"]))
    gone = asyncio.run(grants_router.prepare_revoke_endpoint(made["id"], _user(OWNER), store))
    asyncio.run(grants_router.revoke_grant(made["id"], _user(OWNER), store,
                                           grant_proof=authority.prove(gone["entry"])))
    assert authority.entries[-1][0] == gone["entry"] and not _allowed(store, _user(READER))


def _made(store, authority, **kw):
    """A direct grant with `kw`, prepared, proved and sent."""
    prepared = asyncio.run(grants_router.prepare_grant_endpoint(_body(**kw), _user(OWNER), store))
    made = asyncio.run(grants_router.create_grant_endpoint(
        _body(grant_id=prepared["grant_id"], proof=authority.prove(prepared["entry"]), **kw),
        _user(OWNER), store))
    return prepared, made


@pytest.mark.parametrize("mode", MODES)
def test_a_proved_deny_takes_the_action_away_over_an_allow(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    _made(store, authority)
    assert _allowed(store, _user(READER))
    prepared, made = _made(store, authority, effect="deny")
    assert prepared["entry"]["effect"] == "deny" and made["effect"] == "deny"
    assert authority.entries[-1][0] == prepared["entry"]
    assert not _allowed(store, _user(READER))


@pytest.mark.parametrize("mode", MODES)
def test_a_proved_widening_past_what_the_issuer_holds_is_clamped(store, ledger, mode):
    """A proof says the person approved the change; it does not raise their authority. The owner
    here holds no evict, so a grant asking for it is made without it."""
    authority = ledger(_Authority(), mode)
    prepared, made = _made(store, authority, can_evict=True)
    assert "evict" not in prepared["entry"]["actions"] and not made["can_evict"]


@pytest.mark.parametrize("mode", MODES)
def test_a_grant_carries_evict_to_the_authority(store, ledger, mode):
    from mantle.db import lattice_api
    from mantle.entities.grant import Grant

    lattice_api.create_grant(store, Grant(
        id="g-owner-evict", resource_id=CONTAINER, grantee_type="user", grantee_id=OWNER,
        granted_by=OWNER, can_read=True, can_evict=True, state="active"))
    authority = ledger(_Authority(), mode)
    prepared, made = _made(store, authority, can_evict=True)
    assert "evict" in prepared["entry"]["actions"] and made["can_evict"] is True


def test_an_invite_is_never_a_deny(store):
    from fastapi import HTTPException

    body = CreateGrantRequest(resource_id=CONTAINER, grantee_type="invite", effect="deny")
    with pytest.raises(HTTPException) as refused:
        asyncio.run(grants_router.create_grant_endpoint(body, _user(OWNER), store))
    assert refused.value.status_code == 400


def _change(store, gid, proof, **kw):
    return asyncio.run(grants_router.change_grant_endpoint(
        gid, grants_router.ChangeGrantRequest(**kw), _user(OWNER), store, grant_proof=proof))


def _prepare_change(store, gid, **kw):
    return asyncio.run(grants_router.prepare_change_endpoint(
        gid, grants_router.ChangeGrantRequest(**kw), _user(OWNER), store))


@pytest.mark.parametrize("mode", MODES)
def test_a_proved_change_gives_the_actions_it_names(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    _, made = _made(store, authority)
    assert not _allowed(store, _user(READER), "update")
    prepared = _prepare_change(store, made["id"], can_update=True)
    assert prepared["entry"]["actions"] == ["read", "update"]
    assert not _allowed(store, _user(READER), "update"), "a prepare writes nothing"
    changed = _change(store, made["id"], authority.prove(prepared["entry"]), can_update=True)
    assert changed["can_update"] is True and authority.entries[-1][0] == prepared["entry"]
    assert _allowed(store, _user(READER), "update")


@pytest.mark.parametrize("mode", MODES)
def test_a_change_without_a_proof_is_refused_and_not_written(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    _, made = _made(store, authority)
    _refused(lambda: _change(store, made["id"], None, can_update=True))
    assert not _allowed(store, _user(READER), "update")


@pytest.mark.parametrize("mode", MODES)
def test_a_proved_change_past_what_the_issuer_holds_is_clamped(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    _, made = _made(store, authority)
    prepared = _prepare_change(store, made["id"], can_evict=True)
    assert "evict" not in prepared["entry"]["actions"]
    changed = _change(store, made["id"], authority.prove(prepared["entry"]), can_evict=True)
    assert not changed["can_evict"]


@pytest.mark.parametrize("mode", MODES)
def test_a_proved_change_sets_and_clears_the_expiry(store, ledger, mode):
    """The sharing dialog changes a grant's expiry at Mantle too: the entry names the new expiry,
    so Origin co-signs a later one as the widening it is, and `null` makes it not expire."""
    authority = ledger(_Authority(), mode)
    _, made = _made(store, authority, expires_at="2999-01-01T00:00:00Z")
    prepared = _prepare_change(store, made["id"], expires_at="2999-06-01T00:00:00Z")
    assert prepared["entry"]["expires_at"].startswith("2999-06-01T00:00:00")
    assert prepared["entry"]["actions"] == ["read"], "the actions are kept"
    changed = _change(store, made["id"], authority.prove(prepared["entry"]),
                      expires_at="2999-06-01T00:00:00Z")
    assert changed["expires_at"].startswith("2999-06-01") and authority.entries[-1][0] == prepared["entry"]
    cleared = _prepare_change(store, made["id"], expires_at=None)
    assert cleared["entry"]["expires_at"] is None
    changed = _change(store, made["id"], authority.prove(cleared["entry"]), expires_at=None)
    assert changed["expires_at"] is None and _allowed(store, _user(READER))


@pytest.mark.parametrize("mode", MODES)
def test_an_expiry_in_the_past_ends_the_grant(store, ledger, mode):
    authority = ledger(_Authority(), mode)
    _, made = _made(store, authority)
    prepared = _prepare_change(store, made["id"], expires_at="2001-01-01T00:00:00Z")
    _change(store, made["id"], authority.prove(prepared["entry"]), expires_at="2001-01-01T00:00:00Z")
    assert not _allowed(store, _user(READER))


def test_a_change_that_leaves_the_expiry_out_keeps_it(store, ledger):
    authority = ledger(_Authority(), "record")
    _, made = _made(store, authority, expires_at="2999-01-01T00:00:00Z")
    prepared = _prepare_change(store, made["id"], can_update=True)
    assert prepared["entry"]["expires_at"].startswith("2999-01-01")


def test_an_expiry_that_is_not_a_time_is_422(store, ledger):
    from fastapi import HTTPException

    authority = ledger(_Authority(), "record")
    _, made = _made(store, authority)
    with pytest.raises(HTTPException) as refused:
        _prepare_change(store, made["id"], expires_at="next tuesday")
    assert refused.value.status_code == 422
