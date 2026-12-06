"""A grant key's authority is resolved once per reach generation, not rebuilt on every request.

Resolving a key narrows each of its grants to what the issuer holds now, which reads the issuer's
grants for every action. Two requests with the same key at an unchanged reach generation make that
reading once: the second answer is the first, read again from memory. A grant write moves the
generation, so a deny put on the issuer reaches the key at its next request, and a grant the
answer was read from that expires ends it too.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.services import grant_key_service, grant_service

from .test_a_grant_key_carries_its_issuer_s_denies import world  # noqa: F401  (fixture)
from .test_there_is_no_promotion_state import OTHER, USER


def _counting(monkeypatch):
    calls = []
    real = grant_service.effective_flags

    def counted(db, user_id, resource_id):
        calls.append((user_id, resource_id))
        return real(db, user_id, resource_id)

    monkeypatch.setattr(grant_service, "effective_flags", counted)
    return calls


def _flags(grants):
    return sorted((g.resource_id, g.can_read, g.can_update) for g in grants)


async def test_the_second_request_reads_no_issuer_grants(world, monkeypatch):  # noqa: F811
    db, board, _ids, root = world
    calls = _counting(monkeypatch)
    first = grant_key_service.resolve(db, root)
    assert calls, "the first request narrows the key to its issuer"
    calls.clear()
    second = grant_key_service.resolve(db, root)
    assert calls == []
    assert _flags(second) == _flags(first)
    second[0].can_read = False                       # a caller's copy is its own
    assert grant_key_service.resolve(db, root)[0].can_read is True


async def test_a_deny_on_the_issuer_reaches_the_key_at_its_next_request(world, monkeypatch):  # noqa: F811
    db, board, _ids, root = world
    assert grant_key_service.resolve(db, root)[0].can_read is True
    la.create_grant(db, Grant(resource_id=board, grantee_type="user", grantee_id=OTHER,
                              granted_by=USER, can_read=True, effect=Grant.EFFECT_DENY))
    calls = _counting(monkeypatch)
    assert grant_key_service.resolve(db, root)[0].can_read is False
    assert calls, "a grant write moved the generation, so the key was read again"


async def test_an_expired_grant_ends_the_answer(world, monkeypatch):  # noqa: F811
    db, board, _ids, root = world
    soon = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    la.create_grant(db, Grant(resource_id=board, grantee_type="user", grantee_id=OTHER,
                              granted_by=USER, can_update=True, expires_at=soon))
    grant_key_service.resolve(db, root)
    calls = _counting(monkeypatch)
    later = datetime.now(timezone.utc).timestamp() + 2 * 3600
    monkeypatch.setattr(grant_key_service.time, "time", lambda: later)
    grant_key_service.resolve(db, root)
    assert calls, "an answer read from a grant that has expired is not served"
