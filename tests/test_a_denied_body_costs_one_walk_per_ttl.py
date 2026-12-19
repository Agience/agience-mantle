"""A body a reader cannot open costs one walk of its cone per memo TTL, and one log line, not a
traceback (B-9063).

Prod: every Board listing tried the same four bodies its principal holds no read grant for, each
under up to three candidate principals, and each try walked the light cone and logged a full
traceback; about 150 listings a minute held Mantle at 150% CPU and a listing at 12 s.

`LightConeGrantVerifier` now remembers a target it found NOT visible for the memo's TTL, outside a
request's own `one_read()` scope as well as inside it. Only denials: a remembered denial can only
withhold, so a grant (which `invalidate` clears) opens the target at once, and a visible answer is
never kept, so an unlink or a deny takes effect on the next call.
"""
from __future__ import annotations

import logging

import pytest

from mantle.db import doc_boundary
from mantle.db import lattice_api as api
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant as GrantEntity
from mantle.search.mantle.oracle import GrantDenied, LightConeGrantVerifier
from mantle.services.acting_principal import KeyCustodyDenied

pytestmark = pytest.mark.usefixtures("content_keys")

OWNER, ALICE = "user-owner", "user-alice"


class _Clock:
    def __init__(self, t: float = 1_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture()
def db(tmp_path):
    store = api.open_database(str(tmp_path / "mantle-lattice.db"), origin="test-mantle")
    for c in ("open", "closed"):
        api.create_artifact(store, Artifact(id=c, name=c))
    api.create_grant(store, GrantEntity(id="g-open", resource_id="open", grantee_type=GrantEntity.GRANTEE_USER,
                                        grantee_id=ALICE, granted_by=OWNER, state=GrantEntity.STATE_ACTIVE,
                                        can_read=True))
    return store


def _counting(verifier):
    asked = []
    inner = verifier._resolve_visible

    def counted(requester_id, requester_type, wanted, action):
        asked.append(tuple(wanted))
        return inner(requester_id, requester_type, wanted, action)
    verifier._resolve_visible = counted
    return asked


def _reads(verifier, target):
    return verifier.authorized(requester_id=ALICE, requester_type="user", principal_id=target,
                               collection_id=target, action="read")


def test_a_denied_collection_is_walked_once_per_ttl_and_a_visible_one_every_time(db):
    clock = _Clock()
    verifier = LightConeGrantVerifier(db, clock=clock)
    asked = _counting(verifier)
    for _ in range(5):
        assert _reads(verifier, "closed") is False
    assert asked.count(("closed",)) == 1, asked
    for _ in range(3):
        assert _reads(verifier, "open") is True
    assert asked.count(("open",)) == 3, "a visible answer is never remembered"
    clock.t += 31
    assert _reads(verifier, "closed") is False
    assert asked.count(("closed",)) == 2, "the denial lapses with the TTL"


def test_a_new_grant_opens_a_remembered_denial_at_once(db):
    verifier = LightConeGrantVerifier(db, clock=_Clock())
    assert _reads(verifier, "closed") is False
    api.create_grant(db, GrantEntity(id="g-closed", resource_id="closed", grantee_type=GrantEntity.GRANTEE_USER,
                                     grantee_id=ALICE, granted_by=OWNER, state=GrantEntity.STATE_ACTIVE,
                                     can_read=True))
    verifier.invalidate(ALICE)
    assert _reads(verifier, "closed") is True


def test_ttl_zero_remembers_nothing(db):
    verifier = LightConeGrantVerifier(db, ttl_s=0)
    asked = _counting(verifier)
    for _ in range(3):
        assert _reads(verifier, "closed") is False
    assert asked.count(("closed",)) == 3


def test_a_body_this_reader_cannot_open_is_one_line_without_a_traceback(monkeypatch, caplog):
    def refuse(*_a, **_k):
        try:
            raise GrantDenied("holds no read grant")
        except GrantDenied as e:
            raise doc_boundary.ContentDecryptionError("could not open") from e
    monkeypatch.setattr("mantle.services.content_service.get_bytes_decrypted", refuse)
    raw = {"id": "a1", "content_ref": "cas/" + "ab" * 32, "collection_id": "closed", "created_by": OWNER}
    with caplog.at_level(logging.INFO, logger=doc_boundary.logger.name):
        doc_boundary._decrypt_body(raw, strict=False)
    assert raw["content"] == ""
    mine = [r for r in caplog.records if r.name == doc_boundary.logger.name]
    assert mine and all(r.exc_info is None for r in mine), [r.getMessage() for r in mine]
    assert all(r.levelno < logging.WARNING for r in mine)
    assert isinstance(doc_boundary._denied(_raised(refuse)), KeyCustodyDenied)


def _raised(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return e
