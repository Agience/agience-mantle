"""A node with no Mantle signing key writes its Add seals with the MAC binding alone. Opening the
collection key again finds that seal matching what the key derives, so it stands: no ALARM, and
no write on every open. The missing key is said once. A seal that really differs still alarms and
is repaired."""
# ruff: noqa: F811
from __future__ import annotations

import logging

from mantle.search.mantle import oracle as o
from mantle.services import peer_signing
from mantle.services.acting_principal import acting_as

from .test_add_does_not_carry_read import OWNER, _inbox, node  # noqa: F401
from .test_review17_the_add_seal_is_bound_to_its_collection_key import _plant


def _no_signing_key(monkeypatch):
    def refuse(_data):
        raise RuntimeError("no Mantle signing key")
    monkeypatch.setattr(peer_signing, "sign_bytes", refuse)


def _open(oracle, inbox):
    oracle.evict()
    with acting_as(OWNER, principal_type="user"):
        return oracle.get_or_create_collection_key(inbox, inbox, o.KeyRequest(
            requester_id=OWNER, purpose=o.KeyPurpose.GRANT, action="read"))


def test_a_matching_unsigned_seal_stands_with_no_alarm_and_no_write(node, monkeypatch, caplog):
    db, oracle = node
    _no_signing_key(monkeypatch)
    inbox = _inbox(db)
    _open(oracle, inbox)
    seal = db.artifacts.get_artifact(f"add-seal:{inbox}")
    assert seal and not seal["context"].get("sig")
    writes = []
    put = db.artifacts.put_artifact
    monkeypatch.setattr(db.artifacts, "put_artifact",
                        lambda a, *x, **k: (writes.append(a.get("id")), put(a, *x, **k))[1])
    caplog.set_level(logging.WARNING)
    _open(oracle, inbox)
    _open(oracle, inbox)
    assert f"add-seal:{inbox}" not in writes
    assert not [r for r in caplog.records if "ALARM" in r.getMessage()]


def test_a_seal_that_differs_still_alarms_and_is_repaired(node, monkeypatch, caplog):
    db, oracle = node
    _no_signing_key(monkeypatch)
    inbox = _inbox(db)
    _open(oracle, inbox)
    planted = _plant(db, inbox, mac="AAAA")
    caplog.set_level(logging.ERROR)
    _open(oracle, inbox)
    assert [r for r in caplog.records if "ALARM" in r.getMessage()]
    import base64
    assert db.artifacts.get_artifact(f"add-seal:{inbox}")["context"]["public"] != \
        base64.b64encode(planted).decode("ascii")
