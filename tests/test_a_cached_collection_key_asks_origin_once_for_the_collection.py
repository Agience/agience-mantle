"""A cached collection key opens a collection's artifacts on one verdict from Origin, not one per
artifact (`ThresholdMasterKeyStore.verdict`).

Origin releases a collection's key to a requester whose walk reaches the collection, for every
artifact in it, so that one verdict covers them. A requester Origin refuses for the collection (a
job's delegation, a grant on one artifact) is asked about each artifact, once each. Expired
verdicts are dropped as new ones are remembered.
"""
from __future__ import annotations

import pytest

from mantle.clients.origin_key_share_client import AuthorityRefused
from mantle.search.mantle import threshold_custody as tc
from mantle.search.mantle.threshold_custody import ShareRefused, ThresholdMasterKeyStore
from mantle.services.acting_principal import ForwardedCredential, acting_as


class _Origin:
    def __init__(self, reaches_collection=True):
        self.reaches_collection = reaches_collection
        self.asked = []

    def get_share(self, principal_id, *, credential, collection_id=None, artifact_id=None):
        self.asked.append(artifact_id)
        if artifact_id is None and not self.reaches_collection:
            raise AuthorityRefused(403, "the credential's subject does not reach this collection")
        return {"share": "x"}


class _NoRows:
    class artifacts:
        @staticmethod
        def get_artifact(_id):
            return None


def _store(origin, monkeypatch):
    monkeypatch.setattr(tc, "share_credential", lambda *a, **k: "credential")
    store = ThresholdMasterKeyStore.__new__(ThresholdMasterKeyStore)
    store._custodian = origin
    store._db_factory = _NoRows
    return store


def _open(store, n):
    with acting_as("alice", principal_type="user", source="request",
                   credential=ForwardedCredential("token")):
        for i in range(n):
            store.verdict("ck:C1", collection_id="C1", artifact_id="a-%d" % i)


def test_a_reader_of_the_collection_is_asked_once_for_all_its_artifacts(monkeypatch):
    origin = _Origin()
    _open(_store(origin, monkeypatch), 500)
    assert origin.asked == [None]


def test_a_requester_refused_the_collection_is_asked_once_per_artifact(monkeypatch):
    origin = _Origin(reaches_collection=False)
    store = _store(origin, monkeypatch)
    _open(store, 3)
    _open(store, 3)
    assert origin.asked == [None, "a-0", "a-1", "a-2"]


def test_a_refusal_for_the_artifact_still_refuses(monkeypatch):
    class _RefusesAll(_Origin):
        def get_share(self, principal_id, **k):
            self.asked.append(k.get("artifact_id"))
            raise AuthorityRefused(403, "no reach")

    store = _store(_RefusesAll(), monkeypatch)
    with pytest.raises(ShareRefused):
        _open(store, 1)


def test_expired_verdicts_are_dropped_as_new_ones_are_remembered(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    store = _store(_Origin(), monkeypatch)
    monkeypatch.setattr(store, "VERDICT_SWEEP_AT", 4)
    with acting_as("alice", principal_type="user", source="request",
                   credential=ForwardedCredential("token")):
        for i in range(4):
            store._remember_verdict("ck:C%d" % i, {"collection_id": "C%d" % i})
        clock[0] += store.VERDICT_TTL_S + 1
        store._remember_verdict("ck:new", {"collection_id": "new"})
    assert [k[2] for k in store._verdicts] == ["ck:new"]
