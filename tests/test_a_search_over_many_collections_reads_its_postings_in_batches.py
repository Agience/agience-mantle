"""A search's narrowing reads a reader's postings in a few batched statements, whatever the number
of collections it reaches.

Postings are keyed per collection, so a query asks one token per collection, field and term. Read
one at a time (a second read for each miss), a reader of thousands of collections made tens of
thousands of store reads per search and held it for minutes. The store's batched reads take them
in a handful of statements, and the answer is the same.
"""
from __future__ import annotations

import pytest
from cryptography.fernet import Fernet

from mantle.search.mantle.oracle import (
    FernetMasterKeyStore, KeyPurpose, KeyRequest, OracleService,
)
from mantle.search.mantle.sse.indexer import SseIndexer
from mantle.search.mantle.sse.narrowing import TokenNarrower
from mantle.search.mantle.sse.sqlite_stores import SqlitePostingStore

OWNER = "p-owner"


def _act(principal_id, principal_type):
    from mantle.services.acting_principal import ActingPrincipal, set_acting_principal
    set_acting_principal(ActingPrincipal(principal_id=principal_id, principal_type=principal_type,
                                         source="many-collections-test"))


def _request(action):
    _act(OWNER, "principal")
    return KeyRequest(requester_id=OWNER, purpose=KeyPurpose.SELF, requester_type="principal",
                      action=action)


class _OwnerOnly:
    def authorized(self, *, requester_id, requester_type, principal_id, collection_id, action,
                   **_kw):
        return requester_id == principal_id


class _Counting(SqlitePostingStore):
    def __init__(self, path):
        super().__init__(path)
        self.single = 0
        self.batched = 0

    def get_entries(self, *a, **k):
        self.single += 1
        return super().get_entries(*a, **k)

    def get_posting(self, *a, **k):
        self.single += 1
        return super().get_posting(*a, **k)

    def get_entries_many(self, *a, **k):
        self.batched += 1
        return super().get_entries_many(*a, **k)

    def get_postings_many(self, *a, **k):
        self.batched += 1
        return super().get_postings_many(*a, **k)


def _world(tmp_path, n):
    oracle = OracleService(FernetMasterKeyStore(Fernet(Fernet.generate_key())),
                           grant_verifier=_OwnerOnly())
    store = _Counting(str(tmp_path / ("postings-%d.db" % n)))
    indexer = SseIndexer(oracle, store)
    with_glacier = set()
    for i in range(n):
        text = "a slow glacier carved the valley" if i % 7 == 0 else "a quiet harbour at dawn"
        if i % 7 == 0:
            with_glacier.add("a-%d" % i)
        indexer.index_artifact(OWNER, "c-%d" % i, "a-%d" % i, {"content": text}, _request("update"))
    store.single = store.batched = 0
    return oracle, store, with_glacier


@pytest.mark.parametrize("n", [12, 60])
def test_the_reads_do_not_grow_with_the_collections(tmp_path, n):
    oracle, store, with_glacier = _world(tmp_path, n)
    narrower = TokenNarrower(oracle, store)
    pairs = [(OWNER, "c-%d" % i) for i in range(n)]
    found = narrower.ids_for_stems(["glacier"], pairs, _request("read"), is_phrase=False)
    assert set(found) == with_glacier
    assert store.single == 0, "no token is read on its own"
    assert store.batched <= 2, store.batched


def test_a_phrase_is_answered_the_same_from_the_batched_reads(tmp_path):
    oracle, store, with_glacier = _world(tmp_path, 30)
    narrower = TokenNarrower(oracle, store)
    pairs = [(OWNER, "c-%d" % i) for i in range(30)]
    found = narrower.ids_for_stems(["slow", "glacier"], pairs, _request("read"), is_phrase=True)
    assert set(found) == with_glacier
    assert all(c.bigrams == 1 for c in found.values())
    assert store.single == 0


def test_a_store_without_batched_reads_gives_the_same_answer(tmp_path):
    oracle, store, with_glacier = _world(tmp_path, 14)

    class Plain:
        def __init__(self, inner):
            self.inner = inner

        def get_entries(self, *a):
            return self.inner.get_entries(*a)

        def get_posting(self, *a):
            return self.inner.get_posting(*a)

    narrower = TokenNarrower(oracle, Plain(store))
    pairs = [(OWNER, "c-%d" % i) for i in range(14)]
    found = narrower.ids_for_stems(["glacier"], pairs, _request("read"), is_phrase=False)
    assert set(found) == with_glacier


def test_a_reader_of_thousands_of_collections_finds_the_oldest_hit_in_seconds(tmp_path):
    """Every collection is read, the oldest included, with no cap on how many, and the first
    search over two thousand of them answers well inside the 10 s a client waits."""
    import time

    n = 2000
    oracle, store, with_glacier = _world(tmp_path, n)
    narrower = TokenNarrower(oracle, store)
    pairs = [(OWNER, "c-%d" % i) for i in range(n)]
    started = time.monotonic()
    found = narrower.ids_for_stems(["glacier", "valley"], pairs, _request("read"), is_phrase=False)
    took = time.monotonic() - started
    assert "a-0" in found, "the oldest collection's hit is found"
    assert set(found) == with_glacier
    assert took < 10.0, took
    assert store.single == 0 and store.batched <= 2
