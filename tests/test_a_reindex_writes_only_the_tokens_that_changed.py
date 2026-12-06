"""A lexical re-index writes only what changed: an artifact indexed again unchanged makes no index
write, and changing one word writes the entries of the tokens that word brings and strips the ones
it took away, nothing for the tokens that stayed; a store with no legacy whole-slot blob left reads
no slot per token. A search still finds the artifact by an old word it kept and by the new word,
and no longer by the word that left."""
from __future__ import annotations

from cryptography.fernet import Fernet

from mantle.search.mantle.oracle import FernetMasterKeyStore, OracleService
from mantle.search.mantle.sse.indexer import SseIndexer, _analyze_field
from mantle.search.mantle.sse.narrowing import TokenNarrower
from mantle.search.mantle.sse.sqlite_stores import SqlitePostingStore

from .test_a_search_over_many_collections_reads_its_postings_in_batches import (
    OWNER, _OwnerOnly, _request)

BEFORE = ("the expedition crossed a frozen glacier at dawn and the guides marked a safe route "
          "through crevasses toward the northern ridge before the storm")
AFTER = BEFORE.replace("glacier", "moraine")


class _Writes(SqlitePostingStore):
    def __init__(self, path):
        super().__init__(path)
        self.added: list = []
        self.stripped = 0
        self.slot_reads = 0

    def get_posting(self, *a, **k):
        self.slot_reads += 1
        return super().get_posting(*a, **k)

    def add_entry(self, principal_id, blind_token, artifact_id, collection_id, blob):
        self.added.append(blind_token)
        return super().add_entry(principal_id, blind_token, artifact_id, collection_id, blob)

    def delete_entry(self, *a, **k):
        self.stripped += 1
        return super().delete_entry(*a, **k)


def _world(tmp_path):
    oracle = OracleService(FernetMasterKeyStore(Fernet(Fernet.generate_key())),
                           grant_verifier=_OwnerOnly())
    store = _Writes(str(tmp_path / "postings.db"))
    return oracle, store, SseIndexer(oracle, store)


def _index(indexer, text):
    return indexer.index_artifact(OWNER, "c-1", "a-1", {"content": text}, _request("update"))


def _found(oracle, store, word):
    stems = _analyze_field(word)[1]
    found = TokenNarrower(oracle, store).ids_for_stems(stems, [(OWNER, "c-1")], _request("read"),
                                                       is_phrase=False)
    return "a-1" in set(found)


def test_an_unchanged_reindex_writes_nothing(tmp_path):
    oracle, store, indexer = _world(tmp_path)
    tokens = _index(indexer, BEFORE)
    assert len(store.added) == tokens > 20
    store.added.clear()
    assert _index(indexer, BEFORE) == tokens
    assert store.added == [] and store.stripped == 0
    assert store.slot_reads == 0, "a store with no legacy slot reads none per token"


def test_one_changed_word_writes_only_its_own_tokens(tmp_path):
    oracle, store, indexer = _world(tmp_path)
    first = _index(indexer, BEFORE)
    store.added.clear()
    _index(indexer, AFTER)
    # The new word brings its term and the two bigrams it sits in; the old word's three go.
    assert 0 < len(store.added) <= 3, len(store.added)
    assert 0 < store.stripped <= 3
    assert len(store.added) < first // 5
    assert _found(oracle, store, "moraine") and _found(oracle, store, "expedition")
    assert not _found(oracle, store, "glacier")
