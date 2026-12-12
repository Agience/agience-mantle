"""A search reads the legacy posting layout only for the owners that still hold it.

A query asks one token per collection, field and term, and nearly every one misses: on prod 59,148
probes, 600 hits. Each miss was looked up a second time in the layout written before entries, for
every owner, so a search over 4,929 collections read the store twice over. That second round now
covers only the owners with legacy postings left (`has_legacy_postings`), and an owner with none
reads nothing more, on the cross-owner read and on one owner's read alike.
"""
from __future__ import annotations

from mantle.search.mantle.sse.narrowing import TokenNarrower
from mantle.search.mantle.sse.sqlite_stores import SqlitePostingStore

from .test_a_cold_search_reads_its_contexts_in_batches import _cold_world
from .test_a_hyphenated_word_is_found_by_its_parts import _found
from .test_a_search_over_many_collections_reads_its_postings_in_batches import (
    OWNER, _request, _world,
)


def _legacy_reads(monkeypatch, holds):
    """Record each cross-owner legacy read; `holds(principal_id)` says who holds legacy postings."""
    reads, asked = [], []
    real = SqlitePostingStore.get_postings_across

    def across(self, pairs):
        pairs = list(pairs)
        reads.append(pairs)
        return real(self, pairs)

    def has_legacy(self, principal_id):
        asked.append(principal_id)
        return holds(principal_id, asked)

    monkeypatch.setattr(SqlitePostingStore, "get_postings_across", across)
    monkeypatch.setattr(SqlitePostingStore, "has_legacy_postings", has_legacy)
    return reads, asked


async def test_owners_with_no_legacy_postings_are_read_once(tmp_path, monkeypatch):
    db, notes = await _cold_world(tmp_path, monkeypatch)
    reads, asked = _legacy_reads(monkeypatch, lambda p, asked: False)
    assert set(notes) <= await _found(db, "driftwood")
    assert len(set(asked)) > 1, "the search read across several owners"
    assert reads == [], "no legacy read for owners that hold none"


async def test_the_legacy_round_covers_only_the_owners_that_hold_it(tmp_path, monkeypatch):
    db, notes = await _cold_world(tmp_path, monkeypatch)
    reads, asked = _legacy_reads(monkeypatch, lambda p, asked: p == asked[0])
    assert set(notes) <= await _found(db, "driftwood")
    assert len(reads) == 1 and reads[0], reads
    assert {principal for principal, _token in reads[0]} == {asked[0]}


def test_one_owner_with_no_legacy_postings_is_read_in_one_statement(tmp_path):
    oracle, store, with_glacier = _world(tmp_path, 12)
    found = TokenNarrower(oracle, store).ids_for_stems(
        ["glacier"], [(OWNER, "c-%d" % i) for i in range(12)], _request("read"), is_phrase=False)
    assert set(found) == with_glacier
    assert store.single == 0, "no token goes back to the store on its own"
    assert store.batched == 1, "the entries, and no legacy read: %d batched reads" % store.batched
