"""A search right after a start opens its collections' keys side by side, not one after another.

Under threshold custody a collection key that is not cached is a round trip to Origin for its
share. A process that has just started, or whose key cache has passed its time-to-live, holds
none, and a search opened its keys one after another: on prod, the operator's first search after
a start spent 16 s there while the same search warm answered at once. The search now opens them
side by side, `KEY_OPEN_CONCURRENCY` at a time (`OracleService.open_collection_keys`), and the
opens that check each key find it cached.

The store here charges each key read the cost of a round trip, as Origin does, and the search
starts with every key out of the cache, as a node that has just started does.
"""
from __future__ import annotations

import threading
import time

from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.search.mantle import oracle as O
from mantle.search.mantle import wiring
from mantle.search.mantle.oracle import LightConeGrantVerifier
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_hyphenated_word_is_found_by_its_parts import _found, _note
from .test_there_is_no_promotion_state import USER, real_node

COLLECTIONS = 16           # under the recall's default page of hits
#: What one key read costs: a round trip to Origin for its share.
ROUND_TRIP = 0.08


class _Costed:
    """The node's key store, each read charged a round trip, counting how many run at once."""

    #: Each read is a round trip, as threshold custody's is.
    round_trips = True

    def __init__(self, inner):
        self._inner, self._lock = inner, threading.Lock()
        self.reads, self.at_once, self.most_at_once = 0, 0, 0

    def get_scoped(self, principal_id, **scope):
        with self._lock:
            self.reads += 1
            self.at_once += 1
            self.most_at_once = max(self.most_at_once, self.at_once)
        try:
            time.sleep(ROUND_TRIP)
            inner = getattr(self._inner, "get_scoped", None)
            return inner(principal_id, **scope) if inner else self._inner.get(principal_id)
        finally:
            with self._lock:
                self.at_once -= 1

    def get(self, principal_id):
        return self.get_scoped(principal_id)

    def __getattr__(self, name):
        return getattr(self._inner, name)


async def _cold_world(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    oracle = wiring._build_oracle()
    monkeypatch.setattr(oracle, "_verifier", LightConeGrantVerifier(db))
    with acting_as(USER, principal_type="user"):
        homes = [ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE,
                                     name="Collection %d" % i).id for i in range(COLLECTIONS)]
    notes = [await _note(db, h, "Note %d" % i, "driftwood marker %d" % i)
             for i, h in enumerate(homes)]
    costed = _Costed(oracle._store)
    monkeypatch.setattr(oracle, "_store", costed)
    oracle.evict()                     # every key out of the cache: a node that has just started
    oracle.forget_cache()
    return db, notes, costed


async def test_a_cold_search_finds_every_note_and_opens_its_keys_side_by_side(tmp_path,
                                                                             monkeypatch):
    db, notes, costed = await _cold_world(tmp_path, monkeypatch)
    t0 = time.perf_counter()
    found = await _found(db, "driftwood")
    took = time.perf_counter() - t0
    assert set(notes) <= found
    assert costed.most_at_once > 1, "the keys were opened one after another"
    one_by_one = COLLECTIONS * ROUND_TRIP
    assert took < one_by_one / 2, (
        "a cold search took %.2f s; its %d keys one after another cost %.2f s"
        % (took, COLLECTIONS, one_by_one))


async def test_at_most_the_bound_is_asked_of_origin_at_once(tmp_path, monkeypatch):
    db, notes, costed = await _cold_world(tmp_path, monkeypatch)
    monkeypatch.setattr(O, "KEY_OPEN_CONCURRENCY", 4)
    found = await _found(db, "driftwood")
    assert set(notes) <= found
    assert 1 < costed.most_at_once <= 4, costed.most_at_once


async def test_a_warm_search_asks_origin_for_no_key(tmp_path, monkeypatch):
    db, notes, costed = await _cold_world(tmp_path, monkeypatch)
    await _found(db, "driftwood")
    costed.reads = 0
    found = await _found(db, "driftwood")
    assert set(notes) <= found
    assert costed.reads == 0, costed.reads
