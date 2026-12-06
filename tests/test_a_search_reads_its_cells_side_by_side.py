"""A search reads its cells side by side, not one after another.

A search over many collections read and decrypted one cell at a time, so it cost the sum of its cells.
It now reads them at most `CELL_LOAD_CONCURRENCY` at once (`MantleQueryEngine._load_cells`) and scores
each as it arrives, in the same order as before, so the hits and their order are the serial path's.

The store here charges each cell read a fixed delay, as a store whose reads are round trips does.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from mantle.search.mantle import MantleIndexer, MantleQueryEngine
from mantle.search.mantle import engine as E
from mantle.search.mantle.stores import InMemoryCellStore

from .helpers import make_oracle, req, self_request

CELLS = 8
#: What one cell read costs.
DELAY = 0.1


@pytest.fixture(autouse=True)
def _live_anchorset():
    """One anchor, so each collection's chunks sit in one cell and a search reads one cell per collection."""
    from mantle.search.anchors import store
    from mantle.search.anchors.anchorset import AnchorSet
    from mantle.search.anchors.repo import InMemoryAnchorRepo

    store.set_anchor_repo(InMemoryAnchorRepo())
    aset = AnchorSet("hf:test@1.0", 16)
    aset.add_text("anchor-0", np.ones(16, dtype=np.float32))
    store.save_live_anchorset(aset)
    yield
    store.set_anchor_repo(None)


class _Slow:
    """The cell store, each read charged DELAY, counting how many run at once and which cells were read."""

    def __init__(self, inner):
        self._inner, self._lock = inner, threading.Lock()
        self.at_once, self.most_at_once, self.read = 0, 0, set()

    def get(self, *a, **k):
        with self._lock:
            self.at_once += 1
            self.most_at_once = max(self.most_at_once, self.at_once)
            self.read.add(repr((a, sorted(k.items()))))
        try:
            time.sleep(DELAY)
            return self._inner.get(*a, **k)
        finally:
            with self._lock:
                self.at_once -= 1

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _vec(seed):
    return np.random.default_rng(seed).standard_normal(16).tolist()


def _world():
    oracle, cells = make_oracle(), InMemoryCellStore()
    indexer = MantleIndexer(oracle, cells)
    for i in range(CELLS):
        # Each collection holds one chunk shared by every collection (equal scores, so the order of the
        # ties is the order the cells were scored in) and one of its own.
        chunks = [{"artifact_id": "same-%d" % i, "chunk_id": 0, "embedding": _vec(99)},
                  {"artifact_id": "own-%d" % i, "chunk_id": 0, "embedding": _vec(i)}]
        indexer.index_artifact("o-1", "col-%d" % i, chunks, self_request("o-1", "update"))
    return oracle, cells, [("o-1", "col-%d" % i) for i in range(CELLS)]


def _hits(engine, contexts):
    return [(h.artifact_id, h.collection_id, round(h.score, 6))
            for h in engine.search(_vec(7), contexts, req())]


def test_a_search_over_eight_cells_costs_about_one_read_with_the_serial_hits(monkeypatch):
    oracle, cells, contexts = _world()
    monkeypatch.setattr(E, "CELL_LOAD_CONCURRENCY", 1)
    serial = _hits(MantleQueryEngine(oracle, _Slow(cells)), contexts)
    monkeypatch.undo()
    slow = _Slow(cells)
    began = time.monotonic()
    got = _hits(MantleQueryEngine(oracle, slow), contexts)
    took = time.monotonic() - began
    assert got == serial, "the same hits in the same order as one cell after another"
    # How many hits a recall answers is the cut's to decide; what this search owes is every cell read.
    assert got and len(slow.read) == CELLS, "every one of the %d cells was read" % CELLS
    assert slow.most_at_once > 1, "the cells were read side by side"
    assert took < 3 * DELAY, "a search over %d cells took %.2f s, one read is %.2f s" % (CELLS, took, DELAY)


def test_a_refused_cell_is_raised_as_it_is_read_alone(monkeypatch):
    oracle, cells, contexts = _world()
    engine = MantleQueryEngine(oracle, cells)
    real = oracle.authorize

    def refuse(principal_id, collection_id, request):
        if collection_id == "col-5":
            raise PermissionError("no grant on col-5")
        return real(principal_id, collection_id, request)
    monkeypatch.setattr(oracle, "authorize", refuse)
    with pytest.raises(PermissionError, match="col-5"):
        engine.search(_vec(7), contexts, req())
