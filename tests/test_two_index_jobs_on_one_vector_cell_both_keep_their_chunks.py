"""Two index jobs whose chunks route to one vector cell both keep their chunks.

Writing a cell is get, decrypt, upsert, encrypt, put. Two jobs that interleave each read the cell
as it was, and the later put drops the earlier job's chunks while both report success. The cell
store here pauses each read until both jobs have read (or a second has passed, when the other job
is made to wait), so an unguarded write loses one artifact; the guarded one keeps both.
"""
from __future__ import annotations

import threading

import numpy as np
import pytest

from mantle.search.anchors import AnchorSet
from mantle.search.anchors import store as _store
from mantle.search.anchors.anchorset import l2norm
from mantle.search.anchors.repo import InMemoryAnchorRepo
from mantle.search.mantle.indexer import MantleIndexer
from mantle.search.mantle.stores import InMemoryCellStore

from .helpers import make_oracle, self_request

D = 8


@pytest.fixture
def anchor_repo():
    repo = InMemoryAnchorRepo()
    _store.set_anchor_repo(repo)
    try:
        yield repo
    finally:
        _store.set_anchor_repo(None)


class _ReadsTogether(InMemoryCellStore):
    """Each `get` reads, then waits until two have read, for at most a second, so two jobs that
    may interleave both read the cell before either writes it."""

    def __init__(self):
        super().__init__()
        self.barrier = threading.Barrier(2, timeout=1.0)

    def get(self, *a, **kw):
        blob = super().get(*a, **kw)
        try:
            self.barrier.wait()
        except threading.BrokenBarrierError:
            pass
        return blob


def test_both_artifacts_chunks_are_in_the_cell(anchor_repo):
    e0 = l2norm(np.eye(D)[0])
    aset = AnchorSet("hf:test@1.0", D)
    anchor = aset.add_text("anchor0", e0)
    _store.save_live_anchorset(aset)

    cells = _ReadsTogether()
    indexer = MantleIndexer(make_oracle(), cells)
    principal, coll = "principal1", "coll1"
    errors = []

    def index(artifact_id: str) -> None:
        try:
            indexer.index_artifact(principal, coll, [
                {"artifact_id": artifact_id, "chunk_id": 0, "embedding": e0.tolist()}],
                self_request(principal, "update"))
        except Exception as e:  # noqa: BLE001 — reported below
            errors.append(e)

    jobs = [threading.Thread(target=index, args=(a,)) for a in ("art1", "art2")]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join(10)
    assert not errors, errors

    cells.barrier = threading.Barrier(1)            # reads go straight through from here
    kept = {c["artifact_id"] for c in indexer.chunks_in_cell(
        principal, coll, anchor.anchor_id, self_request(principal, "update"))}
    assert kept == {"art1", "art2"}, "one job's put dropped the other's chunks"
