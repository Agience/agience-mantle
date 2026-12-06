"""Editing one artifact opens the cells that hold it, not every cell of its collection.

A collection of 100 artifacts over 50 cells, each artifact's two chunks in two cells. An edit
(the pipeline's in-place replace: strip the artifact from this space's cells, then index its new
chunks) counts every cell-store read. It must read the artifact's old cells and its new ones,
and no other. Reading the artifact's vectors back opens only its cells too.

An artifact indexed before records existed has none: its first edit opens every cell once,
which writes its record, and the next edit reads only its cells. A collection that holds such an
artifact is never marked as fully recorded, so that artifact is still found when it is removed.
"""

from __future__ import annotations

import numpy as np
import pytest
from cryptography.fernet import Fernet

from mantle.search.mantle import MantleIndexer
from mantle.search.mantle.oracle import FernetMasterKeyStore, OracleService
from mantle.search.mantle.stores import InMemoryCellStore
from .helpers import SelfContextVerifier, self_request

CELLS = 50
ARTIFACTS = 100
DIM = 64
OWNER = "owner-1"
COLLECTION = "coll-1"


class CountingCellStore(InMemoryCellStore):
    """Counts cell reads (records are counted apart)."""

    def __init__(self) -> None:
        super().__init__()
        self.gets: list[str] = []

    def get(self, principal_id, collection_id, cluster_id=""):
        self.gets.append(cluster_id)
        return super().get(principal_id, collection_id, cluster_id)


class NoRecordStore(InMemoryCellStore):
    """A store from before records: the indexer finds no record methods on it."""

    def __getattribute__(self, name):
        if name in ("get_record", "put_record", "delete_record"):
            raise AttributeError(name)
        return super().__getattribute__(name)


_ANCHOR_IDS: list[str] = []


def _anchor(i: int) -> str:
    """The id of the cell axis ``i`` routes to."""
    return _ANCHOR_IDS[i]


@pytest.fixture(autouse=True)
def _fifty_anchors():
    """Fifty anchors on unit axes: a chunk whose embedding is axis i routes to cell i."""
    from mantle.search.anchors import store
    from mantle.search.anchors.anchorset import AnchorSet
    from mantle.search.anchors.repo import InMemoryAnchorRepo

    store.set_anchor_repo(InMemoryAnchorRepo())
    aset = AnchorSet("hf:test@1.0", DIM)
    for i in range(CELLS):
        aset.add_text(f"axis-{i:02d}", _axis(i))
    store.save_live_anchorset(aset)
    from mantle.search.anchors.routing import route_vector
    _ANCHOR_IDS[:] = [route_vector(aset, _axis(i)) for i in range(CELLS)]
    assert len(set(_ANCHOR_IDS)) == CELLS
    yield
    store.set_anchor_repo(None)


def _axis(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def _chunks(artifact_id: str, cells: tuple[int, int], *, text: str = "") -> list[dict]:
    return [
        {"artifact_id": artifact_id, "chunk_id": n, "embedding": _axis(c).tolist(),
         "text": f"{text}{n}"}
        for n, c in enumerate(cells)
    ]


def _home(k: int) -> tuple[int, int]:
    return (k % CELLS, (k + 7) % CELLS)


def _oracle() -> OracleService:
    return OracleService(FernetMasterKeyStore(Fernet(Fernet.generate_key())),
                         grant_verifier=SelfContextVerifier())


def _edit(indexer: MantleIndexer, artifact_id: str, cells: tuple[int, int]) -> None:
    """The pipeline's in-place edit: strip this space's cells, then index the new chunks."""
    req = self_request(OWNER, "update")
    indexer.remove_artifact(OWNER, COLLECTION, artifact_id, req,
                            clusters={_anchor(i) for i in range(CELLS)})
    indexer.index_artifact(OWNER, COLLECTION, _chunks(artifact_id, cells, text="new"), req)


def _fill(indexer: MantleIndexer) -> None:
    req = self_request(OWNER, "update")
    for k in range(ARTIFACTS):
        indexer.index_artifact(OWNER, COLLECTION, _chunks(f"art-{k}", _home(k)), req)


def test_an_edit_reads_the_old_cells_and_the_new_ones_only():
    cells = CountingCellStore()
    indexer = MantleIndexer(_oracle(), cells)
    _fill(indexer)

    old = {_anchor(c) for c in _home(3)}
    new_cells = (20, 41)
    cells.gets.clear()
    _edit(indexer, "art-3", new_cells)

    new = {_anchor(c) for c in new_cells}
    assert len(cells.gets) == len(old) + len(new), sorted(cells.gets)
    assert set(cells.gets) == old | new

    # The edit is whole: the old chunks are gone, the new ones are there, the others untouched.
    req = self_request(OWNER, "update")
    everything = indexer.collection_chunks(OWNER, COLLECTION, req)
    mine = [c for c in everything if c["artifact_id"] == "art-3"]
    assert sorted(c["text"] for c in mine) == ["new0", "new1"]
    assert len(everything) == 2 * ARTIFACTS


def test_reading_an_artifact_s_vectors_opens_only_its_cells():
    cells = CountingCellStore()
    indexer = MantleIndexer(_oracle(), cells)
    _fill(indexer)

    cells.gets.clear()
    chunks = indexer.artifact_chunks(OWNER, COLLECTION, "art-11", self_request(OWNER, "update"))
    assert set(cells.gets) == {_anchor(c) for c in _home(11)}
    assert len(cells.gets) == 2
    assert sorted(c["chunk_id"] for c in chunks) == [0, 1]


def test_an_erase_reads_only_its_cells_and_leaves_no_record():
    cells = CountingCellStore()
    indexer = MantleIndexer(_oracle(), cells)
    _fill(indexer)
    req = self_request(OWNER, "update")

    cells.gets.clear()
    indexer.remove_artifact(OWNER, COLLECTION, "art-5", req)
    assert len(cells.gets) == 2
    assert indexer.artifact_clusters(OWNER, COLLECTION, "art-5", req) == []
    assert not [c for c in indexer.collection_chunks(OWNER, COLLECTION, req)
                if c["artifact_id"] == "art-5"]


def test_an_artifact_from_before_records_is_found_then_recorded():
    legacy = NoRecordStore()
    req = self_request(OWNER, "update")
    oracle = _oracle()
    _fill(MantleIndexer(oracle, legacy))

    # The same cells, now through a store that keeps records.
    cells = CountingCellStore()
    cells._cells = legacy._cells
    indexer = MantleIndexer(oracle, cells)
    assert indexer.artifact_clusters(OWNER, COLLECTION, "art-3", req) is None

    # A new artifact written into cells older artifacts share does not mark the collection.
    indexer.index_artifact(OWNER, COLLECTION, _chunks("art-new", (3, 10)), req)
    assert indexer.artifact_clusters(OWNER, COLLECTION, "art-3", req) is None

    cells.gets.clear()
    _edit(indexer, "art-3", (20, 41))
    assert len(cells.gets) >= CELLS          # no record: every cell is opened once

    cells.gets.clear()
    _edit(indexer, "art-3", (30, 44))
    assert set(cells.gets) == {_anchor(c) for c in (20, 41, 30, 44)}

    mine = [c for c in indexer.collection_chunks(OWNER, COLLECTION, req)
            if c["artifact_id"] == "art-3"]
    assert sorted({c["embedding"].index(1.0) for c in mine}) == [30, 44]

    # An artifact with no record is still found, and wholly removed, after the others got one.
    indexer.remove_artifact(OWNER, COLLECTION, "art-9", req)
    assert not [c for c in indexer.collection_chunks(OWNER, COLLECTION, req)
                if c["artifact_id"] == "art-9"]
