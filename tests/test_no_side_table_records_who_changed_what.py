"""Who changed what is kept in the artifacts themselves: the core's nodes, edges, links, grants and
signed version chain, and the lattice's vertex, edge and tombstone rows. Every other table a fresh
store holds is named here with what it holds, and none of them is a journal, receipt or ledger of
changes. A new table is added to this list with what it holds, or the test fails.
"""
from __future__ import annotations

from mantle.core.search import Index
from mantle.core.store import Store
from mantle.core.vectors import Vectors
from mantle.db import lattice_api
from mantle.events.row_feed import RowFeed

CORE = {
    "nodes": "the artifacts",
    "edges": "containment between artifacts",
    "links": "named relations between artifacts",
    "grants": "who may reach what",
    "chain": "each artifact's signed versions",
    "history_floor": "where retention ended an artifact's chain",
    "root_owners": "the owner of each root",
    "orders": "the order of a collection's members",
    "segments": "a streamed artifact's sealed parts",
    "streams": "whether a stream is still open",
    "blob_drops": "content blobs no artifact names, to delete",
    "workflow_stay": "a workflow rule's pending stay",
    "workflow_due": "when a workflow rule is next due",
    "files_unopened": "files that did not open when moved here, and why",
    "postings": "the search index",
    "stream_postings": "the search index of streamed parts",
    "vectors": "the vector index",
}

LATTICE = {
    "vertex": "the artifacts",
    "edge": "relations between artifacts",
    "tombstone": "a deleted artifact or edge, in seq order",
    "grant_reach": "who may reach what",
    "seq_counter": "each origin's last seq",
    "counter": "counts kept in the write transaction",
    "leaf_digest": "the sync digest of each leaf",
    "listkey": "the list index",
    "reach_change": "which reach generation a write moved, for the light-cone cache",
    "held_reach_change": "a peer's reach widening held until a person here accepts it",
    "read_receipt": "reads of someone else's content through a grant, for the collection's admins",
    "spent_challenge": "signed challenges already used, until their window closes",
    "demand": "how often a cached copy is asked for, for eviction",
    "task": "work-pool claims",
    "meta": "the store's settings",
    "workflow_stay": "a workflow rule's pending stay",
    "workflow_due": "when a workflow rule is next due",
    # A core write has no row in this store, so the change feed keeps its event here, in seq
    # order, for a durable reader to resume from. The core's own chain holds only earlier versions,
    # is pruned by retention and records no delete, so it cannot be that reader's log.
    "kept_event": "the change feed's place for each core write",
    "sqlite_sequence": "SQLite's own autoincrement counters",
}


def _tables(cx) -> set:
    return {r[0] for r in cx.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}


def test_a_fresh_core_store_holds_only_the_named_tables(tmp_path):
    store = Store(str(tmp_path / "core.db"))
    Index(store)
    Vectors(store)
    assert _tables(store.connect()) == set(CORE)


def test_a_fresh_lattice_store_holds_only_the_named_tables(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "lattice.db"), origin="node-a")
    RowFeed(db.conn)
    assert _tables(db.conn.read()) == set(LATTICE)
