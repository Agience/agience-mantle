"""The change feed read from the rows (`events.row_feed`): from a cursor, every vertex and edge
write and every delete's tombstone, in `(_origin, _seq)` order, each named by the event it was
written for or by what it is, an artifact's with no body and a deleted one's with no payload."""
from __future__ import annotations

from mantle.db import open_lattice
from mantle.db import seq as _seq
from mantle.events.event_bus import Cursor, EventFilter
from mantle.events.row_feed import RowFeed

ORIGIN = "test-origin"


def _doc(aid, **kw):
    d = {"id": aid, "content_type": "text/plain", "name": aid, "content": "body of " + aid,
         "created_time": "2026-12-13T00:00:00Z"}
    d.update(kw)
    return d


def test_a_reader_gets_each_write_and_delete_in_order_from_its_cursor(tmp_path):
    L = open_lattice(str(tmp_path / "lat.db"), origin=ORIGIN, leaves=16)
    feed = RowFeed(L.db)
    L.artifacts.put_artifact(_doc("col-1"))
    start = feed.head()
    L.artifacts.put_artifact(_doc("art-1", collection_id="col-1"))
    L.graph.add_edge("col-1", "art-1", "contains", {"is_origin": True, "order_key": "a0"})
    L.artifacts.put_artifact(_doc("art-1", collection_id="col-1",
                                  modified_time="2026-12-13T01:00:00Z"))
    with _seq.caused("workspace.binding.set"):
        L.artifacts.put_artifact(_doc("col-1", modified_time="2026-12-13T02:00:00Z"))

    middle = [(e.name, e.artifact_id) for e in feed.read_since(start)]
    assert middle == [
        ("edge.added", "art-1"),
        ("artifact.updated", "art-1"),
        ("workspace.binding.set", "col-1"),
    ], middle                     # art-1's first version moved on, so a reader sees its newest

    L.artifacts.delete_artifact("art-1")
    batch = feed.read_since(start)
    names = [(e.name, e.artifact_id) for e in batch]
    assert names == [
        ("workspace.binding.set", "col-1"),
        ("artifact.deleted", "art-1"),
    ], names                      # what was deleted reads as its tombstone, at the delete's seq,
    #                               and its edges went with it, so their tombstones are not read
    seqs = [e.seq for e in batch]
    assert seqs == sorted(seqs) and all(e.origin == ORIGIN for e in batch)
    for e in batch:
        assert "content" not in (e.payload.get("artifact") or {})       # no body on the feed
    gone = batch[-1]
    assert gone.payload == {} and gone.container_id == "col-1"
    assert feed.read_since(batch.scanned).rows == 0                      # caught up
    assert batch.scanned == feed.head()


def test_an_edge_removed_between_live_artifacts_reads_as_its_tombstone(tmp_path):
    L = open_lattice(str(tmp_path / "lat.db"), origin=ORIGIN, leaves=16)
    feed = RowFeed(L.db)
    L.artifacts.put_artifact(_doc("col-1"))
    L.artifacts.put_artifact(_doc("art-1", collection_id="col-1"))
    L.graph.add_edge("col-1", "art-1", "contains", {"is_origin": True, "order_key": "a0"})
    start = feed.head()
    L.graph.delete_edge("col-1", "art-1", "contains")
    assert [(e.name, e.artifact_id) for e in feed.read_since(start)] == [
        ("edge.removed", "art-1")]


def test_a_filter_on_an_event_name_keeps_the_named_write(tmp_path):
    L = open_lattice(str(tmp_path / "lat.db"), origin=ORIGIN, leaves=16)
    feed = RowFeed(L.db)
    L.artifacts.put_artifact(_doc("col-1"))
    with _seq.caused("workspace.binding.set"):
        L.artifacts.put_artifact(_doc("col-1", modified_time="2026-12-13T02:00:00Z"))
    kept = feed.read_since(Cursor.of({}),
                           event_filter=EventFilter(event_names=["workspace.binding.*"]))
    assert [e.name for e in kept] == ["workspace.binding.set"]


def test_a_core_write_s_event_is_kept_beside_the_rows_and_read_from_the_cursor(tmp_path):
    """A core write has no row in this store: its event is kept under `CORE_ORIGIN`, read after the
    rows' marks, and moves only its own mark. An event with no row and no such origin is not kept."""
    from mantle.events.event_bus import Event
    from mantle.events.row_feed import CORE_ORIGIN
    L = open_lattice(str(tmp_path / "lat.db"), origin=ORIGIN, leaves=16)
    feed = RowFeed(L.db)
    L.artifacts.put_artifact(_doc("a-1"))
    held = feed.head()
    feed.append(Event(name="artifact.created", payload={"artifact": {"id": "n-1"}},
                      artifact_id="n-1", origin=CORE_ORIGIN))
    assert feed.append(Event(name="workspace.binding.set", payload={})) is None
    got = feed.read_since(held)
    assert [(e.name, e.artifact_id, e.origin, e.seq) for e in got] == [
        ("artifact.created", "n-1", CORE_ORIGIN, 1)]
    assert got.scanned.to_dict() == {ORIGIN: held.to_dict()[ORIGIN], CORE_ORIGIN: 1}
    assert list(feed.read_since(got.scanned)) == [], "a cursor past every event reads nothing"
