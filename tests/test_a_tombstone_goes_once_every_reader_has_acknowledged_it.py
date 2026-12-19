"""A tombstone is kept while any reader of the store has not acknowledged its seq, and goes, its seq
vacated and `live_rows + vacated == last_seq` still balanced, once every reader has
(`services/tombstone_compaction`, `seq.compact_tombstones`). A reader is a durable subscription,
whose cursor is its acknowledgement, or a known mesh peer, which holds every tombstone. With no
reader at all every tombstone goes, and a creation edge's tombstone is always kept."""
from __future__ import annotations

from mantle.db import lattice_api
from mantle.db.seq import seq_accounting
from mantle.entities.subscription import Subscription, advance_cursor, save_subscription
from mantle.events.event_bus import Cursor
from mantle.services.tombstone_compaction import compact

ORIGIN = "node-a"


def _store(tmp_path):
    return lattice_api.LatticeDatabase(str(tmp_path / "lat.db"), origin=ORIGIN)


def _doc(aid):
    return {"id": aid, "content_type": "text/plain", "name": aid, "content": "body of " + aid}


def _tombs(store):
    return {(r["kind"], r["id"]): r["_seq"] for r in store.conn.read().execute(
        "SELECT kind, id, _seq FROM tombstone")}


def _balanced(store):
    for scan in (False, True):
        acc = seq_accounting(store.conn, ORIGIN, scan=scan)
        assert acc["balanced"] and acc["unaccounted"] == 0, (scan, acc)


def test_a_tombstone_is_kept_until_both_subscriptions_are_past_it(tmp_path):
    store = _store(tmp_path)
    one = save_subscription(store, Subscription(name="one", owner_id="u-1"))
    two = save_subscription(store, Subscription(name="two", owner_id="u-1"))
    store.artifacts.put_artifact(_doc("art-1"))
    store.artifacts.delete_artifact("art-1")
    seq = _tombs(store)[("vertex", "art-1")]

    advance_cursor(store, one.id, Cursor.of({ORIGIN: seq}))
    advance_cursor(store, two.id, Cursor.of({ORIGIN: seq - 1}))
    assert compact(store) == 0
    assert ("vertex", "art-1") in _tombs(store), "one reader is below it"
    _balanced(store)

    advance_cursor(store, two.id, Cursor.of({ORIGIN: seq}))
    assert compact(store) == 1
    assert ("vertex", "art-1") not in _tombs(store)
    _balanced(store)


def test_a_reader_that_never_read_the_origin_holds_its_tombstones(tmp_path):
    store = _store(tmp_path)
    save_subscription(store, Subscription(name="new", owner_id="u-1"))
    store.artifacts.put_artifact(_doc("art-1"))
    store.artifacts.delete_artifact("art-1")
    assert compact(store) == 0
    assert ("vertex", "art-1") in _tombs(store)


def test_with_no_reader_every_tombstone_goes_but_a_creation_edges(tmp_path):
    store = _store(tmp_path)
    for aid in ("col-1", "art-1", "art-2"):
        store.artifacts.put_artifact(_doc(aid))
    store.graph.add_edge("col-1", "art-1", "contains", {"is_origin": True, "order_key": "a0"})
    store.graph.add_edge("col-1", "art-2", "contains", {"is_origin": False, "order_key": "a1"})
    store.graph.delete_edge("col-1", "art-1", "contains")
    store.graph.delete_edge("col-1", "art-2", "contains")
    store.artifacts.delete_artifact("art-2")
    assert len(_tombs(store)) == 3

    assert compact(store) == 2
    [(kind, _)] = list(_tombs(store))
    assert kind == "edge"
    [kept] = store.conn.read().execute("SELECT is_origin FROM tombstone").fetchall()
    assert kept[0] == 1, "the creation edge's tombstone is kept"
    _balanced(store)


def test_a_known_mesh_peer_holds_every_tombstone(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBER_NODE_ID", "node-a")
    store = _store(tmp_path)
    store.artifacts.put_artifact({"id": "node-b", "content_type": "application/vnd.agience.observer+json",
                                  "node": "node-b", "content_ref": "cas/x", "leaves": 16, "root": "r"})
    store.artifacts.put_artifact(_doc("art-1"))
    store.artifacts.delete_artifact("art-1")
    assert compact(store) == 0
    assert ("vertex", "art-1") in _tombs(store)
