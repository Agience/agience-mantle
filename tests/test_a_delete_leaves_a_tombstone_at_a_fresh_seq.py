"""An accounted delete leaves the row's tombstone at a fresh (_origin, _seq), as an update leaves its
new version, so a reader of the change feed by (_origin, _seq) sees which artifact or edge went
(`seq.tombstone`, `schema.TOMBSTONE_DDL`). A tombstone carries no content and no content address,
no read of artifacts or edges returns one, and `live_rows + vacated == last_seq` still balances,
counted or scanned. An eviction of a cached copy leaves none."""
from __future__ import annotations

from mantle.db import open_lattice
from mantle.db.seq import high_water, seq_accounting

ORIGIN = "test-origin"


def _fresh(tmp_path):
    return open_lattice(str(tmp_path / "lat.db"), origin=ORIGIN, leaves=16)


def _doc(aid, **kw):
    d = {"id": aid, "content_type": "text/plain", "name": aid, "content": "body of " + aid}
    d.update(kw)
    return d


def _balanced(L):
    for scan in (False, True):
        acc = seq_accounting(L.db, ORIGIN, scan=scan)
        assert acc["balanced"] and acc["unaccounted"] == 0, (scan, acc)


def _tombs(L):
    cx = L.db.read()
    return {(r["kind"], r["id"]): dict(r) for r in cx.execute("SELECT * FROM tombstone")}


def test_an_artifact_and_its_edges_leave_tombstones_at_fresh_seqs(tmp_path):
    L = _fresh(tmp_path)
    L.artifacts.put_artifact(_doc("col-1"))
    L.artifacts.put_artifact(_doc("art-1", collection_id="col-1"))
    L.graph.add_edge("col-1", "art-1", "contains", {"is_origin": True, "order_key": "a0"})
    before = high_water(L.db, ORIGIN)

    L.artifacts.delete_artifact("art-1")

    tombs = _tombs(L)
    art = tombs[("vertex", "art-1")]
    edge = next(t for (kind, _), t in tombs.items() if kind == "edge")
    assert art["_origin"] == ORIGIN and edge["_origin"] == ORIGIN
    assert {art["_seq"], edge["_seq"]} == {before + 1, before + 2}
    assert art["container"] == "col-1"
    assert (edge["src"], edge["dst"], edge["label"]) == ("col-1", "art-1", "contains")
    cols = set(art)
    assert not cols & {"doc", "content", "content_ref"}          # no content, no address
    assert L.artifacts.get_artifact("art-1") is None
    assert L.graph.edges_of("col-1", label="contains", direction="out") == []
    _balanced(L)


def test_an_edge_delete_leaves_its_tombstone(tmp_path):
    L = _fresh(tmp_path)
    for aid in ("col-1", "art-1"):
        L.artifacts.put_artifact(_doc(aid))
    L.graph.add_edge("col-1", "art-1", "contains", {"is_origin": False, "order_key": "a0"})
    before = high_water(L.db, ORIGIN)

    assert L.graph.delete_edge("col-1", "art-1", "contains")

    [(key, edge)] = [(k, t) for k, t in _tombs(L).items() if k[0] == "edge"]
    assert edge["_seq"] == before + 1
    assert L.graph.edges_of("col-1", label="contains", direction="out") == []
    _balanced(L)


def test_a_second_delete_of_the_same_id_replaces_its_tombstone(tmp_path):
    L = _fresh(tmp_path)
    L.artifacts.put_artifact(_doc("art-1"))
    L.artifacts.delete_artifact("art-1")
    first = _tombs(L)[("vertex", "art-1")]["_seq"]
    L.artifacts.put_artifact(_doc("art-1"))
    L.artifacts.delete_artifact("art-1")
    tombs = _tombs(L)
    assert len(tombs) == 1 and tombs[("vertex", "art-1")]["_seq"] > first
    _balanced(L)


def test_an_eviction_leaves_no_tombstone(tmp_path):
    L = _fresh(tmp_path)
    L.artifacts.put_artifact(_doc("art-1"))
    L.artifacts.evict_artifact("art-1")
    assert _tombs(L) == {}


def test_the_row_counters_rebuild_counts_tombstones(tmp_path):
    L = _fresh(tmp_path)
    L.artifacts.put_artifact(_doc("art-1"))
    L.artifacts.delete_artifact("art-1")
    assert L.artifacts.verify_counters()["drift"] == {}
