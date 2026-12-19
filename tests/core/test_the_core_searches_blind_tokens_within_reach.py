"""The core's search holds blind tokens, never words, ranks by how much of the query a node
covers, reads only the indexed fields of a context (a context key named "body" is not one), and
returns only what the person reaches."""
from __future__ import annotations

import os

from mantle.attenuation import Mask
from mantle.core.reach import Reach
from mantle.core.search import Index, search_key
from mantle.core.store import GrantRow, Node, Store

ALL = Mask.of(("read",)).code
KEY = search_key(os.urandom(32))


def _world(tmp_path):
    store = Store(str(tmp_path / "core.db"))
    index = Index(store)
    docs = {
        "a": {"title": "Running the quarterly plan", "tags": ["planning"]},
        "b": {"title": "Plan for the garden", "description": "tomatoes and runners"},
        "c": {"title": "Unrelated note", "body": "the plan is in the body only"},
        "h": {"title": "Hidden plan"},
    }
    for nid, ctx in docs.items():
        store.put_node(Node(nid, nid, "text/plain", 0.0, 0.0, None, None))
        index.put(KEY, nid, ctx)
    for nid in "abc":
        store.put_grant(GrantRow(f"g{nid}", "P", nid, ALL, "active"))
    return store, index


def test_the_store_holds_tokens_and_never_a_word(tmp_path):
    store, _ = _world(tmp_path)
    rows = store.connect().execute("SELECT token FROM postings").fetchall()
    assert rows and all(len(t) == 64 for (t,) in rows)
    assert not any("plan" in t for (t,) in rows)


def test_a_query_finds_stems_ranks_by_coverage_and_skips_unindexed_keys(tmp_path):
    store, index = _world(tmp_path)
    hits = index.query(KEY, "plans running", Reach(store, "P").visible)
    assert hits[0] == ("a", 2)          # "plan" and "run" (Running), stemmed alike
    assert ("b", 1) in hits             # "plan" only: "runners" stems to "runner"
    assert "c" not in [n for n, _ in hits]   # its "plan" is in a key no field reads


def test_a_hit_the_person_does_not_reach_is_never_returned(tmp_path):
    store, index = _world(tmp_path)
    assert "h" not in [n for n, _ in index.query(KEY, "plan", Reach(store, "P").visible)]
    assert index.query(KEY, "plan", Reach(store, "stranger").visible) == []


def test_reindexing_a_node_replaces_its_postings(tmp_path):
    store, index = _world(tmp_path)
    index.put(KEY, "a", {"title": "Budget"})
    found = [n for n, _ in index.query(KEY, "quarterly", Reach(store, "P").visible)]
    assert "a" not in found
    assert [n for n, _ in index.query(KEY, "budget", Reach(store, "P").visible)] == ["a"]


def test_another_key_matches_nothing(tmp_path):
    store, index = _world(tmp_path)
    assert index.query(search_key(os.urandom(32)), "plan", Reach(store, "P").visible) == []
