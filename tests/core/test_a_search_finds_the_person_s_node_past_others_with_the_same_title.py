"""The core's index holds every person's nodes. A title many people share (every acceptance run
names its note "Smoke note") must not fill the scan with other people's matches before the
person's own: within equal cover, the nodes under a root the person holds come first, and reach
still decides what is returned."""
from __future__ import annotations

import os

from mantle.attenuation import Mask
from mantle.core.reach import Reach
from mantle.core.search import SCAN, Index, search_key
from mantle.core.store import GrantRow, Node, Store

ALLOW = Mask.of(("read",)).code
KEY = search_key(os.urandom(32))


def _world(tmp_path, strangers: int):
    store = Store(str(tmp_path / "core.db"))
    index = Index(store)
    # Other people's workspaces, each with its own "Smoke note", ids sorting before the person's.
    for i in range(strangers):
        ws, note = f"a-ws-{i:05d}", f"a-note-{i:05d}"
        store.put_node(Node(ws, ws, "application/vnd.agience.workspace+json", 0.0, 0.0, None, None))
        store.put_node(Node(note, ws, "text/markdown", 0.0, 0.0, None, None))
        store.put_edge(ws, note, origin=True, propagate=ALLOW)
        index.put(KEY, note, {"title": "Smoke note"})
        store.put_grant(GrantRow(f"g-{i}", f"someone-{i}", ws, ALLOW, "active"))
    # The person's workspace, its collection and the note inside it.
    store.put_node(Node("z-ws", "z-ws", "application/vnd.agience.workspace+json", 0.0, 0.0, None, None))
    store.put_node(Node("z-col", "z-ws", "application/vnd.agience.collection+json", 0.0, 0.0, None, None))
    store.put_node(Node("z-note", "z-ws", "text/markdown", 0.0, 0.0, None, None))
    store.put_edge("z-ws", "z-col", origin=True, propagate=ALLOW)
    store.put_edge("z-col", "z-note", origin=True, propagate=ALLOW)
    index.put(KEY, "z-note", {"title": "Smoke note"})
    store.put_grant(GrantRow("g-p", "P", "z-ws", ALLOW, "active"))
    return store, index


def test_the_person_s_note_is_found_past_a_full_scan_of_other_people_s(tmp_path):
    store, index = _world(tmp_path, SCAN + 10)
    hits = index.query(KEY, "Smoke note", Reach(store, "P").visible, held=store.held_by("P"))
    assert hits == [("z-note", 2)]


def test_other_people_s_nodes_under_the_person_s_roots_are_still_held_to_reach(tmp_path):
    store, index = _world(tmp_path, 3)
    hits = index.query(KEY, "Smoke note", lambda ids: [], held=store.held_by("P"))
    assert hits == []


def test_with_nothing_held_the_order_is_cover_then_id(tmp_path):
    store, index = _world(tmp_path, 3)
    hits = index.query(KEY, "Smoke note", lambda ids: ids)
    assert [n for n, _ in hits] == ["a-note-00000", "a-note-00001", "a-note-00002", "z-note"]
