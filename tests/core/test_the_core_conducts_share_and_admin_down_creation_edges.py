"""On the core, share and admin conduct down creation edges only (architecture §51): a root's
owner shares and administers what was made inside it, and an artifact another person placed in
the root by a secondary edge stays theirs to share. Every other action still conducts down both."""
from __future__ import annotations

from mantle.attenuation import ACTIONS, Mask
from mantle.core.reach import Reach
from mantle.core.store import GrantRow, Node, Store

OWNER = Mask.of(ACTIONS).code
ALL = Mask.of(ACTIONS).code         # an edge that conducts every action


def _store(tmp_path):
    store = Store(str(tmp_path / "core.db"))
    for nid, root in (("ws", "ws"), ("made", "ws"), ("inner", "ws"), ("other", "other"),
                      ("theirs", "other")):
        store.put_node(Node(nid, root, "text/markdown", 0.0, 0.0, None, None))
    store.put_edge("ws", "made", origin=True, propagate=ALL)
    store.put_edge("made", "inner", origin=True, propagate=ALL)
    store.put_edge("other", "theirs", origin=True, propagate=ALL)
    store.put_edge("ws", "theirs", origin=False, propagate=ALL)        # placed in ws by Q
    store.put_grant(GrantRow("g-p", "P", "ws", OWNER, "active"))
    store.put_grant(GrantRow("g-q", "Q", "other", OWNER, "active"))
    return store


def test_the_owner_shares_and_administers_what_was_made_inside_the_root(tmp_path):
    reach = Reach(_store(tmp_path), "P")
    for node in ("made", "inner"):
        assert reach.held_on(node) == frozenset(ACTIONS)


def test_a_placed_artifact_gives_the_container_s_owner_no_share_or_admin(tmp_path):
    store = _store(tmp_path)
    assert Reach(store, "P").held_on("theirs") == frozenset(ACTIONS) - {"share", "admin"}
    assert {"share", "admin"} <= Reach(store, "Q").held_on("theirs")
