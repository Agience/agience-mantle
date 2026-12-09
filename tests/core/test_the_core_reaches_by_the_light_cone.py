"""The core decides reach by the light cone (Pharos §51): a grant on a node reaches down the edges
that conduct its action, a deny beats any allow whatever the distance, and one verdict reads only
the principal's grants on the nodes its walk meets."""
from __future__ import annotations

import pytest

from mantle.attenuation import Mask
from mantle.core import reach as reach_mod
from mantle.core.reach import Reach, Unterminated
from mantle.core.store import GrantRow, Node, Store

ALL = Mask.of(("create", "read", "update", "delete", "evict", "invoke", "add", "share",
               "admin")).code
P = "person-p"


def _node(store, nid):
    store.put_node(Node(nid, nid, "text/plain", 0.0, 0.0, None, None))


def _world(tmp_path) -> Store:
    """W holds C by its creation edge, C holds A and B; A also sits in S by a read-only edge.
    D sits under C by a creation edge that conducts only `update`. P holds everything on W."""
    store = Store(str(tmp_path / "core.db"))
    for n in "WCABSDX":
        _node(store, n)
    store.put_edge("W", "C", origin=True, propagate=ALL)
    store.put_edge("C", "A", origin=True, propagate=ALL)
    store.put_edge("C", "B", origin=True, propagate=ALL)
    store.put_edge("S", "A", origin=False, propagate=Mask.of(("read",)).code)
    store.put_edge("C", "D", origin=True, propagate=Mask.of(("update",)).code)
    store.put_grant(GrantRow("gW", P, "W", ALL, "active"))
    return store


def test_a_grant_on_a_node_reaches_down_the_edges_that_conduct_its_action(tmp_path):
    rc = Reach(_world(tmp_path), P)
    assert rc.can("A", "read") and rc.can("B", "update") and rc.can("C", "admin")
    assert rc.can("D", "update") and not rc.can("D", "read")      # D's edge conducts update only
    assert not rc.can("X", "read") and not rc.can("S", "read")    # nothing above them is held


def test_a_deny_beats_every_allow_however_far_and_through_a_narrowed_creation_edge(tmp_path):
    store = _world(tmp_path)
    store.put_grant(GrantRow("dC", P, "C", Mask.of(("read",), allow=False).code, "active"))
    rc = Reach(store, P)
    assert not rc.can("A", "read") and not rc.can("C", "read")
    assert not rc.can("D", "read")          # D's creation edge conducts no read; the deny holds
    assert rc.can("A", "update")            # the deny carries read only


def test_a_direct_allow_does_not_lift_a_deny_above_it(tmp_path):
    store = _world(tmp_path)
    store.put_grant(GrantRow("dW", P, "W", Mask.of(("read",), allow=False).code, "active"))
    store.put_grant(GrantRow("gA", P, "A", ALL, "active"))
    assert not Reach(store, P).can("A", "read")


def test_a_revoked_grant_reaches_nothing(tmp_path):
    store = _world(tmp_path)
    store.put_grant(GrantRow("gW", P, "W", ALL, "revoked"))
    assert not Reach(store, P).can("A", "read")


def test_one_verdict_reads_only_the_grants_on_the_nodes_its_walk_meets(tmp_path):
    store = _world(tmp_path)
    for i in range(2000):
        store.put_grant(GrantRow(f"g{i}", P, f"far-{i}", ALL, "active"))
    read = []
    plain = store.grants_of_on

    def spy(grantee, resources):
        rows = plain(grantee, resources)
        read.append(len(rows))
        return rows

    store.grants_of_on = spy
    rc = Reach(store, P)
    assert rc.can("A", "read")
    assert sum(read) == 1                   # gW alone, of 2001 grants P holds


def test_visible_keeps_the_reached_nodes_in_order(tmp_path):
    rc = Reach(_world(tmp_path), P)
    assert rc.visible(["X", "B", "A", "S"]) == ["B", "A"]


def test_a_walk_that_does_not_close_is_refused_as_such(tmp_path, monkeypatch):
    store = _world(tmp_path)
    for i in range(30):
        store.put_edge(f"up{i + 1}", f"up{i}", origin=True, propagate=ALL)
    store.put_edge("up0", "X", origin=True, propagate=ALL)
    monkeypatch.setattr(reach_mod, "CEILING", 10)
    with pytest.raises(Unterminated):
        Reach(store, P).can("X", "read")


def test_the_deny_index_s_literal_is_the_allow_bit():
    assert Mask.of((), allow=True).code == 512
