"""Goldens for the aperture stop (B-1227).

The context walk has no depth or node bound: it stops at the first hop that admits no new node.
On each fixture the walk must equal an independent fixpoint closure over the fixture's own edge
list, and the hop count at saturation is recorded so a change to the walk's shape shows up here.

An edge `(context, member)` means `member` sits in `context`, so the walk from `context` reaches
`member`. Containment is a separate map from a container to what it holds.
"""

from __future__ import annotations

import pytest

from mantle.attenuation import TOP
from mantle.db.lattice_api import LatticeDatabase
from mantle.services import context_service as cs

FIXTURES = {
    # name: (seed, context edges, containment, hops at saturation)
    "chain": ("n0", [(f"n{i}", f"n{i + 1}") for i in range(5)], {}, 5),
    "diamond": ("a", [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")], {}, 2),
    "cycle": ("a", [("a", "b"), ("b", "c"), ("c", "a")], {}, 2),
    "wide fan": ("org", [("org", f"leaf-{i}") for i in range(20)], {}, 1),
    "nested containment": (
        "org", [("org", "proj"), ("m1", "deep")], {"proj": {"m1", "m2"}}, 2),
}


def _closure(seed, edges, containment):
    """Everything reachable from `seed` by context edges and containment, seed excluded."""
    out = set()
    frontier = {seed}
    while frontier:
        nxt = set()
        for node in frontier:
            nxt |= {m for c, m in edges if c == node}
            nxt |= containment.get(node, set())
        nxt -= out | {seed}
        out |= nxt
        frontier = nxt
    return out


@pytest.fixture
def db(tmp_path):
    return LatticeDatabase(str(tmp_path / "goldens.db"), origin="test-goldens")


@pytest.mark.parametrize("name", list(FIXTURES))
def test_the_walk_equals_the_full_closure(db, name):
    seed, edges, containment, hops = FIXTURES[name]
    for context, member in edges:
        cs.set_context(db, member, context, propagate=TOP)

    def expand(_db, roots, _action):
        return set().union(*(containment.get(r, set()) for r in roots))

    got = cs.reach(db, [seed], "read", within=cs.UNCONFINED,
                   expand_containment=expand if containment else None)
    assert got.ids == _closure(seed, edges, containment)
    assert got.depth == hops
