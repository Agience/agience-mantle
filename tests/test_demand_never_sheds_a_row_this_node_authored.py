"""The demand cache sheds only reached copies of others' rows, never a row this node authored.

`touch` gave a demand entry to any held row, own-authored included, and `evict` takes every demand
entry as a candidate, so a row reached (or read) here and authored here could be deleted by the
sweep, against what the module promises. A row whose `_origin` is this store's carries no demand
entry, so the sweep can never select it.
"""
from __future__ import annotations

from types import SimpleNamespace

from mantle.db import open_lattice
from mantle.mesh import demand

ORIGIN = "test-origin"


def _store(tmp_path):
    L = open_lattice(str(tmp_path / "lat.db"), origin=ORIGIN, leaves=16)
    return L, SimpleNamespace(artifacts=L.artifacts)


def test_a_row_authored_here_survives_a_reach_and_an_eviction_to_nothing(tmp_path):
    L, store = _store(tmp_path)
    L.artifacts.put_artifact({"id": "own-1", "content_type": "text/plain", "name": "own"})
    assert L.artifacts.version_of("own-1")[0] == ORIGIN, "the fixture must author the row here"

    demand.touch(store, "own-1")
    demand.touch(store, "own-1")
    assert L.artifacts.demand_get("own-1") is None, "an own row is authored, not reached: no demand"

    got = demand.evict(store, budget=0)
    assert got["evicted"] == 0
    assert L.artifacts.get_artifact("own-1") is not None, "the sweep shed a row this node authored"


def test_a_reached_copy_still_gains_demand(tmp_path):
    L, store = _store(tmp_path)
    L.artifacts.put_artifact({"id": "own-1", "content_type": "text/plain", "name": "own"})
    real = L.artifacts.version_of

    def foreign(aid):
        o, s = real(aid)
        return ("another-node", s)
    L.artifacts.version_of = foreign            # the row as a copy reached from another node
    demand.touch(store, "own-1")
    assert L.artifacts.demand_get("own-1")["mass"] == 1.0
