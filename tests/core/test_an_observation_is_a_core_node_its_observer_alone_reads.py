"""Each observation is a node of its own on the core, under its observer's Observations root
(`events.observation.record_on_core`): one per occurrence, never collapsed. Its observer reads it
and a reader of what it found does not, a search never finds the query it records, and one past
its root's retention is erased by the purge with nothing left behind (observations do not sync).
"""
from __future__ import annotations

import os
import time

import pytest

from mantle.core import shard
from mantle.core.reach import Reach
from mantle.core.service import Core, NotFound
from mantle.core.store import Store
from mantle.events import observation as obs


def _core(tmp_path) -> Core:
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    shard.ensure(core)
    return core


def _world(core):
    """Bob's workspace holding a note Alice may read, and Alice's search that found it."""
    bob = core.session("bob")
    ws = bob.create(content_type="application/vnd.agience.workspace+json",
                    context={"title": "Bob's"})["id"]
    note = bob.create(content_type="text/markdown", context={"title": "plans"}, parent=ws,
                      content="the zebra plan")["id"]
    from mantle.core.store import GrantRow
    core.store.put_grant(GrantRow("g-alice", "alice", ws, obs_mask(), "active"))
    payload = {"tool": "recall", "result": "allowed", "principal_id": "alice",
               "query": "secret zebra", "artifacts": [{"id": note, "collection_id": ws}]}
    return ws, note, payload


def obs_mask() -> int:
    from mantle.attenuation import ACTIONS, Mask
    return Mask.of(ACTIONS).code


def test_each_observation_is_its_own_node_under_the_observer_s_root(tmp_path):
    core = _core(tmp_path)
    ws, note, payload = _world(core)
    first = obs.record_on_core(core, "alice", payload)
    second = obs.record_on_core(core, "alice", payload)
    root = obs.core_root_id("alice")
    assert first != second                                     # never collapsed
    made = {n.id for n in core.store.made_in(root, obs.OBSERVATION_CONTENT_TYPE)}
    assert made == {first, second}
    assert core.store.owner_of(root) == "alice"
    assert core.session("alice").read(first)["content"]["query"] == "secret zebra"
    held = [e for e in core.store.parents(root) if e.src == shard.root_of(core.store)]
    assert held and held[0].propagate == shard.NO_REACH       # under the shard root, no reach


def test_a_reader_of_what_it_found_cannot_read_the_observation(tmp_path):
    core = _core(tmp_path)
    ws, note, payload = _world(core)
    oid = obs.record_on_core(core, "alice", payload)
    for who in ("bob",):                                       # Bob holds the hit's container
        assert Reach(core.store, who).held_on(oid) == frozenset()
        with pytest.raises(NotFound):
            core.session(who).read(oid)


def test_a_search_never_finds_the_query_an_observation_records(tmp_path):
    core = _core(tmp_path)
    ws, note, payload = _world(core)
    oid = obs.record_on_core(core, "alice", payload)
    assert oid not in {h["id"] for h in core.session("alice").search("secret")}
    assert note in {h["id"] for h in core.session("alice").search("zebra")}   # the search works


def test_an_observation_past_its_retention_is_erased_and_leaves_nothing(tmp_path):
    core = _core(tmp_path)
    ws, note, payload = _world(core)
    old = obs.record_on_core(core, "alice", payload)
    later = time.time() + (obs.RETENTION_DAYS + 1) * 86400
    fresh = obs.record_on_core(core, "alice", payload)
    with core.store.connect() as cx:
        cx.execute("UPDATE nodes SET created_at = ? WHERE id = ?", (later, fresh))
    counts = core.purge_expired(at=later)
    assert counts["observations"] == 1
    assert core.store.node(old) is None and core.store.node(fresh) is not None
    assert not core.store.connect().execute(
        "SELECT 1 FROM edges WHERE dst = ?", (old,)).fetchall()
    assert core.store.node(note) is not None                  # what it found is untouched
