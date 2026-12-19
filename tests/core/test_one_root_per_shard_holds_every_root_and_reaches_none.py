"""Each shard has one root node above every root on its core (`mantle.core.shard`): owned by the
node's own principal, its only grant, and holding each root by an edge that conducts nothing. A
fresh shard and a migrated one end the same, and a grant on the shard root reaches no root and
nothing inside one."""
from __future__ import annotations

import os

from mantle.attenuation import ACTIONS, Mask
from mantle.core import peer, shard, share_preview
from mantle.core.reach import Reach
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store

FULL = Mask.of(ACTIONS).code


def _core(tmp_path) -> Core:
    secret = os.urandom(32)
    return Core(Store(str(tmp_path / "core.db")), lambda: secret)


def _world(core: Core) -> dict:
    """Two people's workspaces, each with a node inside."""
    a, b = core.session("alice"), core.session("bob")
    ws_a = a.create(content_type="application/vnd.agience.workspace+json",
                    context={"title": "A"})["id"]
    doc_a = a.create(content_type="text/markdown", context={"title": "a"}, parent=ws_a)["id"]
    ws_b = b.create(content_type="application/vnd.agience.workspace+json",
                    context={"title": "B"})["id"]
    doc_b = b.create(content_type="text/markdown", context={"title": "b"}, parent=ws_b)["id"]
    return {"ws_a": ws_a, "doc_a": doc_a, "ws_b": ws_b, "doc_b": doc_b}


def _holds_every_root(core: Core, top: str, w: dict) -> None:
    store = core.store
    for ws in (w["ws_a"], w["ws_b"]):
        into = [e for e in store.parents(ws) if e.src == top]
        assert len(into) == 1
        assert not into[0].origin and into[0].propagate == shard.NO_REACH
        assert store.node(ws).root_id == ws                    # a root keeps its own root
    assert store.owner_of(top) == shard.PRINCIPAL
    assert store.owner_of(w["ws_a"]) == "alice"
    rows = store.connect().execute("SELECT grantee, mask FROM grants WHERE resource = ?",
                                   (top,)).fetchall()
    assert rows == [(shard.PRINCIPAL, FULL)]


def test_a_fresh_shard_holds_each_root_as_it_is_made(tmp_path):
    core = _core(tmp_path)
    top = shard.ensure(core)
    w = _world(core)
    _holds_every_root(core, top, w)
    assert shard.ensure(core) == top                           # one root, made once


def test_a_migrated_shard_holds_the_roots_it_already_had(tmp_path):
    core = _core(tmp_path)
    w = _world(core)                                           # roots made before the shard root
    assert shard.root_of(core.store) is None
    top = shard.ensure(core)
    _holds_every_root(core, top, w)


def test_no_grant_on_the_shard_root_reaches_any_root_or_what_is_inside(tmp_path):
    core = _core(tmp_path)
    top = shard.ensure(core)
    w = _world(core)
    core.store.put_grant(GrantRow("g-all", "mallory", top, FULL, "active"))
    for who in ("mallory", shard.PRINCIPAL):
        reach = Reach(core.store, who)
        assert reach.held_on(top) == frozenset(ACTIONS)
        for node in w.values():
            assert reach.held_on(node) == frozenset(), (who, node)
    # a deny on the shard root narrows nothing below it
    core.store.put_grant(GrantRow("d-alice", "alice", top,
                                     Mask.of(ACTIONS, allow=False).code, "active"))
    assert Reach(core.store, "alice").held_on(w["doc_a"]) == frozenset(ACTIONS)


def test_the_shard_root_is_never_a_parent_a_share_preview_names(tmp_path):
    core = _core(tmp_path)
    shard.ensure(core)
    w = _world(core)
    assert share_preview._parents(core.store, w["doc_a"]) == [w["ws_a"]]
    assert share_preview._parents(core.store, w["ws_a"]) == []


def test_the_shard_root_stays_on_its_shard_when_a_peer_round_runs(tmp_path):
    core = _core(tmp_path)
    top = shard.ensure(core)
    _world(core)
    keys = [k for k, _ in peer.fingerprints(core.store)]
    assert not [k for k in keys if top in peer._split(k)]
