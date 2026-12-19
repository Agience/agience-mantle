"""The core's peer round runs over the mesh plane (`mantle.mesh.core_plane`): two nodes that share a
plane and no connection bring their cores in line. A node, an edge and a grant written on one
node's core are read on the other's after each node's round, the grant signed by the mesh
authority key and verified on arrival; a round after they are in line moves nothing; and a core
write wakes the mesh daemon's next round. A node that opts in runs the round itself from serve
(`core_plane.serve`), with no daemon: at start, on a write and on a timer.
"""
from __future__ import annotations

import asyncio
import os

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle.attenuation import Mask
from mantle.core.peer import CorePeer
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.mesh import core_plane, rounds
from mantle.mesh.carrier import SpoolPlane
from mantle.search.mantle.oracle import FernetMasterKeyStore

WORKSPACE = "application/vnd.agience.workspace+json"
ALICE, BOB = "alice", "bob"
READ = Mask.of(("read",)).code


def _nodes(tmp_path):
    custody = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    key = Ed25519PrivateKey.generate()

    def core(name):
        secret = os.urandom(32)
        return Core(Store(str(tmp_path / f"{name}.db")), lambda: secret, keyring=custody)

    first, second = core("first"), core("second")
    return (SpoolPlane(tmp_path / "plane"),
            first, CorePeer(first.store, signer=key, authority=key.public_key()),
            second, CorePeer(second.store, authority=key.public_key()))


def test_a_node_an_edge_and_a_grant_written_on_one_core_are_read_on_the_other(tmp_path):
    plane, first, a, second, b = _nodes(tmp_path)
    s = first.session(ALICE)
    space = s.create(content_type=WORKSPACE, context={"title": "Notes"})["id"]
    note = s.create(content_type="text/markdown", context={"title": "plan"},
                    content="first draft", parent=space)["id"]
    first.store.put_grant(GrantRow("share:bob", BOB, note, READ, "active"))

    assert core_plane.round_for(plane, "node-a", a)["published"] > 0
    moved = core_plane.round_for(plane, "node-b", b)

    assert moved["pulled"]["node-a"]["applied"] > 0
    assert second.session(ALICE).read(note)["content"] == "first draft"
    assert [e.src for e in second.store.parents(note)] == [space]
    assert second.session(BOB).read(note)["content"] == "first draft"
    assert b.stats.get("refused_unsigned_grants", 0) == 0

    core_plane.round_for(plane, "node-a", a)
    again = core_plane.round_for(plane, "node-b", b)
    assert again["published"] == 0 and again["pulled"]["node-a"]["asked"] == 0


def test_a_write_on_the_second_node_reaches_the_first(tmp_path):
    plane, first, a, second, b = _nodes(tmp_path)
    space = first.session(ALICE).create(content_type=WORKSPACE, context={"title": "Notes"})["id"]
    core_plane.round_for(plane, "node-a", a)
    core_plane.round_for(plane, "node-b", b)

    added = second.session(ALICE).create(content_type="text/markdown", context={"title": "later"},
                                         content="written on the second node", parent=space)["id"]
    core_plane.round_for(plane, "node-b", b)
    core_plane.round_for(plane, "node-a", a)

    assert first.session(ALICE).read(added)["content"] == "written on the second node"


def test_a_node_with_no_published_copy_is_not_pulled(tmp_path):
    plane, first, a, *_ = _nodes(tmp_path)
    assert core_plane.round_for(plane, "node-a", a)["pulled"] == {}
    assert core_plane.nodes(plane) == ["node-a"]


def test_a_core_write_wakes_the_mesh_round(monkeypatch):
    from mantle.core import router
    from mantle.events import event_bus
    monkeypatch.setattr(event_bus, "emit_artifact_event_sync", lambda *a, **k: None)
    rounds._signal.clear()
    router.to_bus("artifact.created", {"id": "n-1"}, "c-1", ALICE)
    assert rounds._signal.is_set()
    rounds._signal.clear()


def test_the_daemon_s_round_runs_the_node_s_core_on_its_plane(tmp_path, monkeypatch):
    """`core_plane.run`, which the mesh daemon calls each round, takes the node's core and its mesh
    plane."""
    from mantle.core import router
    from mantle.mesh import sync
    plane, first, _a, second, b = _nodes(tmp_path)
    first.session(ALICE).create(content_type=WORKSPACE, context={"title": "Notes"})
    monkeypatch.setattr(router, "open_core", lambda: first)
    monkeypatch.setattr(sync, "_mesh_s3", lambda store: plane)
    assert core_plane.run(object(), "node-a")["published"] > 0

    assert core_plane.round_for(plane, "node-b", b)["pulled"]["node-a"]["applied"] > 0


def _serving(tasks):
    async def stop():
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return stop()


def test_two_nodes_that_opt_in_carry_a_write_over_a_spool_plane_with_no_daemon(tmp_path,
                                                                              monkeypatch):
    """Each node runs its own round from serve (`core_plane.serve`): a note and its grant written
    on the first node's core are read on the second's, through a spool plane, with no mesh daemon
    running."""
    from mantle.mesh import sync
    _plane, first, a, second, b = _nodes(tmp_path)
    monkeypatch.setenv(sync.MESH_SPOOL_DIR, str(tmp_path / "plane"))

    async def go():
        tasks = [asyncio.create_task(core_plane.serve(object(), node, peer=lambda p=p: p,
                                                      interval=0.2, tick=0.05))
                 for node, p in (("node-a", a), ("node-b", b))]
        try:
            s = first.session(ALICE)
            space = s.create(content_type=WORKSPACE, context={"title": "Notes"})["id"]
            note = s.create(content_type="text/markdown", context={"title": "plan"},
                            content="written on the first node", parent=space)["id"]
            first.store.put_grant(GrantRow("share:bob", BOB, note, READ, "active"))
            rounds.nudge()
            for _ in range(200):
                try:
                    return second.session(BOB).read(note)["content"]
                except Exception:
                    await asyncio.sleep(0.05)
            return None
        finally:
            await _serving(tasks)

    assert asyncio.run(go()) == "written on the first node"


def test_a_write_starts_the_node_s_next_round_before_its_timer(monkeypatch):
    """The served round runs once at start, then at once on a write (`rounds.nudge`), well inside
    its interval, on the node's own core (`core.router.get_core`, which makes one where there is
    none); and a cancel ends it."""
    from mantle.core import router
    core = type("C", (), {"store": object()})()
    monkeypatch.setattr(router, "get_core", lambda: core)
    ran = []
    monkeypatch.setattr(core_plane, "_round", lambda store, node, p: ran.append((node, p.core)))

    async def go():
        task = asyncio.create_task(core_plane.serve(object(), "node-a", interval=60, tick=0.05))
        try:
            for _ in range(100):
                if ran:
                    break
                await asyncio.sleep(0.02)
            rounds.nudge()
            for _ in range(100):
                if len(ran) > 1:
                    break
                await asyncio.sleep(0.02)
        finally:
            await _serving([task])
        return task

    task = asyncio.run(go())
    assert ran[:2] == [("node-a", core), ("node-a", core)]
    assert task.cancelled()


def test_only_a_node_that_names_its_mesh_id_and_turns_core_peering_on_runs_its_round(monkeypatch):
    monkeypatch.delenv("EMBER_NODE_ID", raising=False)
    monkeypatch.delenv(core_plane.PEERING, raising=False)
    assert core_plane.opted_in() is None
    monkeypatch.setenv("EMBER_NODE_ID", "node-a")
    assert core_plane.opted_in() is None
    monkeypatch.setenv(core_plane.PEERING, "1")
    assert core_plane.opted_in() == "node-a"
    monkeypatch.delenv("EMBER_NODE_ID")
    assert core_plane.opted_in() is None
