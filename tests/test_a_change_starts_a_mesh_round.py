"""A change starts a mesh sync round; the timed round is only the repair path.

Two real on-disk lattices share one spool plane. A write on node A, made through a second
connection as the API process makes it, wakes A's wait; A's round publishes it; B's wait sees A's
summary move and B's round pulls it. With an interval of an hour, the write is readable on B within
seconds."""
from __future__ import annotations

import time
import uuid

import pytest
from cryptography.fernet import Fernet

from mantle.mesh import rounds, sync


@pytest.fixture(autouse=True)
def _test_keys(monkeypatch):
    from mantle.services import content_crypto

    monkeypatch.setattr(content_crypto, "_default_master_key",
                        lambda p, c=None, *, may_create=False, creator_id=None: b"\x01" * 32)
    monkeypatch.setattr(content_crypto, "_default_collection_key",
                        lambda p, c, *, may_create=False, creator_id=None: b"\x02" * 32)
    rounds._signal.clear()
    yield
    rounds._signal.clear()


@pytest.fixture()
def mesh(tmp_path, monkeypatch):
    from mantle.db import lattice_api as la

    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "content.key").write_bytes(Fernet.generate_key())    # a test key, shared by both nodes
    monkeypatch.setenv(sync.MESH_SPOOL_DIR, str(tmp_path / "plane"))

    def node(name):
        s = la.open_database(str(tmp_path / ("%s.db" % name)), origin=name)
        s.keys_dir = keys
        return s

    def as_node(name):
        monkeypatch.setenv("EMBER_NODE_ID", name)

    return node, as_node


def _write(store):
    from mantle.db import lattice_api as la
    from mantle.entities.artifact import Artifact

    aid = str(uuid.uuid4())
    la.create_artifact(store, Artifact(id=aid, root_id=aid, collection_id=aid, content="hello",
                                       context={"title": "a change"}))
    return aid


def test_a_write_on_one_node_is_readable_on_its_peer_within_seconds(mesh, tmp_path):
    from mantle.db import lattice_api as la

    node, as_node = mesh
    a, b = node("node-a"), node("node-b")
    a_api = la.open_database(str(tmp_path / "node-a.db"), origin="node-a-api")
    wa = rounds.Waiter(a, interval=3600)
    wb = rounds.Waiter(b, interval=3600)
    for store, w, name in ((a, wa, "node-a"), (b, wb, "node-b"), (a, wa, "node-a")):
        as_node(name)
        w.before()
        sync.reconcile_via_s3(store)
        w.after()
    as_node("node-b")
    wb.before()                 # B is converged and waiting

    t0 = time.monotonic()
    aid = _write(a_api)         # the API process writes on A
    as_node("node-a")
    assert wa.wait() == "local"
    wa.before()
    sync.reconcile_via_s3(a)
    wa.after()
    as_node("node-b")
    assert wb.wait() == "peer"
    sync.reconcile_via_s3(b)
    assert b.artifacts.get_artifact(aid) is not None
    assert time.monotonic() - t0 < 15


def test_a_nudge_wakes_the_wait_at_once(mesh):
    node, as_node = mesh
    a = node("node-a")
    as_node("node-a")
    w = rounds.Waiter(a, interval=3600)
    w.before()
    w.after()
    rounds.nudge()
    t0 = time.monotonic()
    assert w.wait() == "local"
    assert time.monotonic() - t0 < 1


def test_with_no_change_the_timed_round_runs(mesh):
    node, as_node = mesh
    a = node("node-a")
    as_node("node-a")
    w = rounds.Waiter(a, interval=1.0)
    w.before()
    sync.reconcile_via_s3(a)
    w.after()
    assert w.wait() == "timer"


def test_an_artifact_write_nudges_the_mesh(mesh):
    node, _ = mesh
    node("node-a")
    rounds._signal.clear()
    from mantle.db import doc_boundary
    doc_boundary.emit_artifact_change({"id": "x"}, doc_boundary.CREATED)
    assert rounds._signal.is_set()


def test_a_store_opened_before_a_reshard_writes_at_the_new_resolution(mesh, tmp_path):
    from mantle.db import lattice_api as la

    node, _ = mesh
    a = node("node-a")
    api = la.open_database(str(tmp_path / "node-a.db"), origin="node-a-api")
    api.keys_dir = a.keys_dir
    va = sync._vertices(a)
    va.reshard(target=1)
    before = va.merkle_leaves()
    _write(api)
    tree = va.merkle_leaves()
    assert len(tree) == 1 and tree != before      # the write landed in a leaf the tree reads
    va.rebuild_merkle()
    assert va.merkle_leaves() == tree
