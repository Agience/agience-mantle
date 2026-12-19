"""The durable feed records changes in the order they were committed.

The log row is written inside the same transaction as the change it announces, so concurrent
writers cannot interleave: whichever write commits first also holds the lower log seq. A write
that rolls back leaves no log row, because the row was part of the transaction that was undone.
Delivery to live subscribers happens after commit, so nobody hears of a change that did not land.
"""
from __future__ import annotations

import asyncio
import threading

import pytest

from mantle.events import event_bus

pytestmark = pytest.mark.usefixtures("content_keys")

WRITERS = 4
PER_WRITER = 60


@pytest.fixture
def store(tmp_path):
    from mantle.db import lattice_api
    return lattice_api.LatticeDatabase(str(tmp_path / "order.db"), origin="node-a")


@pytest.fixture
def log(store):
    loop = asyncio.new_event_loop()
    runner = threading.Thread(target=loop.run_forever, daemon=True)
    runner.start()
    event_bus.set_event_loop(loop)
    from mantle.events.row_feed import RowFeed
    log = RowFeed(store.conn)
    event_bus.set_event_log(log)
    yield log
    event_bus.set_event_log(None)
    loop.call_soon_threadsafe(loop.stop)
    runner.join(timeout=5)
    loop.close()
    event_bus._loop = None


def _commit_order(store, ids):
    """Each artifact's first vertex seq. Writes hold the store's write lock for their whole
    transaction, so vertex seq order is commit order."""
    first = {}
    rows = store.conn.read().execute("SELECT id, root_id, _seq FROM vertex").fetchall()
    for vid, root, seq in rows:
        for key in (vid, root):
            if key in ids and (key not in first or seq < first[key]):
                first[key] = seq
    return sorted(first, key=first.get)


def test_concurrent_creates_are_logged_in_commit_order(store, log):
    from mantle.db import lattice_api
    from mantle.entities.artifact import Artifact

    created = []
    errors = []
    start = threading.Barrier(WRITERS)

    def writer(n):
        try:
            start.wait()
            for i in range(PER_WRITER):
                artifact = Artifact(collection_id="", name=f"w{n}-{i}", content="",
                                    created_by=f"u-{n}")
                lattice_api.create_artifact(store, artifact)
                created.append(artifact.id)
        except Exception as exc:  # surfaced below, with the thread's own traceback lost
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(WRITERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors, errors
    assert len(created) == WRITERS * PER_WRITER

    ids = set(created)
    logged = [e.artifact_id for e in log.read_since(None, limit=10_000)
              if e.name == "artifact.created" and e.artifact_id in ids]
    assert sorted(logged) == sorted(ids), "every create is logged exactly once"
    assert logged == _commit_order(store, ids)


def test_a_rolled_back_write_leaves_no_log_row(store, log):
    from mantle.db import lattice_api
    from mantle.entities.artifact import Artifact

    before = log.head()
    artifact = Artifact(collection_id="", name="gone", content="", created_by="u-1")
    with pytest.raises(RuntimeError):
        with store.conn.write():
            lattice_api.create_artifact(store, artifact)
            raise RuntimeError("undo")

    assert log.read_since(before) == []
    assert store.conn.read().execute(
        "SELECT COUNT(*) FROM vertex WHERE id = ? OR root_id = ?",
        (artifact.id, artifact.id)).fetchone()[0] == 0
