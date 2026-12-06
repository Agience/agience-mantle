"""The local SSE index is opened once per file, not once per request.

Every index write, remove and recall asks `wiring._build_sse_store` for a store. Opening one is a
new SQLite connection, a schema transaction and an analyzer-generation check that may scan every
owner, so building one per request made the index's own bookkeeping the server's main CPU cost
under steady writes. The store is shared for the life of the process; a file that has gone away
gets a fresh store.
"""
from __future__ import annotations

import logging
import os

import pytest

from mantle.search.mantle import wiring
from mantle.search.mantle.sse.sqlite_stores import SqlitePostingStore


@pytest.fixture
def local_index(tmp_path, monkeypatch):
    monkeypatch.setenv("MANTLE_SSE_STORE", "file")
    monkeypatch.setenv("MANTLE_SSE_DIR", str(tmp_path))
    wiring.reset_file_sse_stores()
    yield tmp_path
    wiring.reset_file_sse_stores()


def _opens(caplog) -> int:
    return sum("local index at" in r.getMessage() for r in caplog.records)


def test_repeated_requests_share_one_store(local_index, caplog):
    caplog.set_level(logging.INFO, logger=wiring.logger.name)
    first = wiring._build_sse_store()
    second = wiring._build_sse_store()
    assert isinstance(first, SqlitePostingStore)
    assert second is first
    assert _opens(caplog) == 1


def test_segments_keep_their_own_files(local_index):
    live = wiring._build_sse_store("live")
    other = wiring._build_sse_store(wiring.LEGACY_DRAFT_SEGMENT)
    assert wiring._segment_prefixes("live")[1] != wiring._segment_prefixes(
        wiring.LEGACY_DRAFT_SEGMENT)[1]
    assert live is not other
    assert wiring._build_sse_store("committed") is live


def test_a_removed_file_gets_a_fresh_store(local_index, caplog):
    caplog.set_level(logging.INFO, logger=wiring.logger.name)
    first = wiring._build_sse_store()
    path = wiring.local_sse_path(wiring._segment_prefixes("live")[1])
    first.close()
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(path + suffix):
            os.remove(path + suffix)
    second = wiring._build_sse_store()
    assert second is not first
    assert os.path.exists(path)
    assert _opens(caplog) == 2


def test_a_different_directory_is_a_different_store(local_index, tmp_path_factory, monkeypatch):
    first = wiring._build_sse_store()
    monkeypatch.setenv("MANTLE_SSE_DIR", str(tmp_path_factory.mktemp("other")))
    assert wiring._build_sse_store() is not first


def test_a_reset_closes_every_live_thread_s_connection(local_index):
    """A server's worker threads outlive any one request, so a reset closes the connection each
    live thread holds, not only the caller's."""
    import sqlite3
    import threading

    store = wiring._build_sse_store()
    conns = []
    opened, done = threading.Event(), threading.Event()

    def _work():
        conns.append(store._conn())
        opened.set()
        done.wait(10)

    worker = threading.Thread(target=_work)
    worker.start()
    try:
        assert opened.wait(10)
        conns.append(store._conn())
        assert len(set(map(id, conns))) == 2
        wiring.reset_file_sse_stores()
        for c in conns:
            with pytest.raises(sqlite3.ProgrammingError):
                c.execute("SELECT 1")
    finally:
        done.set()
        worker.join()
