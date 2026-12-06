"""A file written inside a store write is fsync'd after the write lock is released.

The store has one write lock. A note's edit writes its bytes to the local content tier inside it,
and an fsync on a busy disk can take minutes: held across it, every other write waits, and a
request's write gives up with a 503 (an invite, a first sign-in's inbox). So inside the lock a
file is published at once and its fsyncs run as the lock is released, before the store call
returns: another writer takes the lock meanwhile, and the caller is still told of its write only
once the file is on disk.
"""
from __future__ import annotations

import os
import threading
import time

import pytest

from mantle import atomic_file
from mantle.db.seq import LatticeConn, bounded_write_wait


@pytest.fixture
def db(tmp_path):
    db = LatticeConn(str(tmp_path / "store.db"))
    with db.write() as cur:
        cur.execute("CREATE TABLE IF NOT EXISTS t (x)")
    return db


def _held(conn) -> bool:
    """Is the store's write lock held (by any thread)? Asked from a thread of its own, since the
    lock is reentrant for its holder."""
    out = []

    def probe():
        got = conn._wlock.acquire(blocking=False)
        if got:
            conn._wlock.release()
        out.append(not got)

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return out[0]


def _count(db):
    with db.conn() as c:
        return c.execute("SELECT COUNT(*) FROM t").fetchone()[0]


def test_the_fsyncs_run_once_the_lock_is_released_and_before_the_write_returns(db, tmp_path,
                                                                                monkeypatch):
    seen = []
    real = os.fsync

    def fsync(fd):
        seen.append(_held(db))
        return real(fd)

    monkeypatch.setattr(atomic_file.os, "fsync", fsync)
    blob = tmp_path / "cas" / "ab" / "blob"
    with db.write() as cur:
        atomic_file.write_atomic(blob, b"the note's new body")
        assert blob.read_bytes() == b"the note's new body", "published at once, inside the write"
        cur.execute("INSERT INTO t VALUES (1)")
        assert seen == [], "no fsync while the write lock is held"
    assert seen and not any(seen), "the file and its directory are fsync'd after the release"
    assert len(seen) >= (1 if os.name == "nt" else 2)


def test_another_write_takes_the_lock_while_a_slow_fsync_runs(db, tmp_path, monkeypatch):
    in_fsync, disk_done = threading.Event(), threading.Event()
    real = os.fsync
    writer_returned = threading.Event()

    def slow_fsync(fd):
        if threading.current_thread().name == "editor":
            in_fsync.set()
            disk_done.wait(10)
        return real(fd)

    monkeypatch.setattr(atomic_file.os, "fsync", slow_fsync)

    def edit():
        with db.write() as cur:
            atomic_file.write_atomic(tmp_path / "blob", b"bytes")
            cur.execute("INSERT INTO t VALUES (1)")
        writer_returned.set()

    threading.Thread(target=edit, name="editor", daemon=True).start()
    assert in_fsync.wait(10)
    started = time.monotonic()
    with bounded_write_wait(1.0):
        with db.write() as cur:
            cur.execute("INSERT INTO t VALUES (2)")
    assert time.monotonic() - started < 1.0, "the second write waited on the first one's fsync"
    assert not writer_returned.is_set(), "the edit returns only once its file is on disk"
    disk_done.set()
    assert writer_returned.wait(10)
    assert _count(db) == 2


def test_a_write_lock_taken_inside_another_leaves_the_syncs_to_the_outer_one(db, tmp_path,
                                                                             monkeypatch):
    other = LatticeConn(str(tmp_path / "other.db"))
    synced = []
    real = os.fsync

    def fsync(fd):
        synced.append((_held(db), _held(other)))
        return real(fd)

    monkeypatch.setattr(atomic_file.os, "fsync", fsync)
    with db.write():
        atomic_file.write_atomic(tmp_path / "outer", b"o")
        with other.write():
            atomic_file.write_atomic(tmp_path / "inner", b"i")
        assert synced == [], "the inner release syncs nothing while the outer lock is held"
    assert synced and all(s == (False, False) for s in synced)


def test_outside_a_store_write_a_file_syncs_itself(tmp_path, monkeypatch):
    seen = []
    real = os.fsync
    monkeypatch.setattr(atomic_file.os, "fsync", lambda fd: (seen.append(fd), real(fd))[1])
    atomic_file.write_atomic(tmp_path / "blob", b"x")
    assert seen, "a write with no store lock held fsyncs before it returns"
