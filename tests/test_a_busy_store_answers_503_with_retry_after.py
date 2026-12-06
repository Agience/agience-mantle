"""A write that cannot take the store's write lock in time answers 503 with Retry-After.

SQLite has one writer at a time. A request's write waits up to `MANTLE_WRITE_WAIT_S` (10 s) for
the write lock; past that it writes nothing and raises `StoreBusy`, which the app answers 503 with
`Retry-After`, so the caller sends it again instead of hanging behind a long write. A background
job's write, outside any request, waits for as long as it takes.
"""
from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from mantle.db.seq import LatticeConn, StoreBusy, bounded_write_wait

from ._routes import unmount


def _holding(db):
    """A thread that holds the write lock until released; (release, done)."""
    taken, release, done = threading.Event(), threading.Event(), threading.Event()

    def hold():
        with db.write():
            taken.set()
            release.wait(10)
        done.set()

    threading.Thread(target=hold, daemon=True).start()
    assert taken.wait(10)
    return release, done


def _writes(db):
    with db.conn() as c:
        return c.execute("SELECT COUNT(*) FROM t").fetchone()[0]


@pytest.fixture
def db(tmp_path):
    db = LatticeConn(str(tmp_path / "store.db"))
    with db.write() as cur:
        cur.execute("CREATE TABLE IF NOT EXISTS t (x)")
    return db


def test_a_bounded_write_behind_a_long_one_is_refused_and_writes_nothing(db):
    release, done = _holding(db)
    started = time.monotonic()
    with bounded_write_wait(0.2), pytest.raises(StoreBusy) as busy:
        with db.write() as cur:
            cur.execute("INSERT INTO t VALUES (1)")
    assert time.monotonic() - started < 5
    assert busy.value.retry_after_s >= 1
    release.set()
    assert done.wait(10)
    assert _writes(db) == 0


def test_an_unbounded_write_waits_for_the_lock_and_lands(db):
    release, done = _holding(db)
    landed = threading.Event()

    def write():
        with db.write() as cur:
            cur.execute("INSERT INTO t VALUES (1)")
        landed.set()

    threading.Thread(target=write, daemon=True).start()
    assert not landed.wait(0.3), "it waits while the lock is held"
    release.set()
    assert landed.wait(10)
    assert _writes(db) == 1


def test_a_nested_write_inside_a_bound_joins_its_transaction(db):
    with bounded_write_wait(0.01):
        with db.write() as cur:
            cur.execute("INSERT INTO t VALUES (1)")
            with db.write() as inner:
                inner.execute("INSERT INTO t VALUES (2)")
    assert _writes(db) == 2


def test_the_app_answers_a_busy_store_503_with_retry_after(monkeypatch):
    from mantle import main

    seen = {}

    def busy():
        seen["wait"] = __import__("mantle.db.seq", fromlist=["_WRITE_WAIT"])._WRITE_WAIT.get()
        raise StoreBusy("the store is busy with another write", retry_after_s=4)

    monkeypatch.setenv("MANTLE_WRITE_WAIT_S", "2.5")
    main.app.add_api_route("/__test_busy", busy, methods=["POST"])
    try:
        r = TestClient(main.app, raise_server_exceptions=False).post("/__test_busy")
    finally:
        unmount(main.app, "/__test_busy")
    assert r.status_code == 503
    assert r.headers.get("retry-after") == "4"
    assert "busy" in r.json()["detail"]
    assert seen["wait"] == 2.5, "a request's writes run under the bounded wait"


@pytest.mark.parametrize("raw, want", [("", 10.0), ("3", 3.0), ("0", None), ("x", 10.0)])
def test_the_wait_is_read_from_its_setting(monkeypatch, raw, want):
    from mantle import main
    monkeypatch.setenv("MANTLE_WRITE_WAIT_S", raw)
    assert main._write_wait_s() == want
