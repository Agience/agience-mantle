"""A write that publishes and a publish outside a write never deadlock, and `/status` answers.

An event appended from inside a store write (an artifact update inside an adopt, a state collapse)
and one appended from outside any write both need the store's write lock and the event log's own
lock. Taken in opposite orders, each thread holds the lock the other wants: every later writer
queues behind them, the worker pool fills, and the node stops answering. The log takes the store's
write lock first and its own second, in both cases, so the two cannot cross.

`/status` reads the store on two threads of its own and answers `busy` from the event loop when
those reads do not come back, so a node in that state still says so.
"""
from __future__ import annotations

import asyncio
import pathlib
import sys
import threading
import time

import pytest

BACKEND = pathlib.Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from mantle.db import lattice_api                                       # noqa: E402
from mantle.events import event_bus                                     # noqa: E402
from mantle.events.row_feed import KeptLog                               # noqa: E402

#: Long enough for a deadlocked pair to show; a working pair finishes in milliseconds.
JOIN_S = 10.0


@pytest.fixture
def store(tmp_path):
    return lattice_api.LatticeDatabase(str(tmp_path / "order.db"), origin="node-a")


@pytest.fixture
def log(store):
    made = KeptLog(store.conn, getattr(store, "origin", None) or "mantle")
    yield made
    event_bus.set_event_log(None)


def _event(name: str) -> event_bus.Event:
    return event_bus.Event(name=name, payload={"n": name})


def test_an_append_inside_a_write_and_one_outside_it_both_finish(store, log):
    """The interleaving that hung the node, forced: the writer holds the store's write lock, the
    publisher starts its append while it is held, and only then does the writer append.

    Under the crossed order the publisher holds the log's lock waiting for the write lock, and the
    writer holds the write lock waiting for the log's lock; neither thread ever finishes."""
    in_write, publisher_started = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def writer():
        try:
            with store.conn.write():
                in_write.set()
                publisher_started.wait(5)
                time.sleep(0.3)                    # the publisher reaches the locks first
                log.append(_event("inside.write"))
        except BaseException as e:                 # noqa: BLE001 - reported below
            errors.append(e)

    def publisher():
        try:
            in_write.wait(5)
            publisher_started.set()
            log.append(_event("outside.write"))
        except BaseException as e:                 # noqa: BLE001 - reported below
            errors.append(e)

    threads = [threading.Thread(target=writer, daemon=True),
               threading.Thread(target=publisher, daemon=True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(JOIN_S)
    stuck = [t for t in threads if t.is_alive()]
    assert not stuck, "an append inside a write and one outside it deadlocked"
    assert not errors, errors

    assert sorted(e.name for e in log.read_since(None)) == ["inside.write", "outside.write"]


def test_many_writers_and_publishers_all_finish(store, log):
    """The same two paths, many times over, on more threads than the pool a stuck node fills."""
    def writer():
        for _ in range(20):
            with store.conn.write():
                log.append(_event("inside.write"))

    def publisher():
        for _ in range(20):
            log.append(_event("outside.write"))

    threads = [threading.Thread(target=fn, daemon=True)
               for fn in (writer, publisher) * 4]
    for t in threads:
        t.start()
    for t in threads:
        t.join(JOIN_S)
    assert not [t for t in threads if t.is_alive()], "writers and publishers deadlocked"


def test_status_answers_busy_when_its_reads_do_not_return(monkeypatch):
    """`/status` answers from the event loop even when every read it makes is stuck."""
    from mantle import main

    release = threading.Event()

    def stuck():
        release.wait(30)
        return {"store": "lattice", "store_status": True}

    monkeypatch.setattr(main, "_backend_status", stuck)
    monkeypatch.setattr(main, "STATUS_TIMEOUT_S", 0.5)
    monkeypatch.setattr(main, "_status_limiter", None)
    try:
        started = time.monotonic()
        answer = asyncio.run(main.check_backend_status())
        took = time.monotonic() - started
    finally:
        release.set()
    assert took < 5, f"/status took {took:.1f}s"
    assert answer["store_status"] is False
    assert answer["status"] == "busy"


def test_status_answers_with_the_store_reads_when_they_return(monkeypatch):
    from mantle import main

    monkeypatch.setattr(main, "_backend_status", lambda: {"store": "lattice", "store_status": True})
    monkeypatch.setattr(main, "_status_limiter", None)
    assert asyncio.run(main.check_backend_status()) == {"store": "lattice", "store_status": True}
