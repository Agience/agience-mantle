"""A writer holding the store's write lock never stops the event loop.

Every route, `/health` among them, is served from one event loop, and every write publishes an
event whose log append takes the store's write lock. The append runs off the loop, so a writer
that holds the lock waits only its own thread. A loop that stops answering anyway is caught by the
watchdog, which writes every thread's stack and stops the process so the service manager restarts
it.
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
from mantle.services.loop_watchdog import LoopWatchdog                  # noqa: E402

#: How long the holder keeps the lock. A loop blocked on it answers no sooner than this.
HOLD_S = 3.0
#: How soon a free loop answers.
ANSWER_S = 1.0


@pytest.fixture
def store(tmp_path):
    return lattice_api.LatticeDatabase(str(tmp_path / "held.db"), origin="node-a")


@pytest.fixture
def log(store):
    made = KeptLog(store.conn, getattr(store, "origin", None) or "mantle")
    event_bus.set_event_log(made)
    yield made
    event_bus.set_event_log(None)
    event_bus.set_event_loop(None)


def _hold_the_write_lock(store) -> tuple[threading.Event, threading.Event, threading.Thread]:
    """A writer that takes the lock, says so, and keeps it until released or HOLD_S passes."""
    held, release = threading.Event(), threading.Event()

    def writer():
        with store.conn.write():
            held.set()
            release.wait(HOLD_S)

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    assert held.wait(5), "the writer never took the lock"
    return held, release, t


def test_a_publish_on_the_loop_does_not_wait_on_a_held_write_lock(store, log):
    _held, release, writer = _hold_the_write_lock(store)

    async def main():
        event_bus.set_event_loop(asyncio.get_running_loop())
        t0 = time.monotonic()
        published = asyncio.ensure_future(
            event_bus.publish_event(event_bus.Event(name="artifact.updated", payload={})))
        await asyncio.sleep(0.1)
        took = time.monotonic() - t0
        release.set()
        await asyncio.wait_for(published, 10)
        return took

    took = asyncio.run(main())
    writer.join(5)
    assert took < ANSWER_S, f"the loop answered after {took:.1f}s while a writer held the lock"
    assert [e.name for e in log.read_since("")] == ["artifact.updated"]


def test_a_publish_from_a_thread_does_not_wait_the_loop_on_a_held_write_lock(store, log):
    _held, release, writer = _hold_the_write_lock(store)

    async def main():
        loop = asyncio.get_running_loop()
        event_bus.set_event_loop(loop)
        t0 = time.monotonic()
        sent = loop.run_in_executor(None, event_bus.publish_event_sync,
                                    event_bus.Event(name="artifact.updated", payload={}))
        await asyncio.sleep(0.3)
        took = time.monotonic() - t0
        release.set()
        await asyncio.wait_for(sent, 10)
        return took

    took = asyncio.run(main())
    writer.join(5)
    assert took < ANSWER_S, f"the loop answered after {took:.1f}s while a writer held the lock"
    assert [e.name for e in log.read_since("")] == ["artifact.updated"]


def test_a_loop_that_stops_answering_gets_its_stacks_written_and_the_process_stopped(tmp_path):
    stopped = threading.Event()
    out = open(tmp_path / "stacks.txt", "w+")

    async def main():
        dog = LoopWatchdog(asyncio.get_running_loop(), stall_s=0.3, interval_s=0.05,
                           on_stall=stopped.set, out=out).start()
        await asyncio.sleep(0.2)
        time.sleep(1.0)                 # the loop's thread blocks, as a lock with no timeout would
        dog.stop()
        return dog

    dog = asyncio.run(main())
    assert stopped.is_set() and dog.stalled
    out.seek(0)
    stacks = out.read()
    out.close()
    assert "test_a_loop_that_stops_answering" in stacks, "the blocked thread's stack is missing"


def test_a_loop_that_answers_is_left_alone():
    stopped = threading.Event()

    async def main():
        dog = LoopWatchdog(asyncio.get_running_loop(), stall_s=0.3, interval_s=0.05,
                           on_stall=stopped.set).start()
        await asyncio.sleep(0.8)
        dog.stop()
        return dog

    dog = asyncio.run(main())
    assert not stopped.is_set() and not dog.stalled


def test_a_loop_that_answers_while_its_stacks_are_written_keeps_running(tmp_path, monkeypatch):
    """A starved machine: the loop is late past the bound but answers before the watchdog acts.
    The stacks are still written; the process is not stopped."""
    from mantle.services import loop_watchdog
    stopped = threading.Event()
    dumped = threading.Event()
    answered = threading.Event()
    real_dump = loop_watchdog.faulthandler.dump_traceback

    def slow_dump(*args, **kwargs):
        real_dump(*args, **kwargs)
        dumped.set()
        answered.wait(10)               # the loop answers while the stacks are written

    monkeypatch.setattr(loop_watchdog.faulthandler, "dump_traceback", slow_dump)
    out = open(tmp_path / "stacks.txt", "w+")

    async def main():
        dog = LoopWatchdog(asyncio.get_running_loop(), stall_s=0.3, interval_s=0.05,
                           on_stall=stopped.set, out=out).start()
        dumped.wait(10)                 # the loop is held until the watchdog writes the stacks
        await asyncio.sleep(0)          # its ask, queued while the loop was held, runs first
        answered.set()
        dog.stop()
        return dog

    dog = asyncio.run(main())
    dog._thread.join(10)
    out.close()
    assert dumped.is_set(), "the late loop's stacks were not written"
    assert not stopped.is_set() and not dog.stalled
