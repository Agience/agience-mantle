"""A held store write lock and a burst of /events handshakes cannot take the threads page reads run on.

Each /events handshake resolves its token against the store. While the store's write lock is held,
every handshake waits on it, and on the default lane a hundred of them take every thread: the
page reads queue behind them and the node stops answering. The handshake runs on its own lane of
`EVENTS_THREADS` threads instead, a handshake that finds the lane full is refused at once with
1013 (try again later), and one that waits past `EVENTS_AUTH_S` is refused the same way.

When a store call does stall, the watchdog writes every thread's stack, so the frame each thread
waits in is named.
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

import anyio.to_thread                                                  # noqa: E402

from mantle.db import lattice_api                                       # noqa: E402
from mantle.routers import events_router as ev                          # noqa: E402
from mantle.services import stall_watchdog, thread_lanes                # noqa: E402
from mantle.services.dependencies import AuthContext, offload_sync      # noqa: E402

HANDSHAKES = 100
#: The page-read budget the ticket sets.
ANSWER_S = 1.0


@pytest.fixture
def store(tmp_path):
    return lattice_api.LatticeDatabase(str(tmp_path / "lane.db"), origin="node-a")


@pytest.fixture
def held(store):
    """The store's write lock, held by another thread until the test releases it."""
    taken, release = threading.Event(), threading.Event()

    def holder():
        with store.conn.write():
            taken.set()
            release.wait(30)

    t = threading.Thread(target=holder, daemon=True)
    t.start()
    assert taken.wait(5)
    yield release
    release.set()
    t.join(10)
    # The events threads parked on the lock finish once it is free; none may leak into the next test.
    deadline = time.monotonic() + 10
    while thread_lanes.events_busy() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert thread_lanes.events_busy() == 0


@pytest.fixture
def resolve_through_the_store(store, monkeypatch):
    """`resolve_auth` that needs the store's write lock, as a grant key's resolution does."""
    auth = AuthContext(user_id="u-1", principal_id="u-1", principal_type="user")

    def resolve(token, store_db, request=None):
        with store.conn.write():
            return auth

    monkeypatch.setattr(ev, "resolve_auth", resolve)
    monkeypatch.setattr(ev, "get_store_db", lambda: iter([object()]))


class _Ws:
    def __init__(self):
        self.headers = {"authorization": "Bearer tok"}
        self.query_params = {}
        self.closed = None
        self.closed_at = None

    async def close(self, code=1000, reason=None):
        self.closed, self.closed_at = code, time.monotonic()


def test_a_hundred_handshakes_on_a_held_lock_leave_page_reads_answering(held, resolve_through_the_store):
    async def go():
        sockets = [_Ws() for _ in range(HANDSHAKES)]
        t0 = time.monotonic()
        tasks = [asyncio.create_task(ev._authenticate_ws(ws)) for ws in sockets]
        await asyncio.sleep(0.2)

        # Every handshake past the lane's size is already refused, at once and with 1013.
        refused = [ws for ws in sockets if ws.closed is not None]
        assert len(refused) == HANDSHAKES - thread_lanes.EVENTS_THREADS
        assert all(ws.closed == 1013 for ws in refused)
        assert max(ws.closed_at for ws in refused) - t0 < ANSWER_S

        # None of them holds a thread of the default lane, and a page read answers at once.
        assert anyio.to_thread.current_default_thread_limiter().borrowed_tokens == 0
        r0 = time.monotonic()
        assert await offload_sync(lambda: "page") == "page"
        assert time.monotonic() - r0 < ANSWER_S

        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(go())


def test_a_handshake_that_waits_past_its_bound_is_refused(held, resolve_through_the_store, monkeypatch):
    monkeypatch.setattr(thread_lanes, "EVENTS_AUTH_S", 0.3)

    async def go():
        ws = _Ws()
        t0 = time.monotonic()
        assert await ev._authenticate_ws(ws) is None
        return ws, time.monotonic() - t0

    ws, took = asyncio.run(go())
    assert ws.closed == 1013
    assert took < ANSWER_S
    # The abandoned thread still holds its place on the lane until the lock frees it.
    assert thread_lanes.events_busy() == 1


def test_a_freed_lock_lets_the_parked_handshakes_through(held, resolve_through_the_store):
    async def go():
        sockets = [_Ws() for _ in range(thread_lanes.EVENTS_THREADS)]
        tasks = [asyncio.create_task(ev._authenticate_ws(ws)) for ws in sockets]
        await asyncio.sleep(0.2)
        assert all(ws.closed is None for ws in sockets)
        held.set()
        sessions = await asyncio.gather(*tasks)
        assert all(s is not None for s in sessions)

    asyncio.run(go())


def test_a_stalled_store_call_dumps_the_frame_it_waits_in(store, tmp_path):
    taken, release = threading.Event(), threading.Event()

    def waits_on_the_store_write_lock():
        with store.conn.write():
            pass

    def holder():
        with store.conn.write():
            taken.set()
            release.wait(30)

    h = threading.Thread(target=holder, daemon=True)
    h.start()
    assert taken.wait(5)
    w = threading.Thread(target=stall_watchdog.track(waits_on_the_store_write_lock), daemon=True)
    w.start()
    try:
        time.sleep(0.2)
        assert [name for _, name, _ in stall_watchdog.stalled(0.1)] == [
            "test_a_stalled_store_call_dumps_the_frame_it_waits_in.<locals>.waits_on_the_store_write_lock"]
        out = tmp_path / "stacks.txt"
        with open(out, "w") as f:
            assert stall_watchdog.check(0.1, file=f)
        dump = out.read_text()
        assert "waits_on_the_store_write_lock" in dump
        assert "holder" in dump
    finally:
        release.set()
        h.join(10)
        w.join(10)
    assert stall_watchdog.stalled(0.0) == []
