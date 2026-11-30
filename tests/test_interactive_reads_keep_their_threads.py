"""A person's reads keep their threads while /mcp is busy.

Every store call a request makes is offloaded to a worker thread. With one shared pool, a burst of /mcp traffic held
every thread and a list call from the web app waited behind it. The offload now has two lanes
(`services.thread_lanes`): /mcp on a small bulk lane, everything else on anyio's default limiter.
"""
from __future__ import annotations

import threading
import time

import anyio

from mantle.services import thread_lanes
from mantle.services.dependencies import offload_sync


def test_the_mcp_surface_is_the_bulk_lane_and_nothing_else_is():
    assert thread_lanes.lane_of("/mcp") == thread_lanes.BULK
    assert thread_lanes.lane_of("/mcp/") == thread_lanes.BULK
    for path in ("/artifacts/visible", "/types/visible", "/marks", "/version", "/mcpx", "/"):
        assert thread_lanes.lane_of(path) == thread_lanes.INTERACTIVE, path


def test_the_middleware_sets_the_lane_for_the_whole_request_and_resets_it():
    seen = []

    async def app(scope, receive, send):
        seen.append(thread_lanes.current())

    async def run():
        mw = thread_lanes.ThreadLanes(app)
        await mw({"type": "http", "path": "/mcp"}, None, None)
        await mw({"type": "http", "path": "/artifacts/visible"}, None, None)
        await mw({"type": "websocket", "path": "/mcp"}, None, None)
        seen.append(thread_lanes.current())

    anyio.run(run)
    assert seen == [thread_lanes.BULK, thread_lanes.INTERACTIVE, thread_lanes.INTERACTIVE, thread_lanes.INTERACTIVE]


def test_the_app_installs_the_lanes():
    from mantle.main import app

    assert any(m.cls is thread_lanes.ThreadLanes for m in app.user_middleware)


def test_a_saturated_bulk_lane_leaves_an_interactive_read_a_thread():
    """Twice as many blocked /mcp store calls as the bulk lane has threads: an interactive read still runs at once,
    and the bulk calls never hold more than BULK_THREADS threads between them."""
    release = threading.Event()
    lock = threading.Lock()
    live, peak = [0], [0]

    def bulk_call():
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        release.wait(10)
        with lock:
            live[0] -= 1

    async def bulk():
        token = thread_lanes._lane.set(thread_lanes.BULK)
        try:
            await offload_sync(bulk_call)
        finally:
            thread_lanes._lane.reset(token)

    took = []

    async def run():
        async with anyio.create_task_group() as tg:
            for _ in range(thread_lanes.BULK_THREADS * 2):
                tg.start_soon(bulk)
            while live[0] < thread_lanes.BULK_THREADS:
                await anyio.sleep(0.01)
            t0 = time.perf_counter()
            assert await offload_sync(lambda a, b: a + b, 2, b=3) == 5
            took.append(time.perf_counter() - t0)
            assert live[0] == thread_lanes.BULK_THREADS, "the queued bulk calls wait on their own lane"
            release.set()

    anyio.run(run)
    assert peak[0] == thread_lanes.BULK_THREADS
    assert took[0] < 1.0, "the interactive read waited on the bulk lane"


def _work(n):
    s = 0
    for i in range(n):
        s += i * i
    return s


def test_bulk_work_gives_the_core_to_an_interactive_read():
    """GIL-bound bulk calls on every bulk thread: an interactive read takes about as long as it does with nothing
    else running. The bulk calls reach a checkpoint every few thousand steps, as a store statement does.

    The idle and loaded reads alternate, with the bulk threads parked for each idle read, so a change in the machine's
    other load falls on both sides alike. Without the give-way the loaded read takes BULK_THREADS + 1 times as long."""
    stop = threading.Event()
    running = threading.Event()

    def bulk_call():
        while not stop.is_set():
            if not running.is_set():
                running.wait(0.05)
                continue
            _work(2_000)
            thread_lanes.checkpoint()

    async def bulk():
        token = thread_lanes._lane.set(thread_lanes.BULK)
        try:
            await offload_sync(bulk_call)
        finally:
            thread_lanes._lane.reset(token)

    async def read():
        t0 = time.perf_counter()
        await offload_sync(_work, 300_000)
        return time.perf_counter() - t0

    took = {"idle": [], "loaded": []}

    async def run():
        async with anyio.create_task_group() as tg:
            for _ in range(thread_lanes.BULK_THREADS):
                tg.start_soon(bulk)
            for _ in range(9):
                running.clear()
                await anyio.sleep(0.06)
                took["idle"].append(await read())
                running.set()
                await anyio.sleep(0.06)
                took["loaded"].append(await read())
            stop.set()
            running.set()

    anyio.run(run)
    idle, loaded = (sorted(took[k])[len(took[k]) // 2] for k in ("idle", "loaded"))
    assert loaded < idle * 1.5, took


def test_a_bulk_call_waits_at_most_the_yield_bound_and_not_in_a_write():
    """A checkpoint holds a bulk thread for at most YIELD_S, so bulk work moves under steady interactive load; the
    SQLite checkpoint never waits inside a transaction, where the thread would hold the write lock."""
    import sqlite3

    waited = {}

    def bulk_call():
        t0 = time.perf_counter()
        thread_lanes.checkpoint()
        waited["checkpoint"] = time.perf_counter() - t0
        c = sqlite3.connect(":memory:", isolation_level=None)
        c.execute("BEGIN IMMEDIATE")
        t0 = time.perf_counter()
        assert thread_lanes.sql_checkpoint(c) == 0
        waited["in_write"] = time.perf_counter() - t0
        c.execute("COMMIT")
        t0 = time.perf_counter()
        assert thread_lanes.sql_checkpoint(c) == 0
        waited["outside"] = time.perf_counter() - t0
        c.close()

    with thread_lanes.interactive_call():
        thread_lanes.bulk_call(bulk_call)()
    assert thread_lanes._idle.is_set()
    assert thread_lanes.YIELD_S * 0.8 <= waited["checkpoint"] < thread_lanes.YIELD_S * 4, waited
    assert waited["in_write"] < 0.05, waited
    assert thread_lanes.YIELD_S * 0.8 <= waited["outside"] < thread_lanes.YIELD_S * 4, waited
