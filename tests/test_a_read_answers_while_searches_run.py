"""A single-artifact read answers in under a second while long searches run.

On prod, six searches of five minutes each held every thread of the /mcp lane, and a get_artifact
over /mcp waited behind them for minutes. A search now runs on a lane of its own
(`thread_lanes.SEARCH`, `dependencies.offload_search`), at most `SEARCH_THREADS` at once, whatever
the lane of its request; and at its checkpoints it gives way to every other store call in flight,
bulk ones included, so a read neither waits for a thread nor shares the core with the searches.

The searches here are CPU-bound Python loops that reach a checkpoint as a real search does between
its walks; the read is a few thousand SQLite steps, as a get with its access check is.
"""
from __future__ import annotations

import asyncio
import sqlite3
import threading
import time

from mantle.services import thread_lanes
from mantle.services.dependencies import offload_search, offload_sync

SEARCHES = 6
#: How long each search runs, in seconds.
SEARCH_S = 3.0
#: The read budget the ticket sets.
ANSWER_S = 1.0


def _searcher(running, most):
    lock = threading.Lock()

    def search():
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        try:
            end = time.monotonic() + SEARCH_S
            while time.monotonic() < end:
                sum(i * i for i in range(2000))      # a walk's worth of Python work
                thread_lanes.checkpoint()
        finally:
            with lock:
                running[0] -= 1
    return search


def _read(path):
    c = sqlite3.connect(path)
    try:
        for i in range(3000):
            c.execute("SELECT ?", (i,)).fetchone()
    finally:
        c.close()


def test_a_read_over_the_bulk_lane_answers_in_a_second_while_six_searches_run(tmp_path):
    path = str(tmp_path / "read.db")
    sqlite3.connect(path).close()
    running, most = [0], [0]

    async def scenario():
        token = thread_lanes._lane.set(thread_lanes.BULK)        # both arrive over /mcp
        try:
            searches = [asyncio.ensure_future(offload_search(_searcher(running, most)))
                        for _ in range(SEARCHES)]
            while running[0] < thread_lanes.SEARCH_THREADS:
                await asyncio.sleep(0.01)
            began = time.monotonic()
            await offload_sync(_read, path)
            took = time.monotonic() - began
            busy = running[0]
            await asyncio.gather(*searches)
            return took, busy
        finally:
            thread_lanes._lane.reset(token)

    took, busy = asyncio.run(scenario())
    assert busy > 0, "the read ran while searches were running"
    assert took < ANSWER_S, "the read took %.2f s behind %d searches" % (took, SEARCHES)
    assert most[0] <= thread_lanes.SEARCH_THREADS, "at most %d searches run at once, saw %d" % (
        thread_lanes.SEARCH_THREADS, most[0])


def test_a_search_on_the_page_lane_still_runs_on_the_search_lane():
    seen = []

    async def scenario():
        await offload_search(lambda: seen.append(getattr(thread_lanes._thread, "search", False)))

    asyncio.run(scenario())
    assert seen == [True]
