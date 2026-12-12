"""A search's posting read takes its own time while another Python thread is busy beside it.

On prod a search's narrowing read every owner's postings for the query in one statement, and that
statement returned its thousands of rows one at a time. Python's sqlite3 gives up the GIL around
each row it steps and takes it back before the next, so beside the store's busy reach check each
take waited out that thread's switch interval: the read took 2.6 to 5.9 s on prod, and minutes in a
prod-shaped bench, against about a second alone. The read now comes back as one row, and the
search's deadline interrupts it from a watchdog thread rather than through a progress handler,
which takes the GIL the same way (B-7667).
"""
from __future__ import annotations

import sys
import threading
import time

import pytest

from mantle.search.mantle.sse import limit
from mantle.search.mantle.sse.sqlite_stores import SqlitePostingStore

#: Postings the read returns. One switch interval each (5 ms) is 15 s.
ROWS = 3000
#: How long the read may take beside the busy thread.
BUDGET_S = 2.0


@pytest.fixture
def postings(tmp_path):
    store = SqlitePostingStore(str(tmp_path / "p.db"))
    with store.transaction() as cur:
        cur.executemany(
            "INSERT INTO posting_entry VALUES(?,?,?,?,?)",
            [("owner-%d" % (i % 20), "tok-%d" % i, "art-%d" % i, "col-%d" % i, b"\x00blob")
             for i in range(ROWS)])
    yield store
    store.close()


@pytest.fixture
def busy_thread():
    previous = sys.getswitchinterval()
    sys.setswitchinterval(0.005)
    stop = threading.Event()

    def spin():
        x = 0
        while not stop.is_set():
            x = (x * 7 + 1) % 1000003

    t = threading.Thread(target=spin, daemon=True)
    t.start()
    yield
    stop.set()
    t.join()
    sys.setswitchinterval(previous)


def _pairs():
    return [("owner-%d" % (i % 20), "tok-%d" % i) for i in range(ROWS)] + [("owner-0", "absent")]


def test_the_rows_come_back_whole(postings):
    got = postings.get_entries_across(_pairs())
    assert len(got) == ROWS
    assert got[("owner-7", "tok-7")] == [("art-7", "col-7", b"\x00blob")]
    assert postings.get_entries_many("owner-0", ["tok-0", "tok-20", "absent"]) == {
        "tok-0": [("art-0", "col-0", b"\x00blob")], "tok-20": [("art-20", "col-20", b"\x00blob")]}
    assert postings.get_entries_across([]) == {}


@pytest.mark.parametrize("with_deadline", [False, True])
def test_the_read_beside_a_busy_thread_takes_its_own_time(postings, busy_thread, with_deadline):
    if with_deadline:
        limit.begin(time.monotonic() + 60)
    try:
        began = time.perf_counter()
        got = postings.get_entries_across(_pairs())
        took = time.perf_counter() - began
    finally:
        limit.end()
    assert len(got) == ROWS
    assert took < BUDGET_S, "the read took %.2f s beside a busy thread" % took
