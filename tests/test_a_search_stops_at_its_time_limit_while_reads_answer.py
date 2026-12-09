"""A search stops at its time limit, and a read answers while a slow search runs.

On prod, searches over a reader of thousands of collections ran for 100 to 713 seconds each, in the
narrowing's read of every owner's postings, and every other store read queued behind them for
minutes. A search now runs on a lane of its own and to a time limit (`thread_lanes.SEARCH_LIMIT_S`),
counted from when it is offered to the lane: past it, it stops at its next checkpoint, or inside the
SQLite statement it is in (`sse.limit.bounded`), and the recall route answers 503 with Retry-After.
The stop is a `BaseException`, so no handler on the search path reads it as "nothing found".
"""
from __future__ import annotations

import asyncio
import sqlite3
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from mantle.db import lattice_api as store
from mantle.routers import artifacts_router as artifacts
from mantle.search.mantle import lightcone, wiring
from mantle.search.mantle.sse import limit
from mantle.search.mantle.sse.sqlite_stores import SqlitePostingStore
from mantle.services import thread_lanes
from mantle.services.dependencies import AuthContext, offload_search, offload_sync

#: The limit the searches here run to, in seconds.
LIMIT_S = 0.5
#: How long a read may take while a slow search runs.
ANSWER_S = 1.0
#: A statement that runs for far longer than any limit here.
ENDLESS = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 2000000000) "
           "SELECT count(*) FROM c")


@pytest.fixture
def short_limit(monkeypatch):
    monkeypatch.setattr(thread_lanes, "SEARCH_LIMIT_S", LIMIT_S)


def _endless_search():
    """A search that would never end: Python work between checkpoints, as a narrowing walks."""
    while True:
        sum(i * i for i in range(2000))
        thread_lanes.checkpoint()


def _read(path):
    c = sqlite3.connect(path)
    try:
        for i in range(3000):
            c.execute("SELECT ?", (i,)).fetchone()
    finally:
        c.close()


def test_a_slow_search_stops_at_its_limit_and_a_read_answers_meanwhile(tmp_path, short_limit):
    path = str(tmp_path / "read.db")
    sqlite3.connect(path).close()

    async def scenario():
        began = time.monotonic()
        search = asyncio.ensure_future(offload_search(_endless_search))
        await asyncio.sleep(0.1)
        assert not search.done(), "the search is running when the read starts"
        read_began = time.monotonic()
        await offload_sync(_read, path)
        read_took = time.monotonic() - read_began
        with pytest.raises(limit.SearchTimedOut):
            await search
        return read_took, time.monotonic() - began

    read_took, search_took = asyncio.run(scenario())
    assert read_took < ANSWER_S, "the read took %.2f s beside a slow search" % read_took
    assert search_took < LIMIT_S + 1.0, "the search ran %.2f s past a %.1f s limit" % (
        search_took, LIMIT_S)


def test_a_long_statement_is_interrupted_at_the_limit(tmp_path):
    conn = sqlite3.connect(str(tmp_path / "s.db"))
    began = time.monotonic()
    limit.begin(began + LIMIT_S)
    try:
        with pytest.raises(limit.SearchTimedOut):
            with limit.bounded(conn):
                conn.execute(ENDLESS).fetchone()
    finally:
        limit.end()
    assert time.monotonic() - began < LIMIT_S + 1.0, "the statement ran on past its limit"
    # The connection is whole afterwards, and a statement off a search runs unbounded.
    with limit.bounded(conn):
        assert conn.execute("SELECT 1").fetchone() == (1,)


def test_the_cross_owner_posting_read_is_held_to_the_limit(tmp_path):
    postings = SqlitePostingStore(str(tmp_path / "p.db"))
    postings.add_entry("owner-a", "t1", "art-1", "col-1", b"blob")
    pairs = [("owner-a", "t1"), ("owner-b", "t1")]
    assert postings.get_entries_across(pairs) == {("owner-a", "t1"): [("art-1", "col-1", b"blob")]}
    limit.begin(time.monotonic() - 1)
    try:
        with pytest.raises(limit.SearchTimedOut):
            postings.get_entries_across(pairs)
        with pytest.raises(limit.SearchTimedOut):
            postings.get_entries("owner-a", "t1")
    finally:
        limit.end()
    postings.close()


def test_a_timed_out_narrowing_is_not_read_as_nothing_found():
    def lookup(contexts):
        raise limit.SearchTimedOut("past the limit")

    with pytest.raises(limit.SearchTimedOut):
        lightcone._token_narrowing(lookup, [("owner-a", "col-1")])


async def test_the_recall_route_answers_a_timed_out_search_with_retry_after(tmp_path, monkeypatch):
    def search(query):
        raise limit.SearchTimedOut("past the limit")

    accessor = SimpleNamespace(search=search)
    monkeypatch.setattr(wiring, "build_sse_search_accessor", lambda db, segment="live": accessor)
    db = store.LatticeDatabase(str(tmp_path / "recall.db"), origin="recall-test")
    auth = AuthContext(principal_id="u-1", principal_type="user", user_id="u-1")
    with pytest.raises(HTTPException) as refused:
        await artifacts.recall_artifacts(
            body=artifacts.ArtifactRecallRequest(query_text="q"), auth=auth, store_db=db)
    assert refused.value.status_code == 503
    assert refused.value.headers == {"Retry-After": "30"}
