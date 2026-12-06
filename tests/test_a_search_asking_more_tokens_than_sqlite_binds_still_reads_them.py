"""A search's batched posting reads take any number of tokens, past SQLite's limit on bound
variables.

A reader reaching enough collections asks one owner for more tokens than SQLite binds in one
statement. Bound one variable per token, that read raised `too many SQL variables`, so the search
narrowed to nothing after minutes and held reads queued behind it. The store binds the pairs as one
JSON parameter, so the size of the ask does not matter, and each pair is still one keyed probe.
"""
from __future__ import annotations

import sqlite3

import pytest

from mantle.search.mantle.sse.sqlite_stores import SqlitePostingStore

OWNER = "p-owner"


def _limit(store: SqlitePostingStore) -> int:
    conn = store._conn()
    if hasattr(conn, "getlimit"):
        return conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
    return 32766  # SQLite's default since 3.32; older builds bind 999


@pytest.fixture
def store(tmp_path):
    s = SqlitePostingStore(str(tmp_path / "sse.db"))
    yield s
    s.close()


def test_one_owner_asked_more_tokens_than_sqlite_binds_answers_every_one(store):
    n = _limit(store) + 10
    held = [f"t{i}" for i in range(0, n, 997)]
    with store.transaction():
        for t in held:
            store.add_entry(OWNER, t, f"a-{t}", "c-1", b"sealed-" + t.encode())
            store.put_posting(OWNER, t, b"posting-" + t.encode())
    asked = [f"t{i}" for i in range(n)]

    entries = store.get_entries_across((OWNER, t) for t in asked)
    assert set(entries) == {(OWNER, t) for t in held}
    assert entries[(OWNER, "t0")] == [("a-t0", "c-1", b"sealed-t0")]
    assert set(store.get_postings_across((OWNER, t) for t in asked)) == {(OWNER, t) for t in held}
    assert set(store.get_entries_many(OWNER, asked)) == set(held)
    assert store.get_postings_many(OWNER, asked)["t997"] == b"posting-t997"


def test_many_owners_past_the_limit_read_only_the_slots_asked(store):
    n = _limit(store) + 10
    with store.transaction():
        store.add_entry("p-a", "x", "a-1", "", b"1")
        store.add_entry("p-b", "y", "a-2", "", b"2")
        store.add_entry("p-a", "y", "a-3", "", b"3")  # held, never asked
    pairs = [(f"p-{i}", "x") for i in range(n)] + [("p-a", "x"), ("p-b", "y")]
    assert set(store.get_entries_across(pairs)) == {("p-a", "x"), ("p-b", "y")}


def test_each_pair_is_a_keyed_probe_not_a_scan(store):
    store.add_entry(OWNER, "t", "a", "", b"b")
    conn = store._conn()
    ran: list = []
    conn.set_trace_callback(ran.append)
    try:
        store.get_entries_across([(OWNER, "t")])
    finally:
        conn.set_trace_callback(None)
    (sql,) = [q for q in ran if "json_each" in q]
    # The trace gives the statement with its parameter expanded where the build can, else with `?`.
    bound = ('[["%s","t"]]' % OWNER,) if "json_each(?)" in sql else ()
    plan = " | ".join(r[-1] for r in conn.execute("EXPLAIN QUERY PLAN " + sql, bound).fetchall())
    assert "SEARCH t USING PRIMARY KEY (principal_id=? AND blind_token=?)" in plan, plan
    assert "SCAN t" not in plan, plan


def test_no_pairs_reads_nothing(store):
    assert store.get_entries_across([]) == {}
    assert store.get_postings_many(OWNER, []) == {}
