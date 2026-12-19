"""A started node warms the resolver for the people who hold grants before it reports ready.

`/health` answers 503 "warming" while the warm-up runs, and ready once it is done or its bound has
passed, finished or not. The people are those who hold active grants, each once.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mantle.db.seq import LatticeConn
from mantle.db.schema import ensure_schema
from mantle.services import warmup


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class _Held:
    """A thread that runs only when asked, so the test decides when the warm-up is done."""

    def __init__(self, target, args, kwargs, **_):
        self.target, self.args, self.kwargs = target, args, kwargs

    def start(self):
        pass

    def finish(self):
        self.target(*self.args, **self.kwargs)


@pytest.fixture
def client(monkeypatch):
    from mantle import main

    async def ok():
        return {"store_status": True, "status": "ok"}

    monkeypatch.setattr(main, "check_backend_status", ok)
    yield TestClient(main.app, raise_server_exceptions=False)
    warmup._state.update(until=None, done=True, warmed=0, of=0)


def test_health_is_warming_until_the_warm_up_is_done(client, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(warmup.time, "monotonic", clock)
    warmed = []
    th = warmup.start(object(), bound=60, now=clock, principals=["u-1", "u-2"],
                      warm=lambda db, p: warmed.append(p), thread=_Held)
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "warming" and r.headers.get("retry-after")
    clock.t += 5
    th.finish()
    assert warmed == ["u-1", "u-2"]
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_health_is_ready_after_the_bound_though_the_warm_up_is_unfinished(client, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(warmup.time, "monotonic", clock)
    warmup.start(object(), bound=60, now=clock, principals=["u-1"], warm=lambda db, p: None,
                 thread=_Held)
    clock.t += 59
    assert client.get("/health").status_code == 503
    clock.t += 1
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert warmup.status()["done"] is False


def test_a_warm_up_past_its_bound_stops_warming():
    clock = _Clock()
    warmed = []

    def warm(db, p):
        warmed.append(p)
        clock.t += 30

    warmup._state.update(until=None, done=False)
    n = warmup.run(object(), ["u-1", "u-2", "u-3"], until=clock.t + 45, now=clock, warm=warm)
    assert n == 2 and warmed == ["u-1", "u-2"] and warmup._state["done"] is True


def test_a_principal_that_cannot_be_warmed_leaves_the_rest_warmed():
    def warm(db, p):
        if p == "u-bad":
            raise RuntimeError("no grants")

    n = warmup.run(object(), ["u-bad", "u-2"], until=float("inf"), warm=warm)
    assert n == 1 and warmup._state["done"] is True


def test_a_node_with_no_one_to_warm_is_ready_at_once(client):
    assert warmup.start(object(), bound=60, principals=[]) is None
    assert client.get("/health").status_code == 200


def _grants(db, rows):
    with db.write() as cur:
        cur.executemany("INSERT INTO grant_reach (grant_id, grantee_id, grantee_type, resource_id, "
                        "state, effect, flags, expires_at) VALUES (?, ?, ?, ?, ?, 'allow', 0, NULL)",
                        rows)


def test_the_people_warmed_are_those_who_hold_active_grants_each_once(tmp_path):
    db = LatticeConn(str(tmp_path / "mantle-lattice.db"))
    with db.write() as cur:
        ensure_schema(cur.connection)
    _grants(db, [("g1", "u-a", "user", "r1", "active"), ("g2", "u-b", "user", "r1", "active"),
                 ("g3", "u-b", "user", "r2", "active"), ("g4", "u-c", "user", "r3", "revoked"),
                 ("g5", "k-1", "grant_key", "r1", "active")])

    class _Handle:
        conn = db

    assert warmup.grant_holders(_Handle()) == ["u-a", "u-b"]
    assert warmup.grant_holders(_Handle(), 1) == ["u-a"]


def test_a_store_with_no_grants_warms_no_one(tmp_path):
    class _Handle:
        conn = LatticeConn(str(tmp_path / "empty.db"))

    assert warmup.grant_holders(_Handle()) == []


def test_the_bound_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("MANTLE_WARM_BOUND_S", "15")
    assert warmup.bound_s() == 15.0
    monkeypatch.setenv("MANTLE_WARM_BOUND_S", "not a number")
    assert warmup.bound_s() == warmup.WARM_BOUND_S


def test_no_more_are_warmed_than_the_resolver_holds(client):
    from mantle.search.mantle.lightcone import GRANTS_CACHE_SIZE
    warmed = []
    th = warmup.start(object(), bound=60, principals=["u-%d" % i for i in range(GRANTS_CACHE_SIZE + 5)],
                      warm=lambda db, p: warmed.append(p), thread=_Held)
    th.finish()
    assert len(warmed) == GRANTS_CACHE_SIZE and warmed[0] == "u-0"


def test_the_warm_up_logs_how_long_it_took_and_its_slowest_holder(caplog):
    import logging
    ticks = iter([0.0, 1.0, 1.5, 2.0, 4.0, 4.0])      # began; u-1 from 1.0 to 1.5; u-2 from 2.0 to 4.0; end
    try:
        with caplog.at_level(logging.INFO, logger=warmup.logger.name):
            warmup.run(object(), ["u-1", "u-2"], until=float("inf"), warm=lambda db, p: None,
                       clock=lambda: next(ticks))
        assert "2 of 2 grant holders warmed in 4.0 s, the slowest in 2.00 s" in caplog.text
    finally:
        warmup._state.update(until=None, done=True, warmed=0, of=0)


def test_the_warm_up_logs_where_its_slowest_holder_s_time_went(caplog):
    import logging
    ticks = iter([0.0, 1.0, 1.5, 2.0, 4.0, 4.0])
    split = {"u-1": {"grants": 0.1, "custody": 0.2, "cone": 0.2},
             "u-2": {"grants": 0.25, "custody": 1.5, "cone": 0.25}}
    try:
        with caplog.at_level(logging.INFO, logger=warmup.logger.name):
            warmup.run(object(), ["u-1", "u-2"], until=float("inf"), warm=lambda db, p: split[p],
                       clock=lambda: next(ticks))
        assert "the slowest in 2.00 s (grants 0.25 s, custody 1.50 s, cone 0.25 s)" in caplog.text
    finally:
        warmup._state.update(until=None, done=True, warmed=0, of=0)


def test_warm_one_times_each_of_its_stages(tmp_path):
    from mantle.db import lattice_api as store
    db = store.LatticeDatabase(str(tmp_path / "w.db"), origin="warm-test")
    stages = warmup.warm_one(db, "nobody")
    assert set(stages) == {"grants", "custody", "cone"} and all(s >= 0 for s in stages.values())


def test_a_started_node_asks_the_kernel_to_read_the_search_index_ahead(tmp_path, monkeypatch):
    """A first search probes the posting store a page per blind token, and a page not in the cache
    is a disk read: the node asks the kernel to read every index file ahead as it starts, so the
    first query finds them cached."""
    import os
    root = tmp_path / "sse"
    root.mkdir()
    for name in ("mantle-sse.db", "mantle-sse.db-wal", "mantle-sse-archived.db", "notes.txt"):
        (root / name).write_bytes(b"x" * 10)
    monkeypatch.setenv("MANTLE_SSE_DIR", str(root))
    advised = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, n, how: advised.append((off, n, how)),
                        raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_WILLNEED", 3, raising=False)
    files = warmup.index_files()
    assert [os.path.basename(f) for f in files] == [
        "mantle-sse-archived.db", "mantle-sse.db", "mantle-sse.db-wal"]
    assert warmup.start(object(), bound=60, principals=[]) is None
    assert advised == [(0, 0, 3)] * 3, "each whole file, read ahead"
    assert warmup.read_ahead([str(root / "gone.db")]) == 0, "a file that is not there is passed over"
