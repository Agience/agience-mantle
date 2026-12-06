"""A started node warms the resolver for the principals it served in the last day before it reports ready.

`/health` answers 503 "warming" while the warm-up runs, and ready once it is done or its bound has
passed, finished or not. The principals come from the access log, newest use first, each once, and
none older than the day.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from mantle.db.audit import append_access_events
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


def test_the_recent_principals_are_the_last_days_newest_first_each_once(tmp_path):
    db = LatticeConn(str(tmp_path / "mantle-lattice.db"))
    with db.write() as cur:
        ensure_schema(cur.connection)
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    def at(hours, who):
        return {"principal_id": who, "artifact_id": "a-1", "action": "read", "result": "allowed",
                "ts": (now - timedelta(hours=hours)).isoformat()}

    append_access_events(db, [at(30, "u-old"), at(20, "u-a"), at(10, "u-b"), at(5, "u-a"),
                              at(1, "u-c")])

    class _Handle:
        conn = db

    got = warmup.recent_principals(_Handle(), now=lambda: now.timestamp())
    assert got == ["u-c", "u-a", "u-b"]


def test_a_store_with_no_access_log_warms_no_one(tmp_path):
    class _Handle:
        conn = LatticeConn(str(tmp_path / "empty.db"))

    assert warmup.recent_principals(_Handle()) == []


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
