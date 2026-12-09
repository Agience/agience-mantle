"""A container keeps its members in an order of its own: new members go last, a move puts members
just before another one (or last), a drop can name the member it lands before, and the listing
answers them in that order, page after page. A move names the order version it read; once another
move has changed the order it is refused (412) and nothing moves."""
from __future__ import annotations

import os
import random
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    who = {"auth": AuthContext(principal_id="ann", principal_type="user", user_id="ann")}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: who["auth"]

    def as_(user):
        who["auth"] = AuthContext(principal_id=user, principal_type="user", user_id=user)
    with TestClient(app) as client:
        yield client, as_, core
    core.store.close()


def _make(client, title, parent=None, before=None):
    r = client.post("/core/nodes", json={"context": {"title": title}, "parent": parent,
                                         "before": before})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _order(client, box, limit=200):
    ids, after = [], ""
    while True:
        page = client.get(f"/core/nodes/{box}/children",
                          params={"after": after, "limit": limit}).json()
        ids += [m["id"] for m in page["items"]]
        if not page["next"]:
            return ids
        after = page["next"]


def _version(client, box):
    return client.get(f"/core/nodes/{box}/children").json()["order_version"]


def test_members_are_listed_in_the_order_they_are_moved_to(world):
    client, _, _ = world
    box = _make(client, "Board")
    a, b, c, d = (_make(client, t, parent=box) for t in "abcd")
    assert _order(client, box) == [a, b, c, d] and _version(client, box) == 0

    r = client.put(f"/core/nodes/{box}/children/order",
                   json={"ids": [d], "before": a, "order_version": 0})
    assert r.status_code == 200 and r.json()["order_version"] == 1
    assert _order(client, box) == [d, a, b, c]

    r = client.put(f"/core/nodes/{box}/children/order", json={"ids": [b, a], "order_version": 1})
    assert r.json()["order_version"] == 2
    assert _order(client, box) == [d, c, b, a]
    assert _order(client, box, limit=1) == [d, c, b, a]                  # paged in that order too


def test_a_move_at_an_order_another_move_changed_is_refused_and_nothing_moves(world):
    client, _, _ = world
    box = _make(client, "Board")
    a, b, c = (_make(client, t, parent=box) for t in "abc")
    seen = _version(client, box)
    assert client.put(f"/core/nodes/{box}/children/order",
                      json={"ids": [c], "before": a, "order_version": seen}).status_code == 200
    stale = client.put(f"/core/nodes/{box}/children/order",
                       json={"ids": [a], "order_version": seen})
    assert stale.status_code == 412 and stale.json()["detail"] == {"current": seen + 1}
    assert _order(client, box) == [c, a, b]


def test_a_drop_lands_just_before_the_member_it_names(world):
    client, _, _ = world
    box = _make(client, "Board")
    a, b = (_make(client, t, parent=box) for t in "ab")
    elsewhere = _make(client, "Loose")
    r = client.post(f"/core/nodes/{box}/children", json={"node": elsewhere, "before": b})
    assert r.status_code == 201
    made = _make(client, "New", parent=box, before=a)
    assert _order(client, box) == [made, a, elsewhere, b]


def test_many_moves_into_one_gap_keep_the_order(world):
    client, _, core = world
    box = _make(client, "Board")
    ids = [_make(client, f"n{i}", parent=box) for i in range(6)]
    want, rng = list(ids), random.Random(7)
    for _ in range(80):                         # past what halving one gap can hold
        mover, target = want[-1], want[1]
        r = client.put(f"/core/nodes/{box}/children/order", json={"ids": [mover], "before": target})
        assert r.status_code == 200
        want.remove(mover)
        want.insert(want.index(target), mover)
        if rng.random() < 0.2:
            r = client.put(f"/core/nodes/{box}/children/order", json={"ids": [want[0]]})
            want.append(want.pop(0))
    assert _order(client, box) == want
    assert len({e.pos for e in core.store.children(box, limit=100)}) == len(want)


def test_a_move_names_members_the_person_reaches(world):
    client, as_, _ = world
    box = _make(client, "Board")
    a, b = (_make(client, t, parent=box) for t in "ab")
    stranger = _make(client, "Not here")
    assert client.put(f"/core/nodes/{box}/children/order",
                      json={"ids": [stranger], "before": a}).status_code == 404
    assert client.put(f"/core/nodes/{box}/children/order",
                      json={"ids": [a], "before": a}).status_code == 422
    as_("bob")
    assert client.put(f"/core/nodes/{box}/children/order",
                      json={"ids": [b], "before": a}).status_code == 404
    as_("ann")
    assert _order(client, box) == [a, b]


def test_an_older_core_file_gets_an_order_and_keeps_its_members(tmp_path):
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as cx:
        cx.execute("CREATE TABLE edges (src TEXT NOT NULL, dst TEXT NOT NULL, origin INTEGER "
                   "NOT NULL, propagate INTEGER NOT NULL, PRIMARY KEY (src, dst))")
        cx.executemany("INSERT INTO edges VALUES ('box', ?, 1, 1)", [("m2",), ("m1",)])
    store = Store(path)
    try:
        assert [e.dst for e in store.children("box")] == ["m1", "m2"]
        store.put_edge("box", "m0", origin=True, propagate=1)
        assert [e.dst for e in store.children("box")] == ["m1", "m2", "m0"]
        assert store.order_version("box") == 0
    finally:
        store.close()
