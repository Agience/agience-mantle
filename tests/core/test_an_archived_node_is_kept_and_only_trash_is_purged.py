"""A node archived on the core is kept for good: the purge that deletes Trash after 30 days leaves
it, its container lists it under archived and Trash does not, and unarchive brings it back. Only
Delete puts a node in Trash."""
from __future__ import annotations

import os
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core.service import TRASH_DAYS, Core, NotFound
from mantle.core.store import Store

DAY = 86400


@pytest.fixture
def core(tmp_path):
    secret = os.urandom(32)
    c = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    yield c
    c.store.close()


def _ids(page):
    return [i["id"] for i in page["items"]]


def _age(core, node_id, days):
    core.store.connect().execute("UPDATE nodes SET archived_at = archived_at - ? WHERE id = ?",
                                 (days * DAY, node_id))


def test_an_archived_node_outlives_the_purge_and_lists_under_archived(core):
    ann = core.session("ann")
    ws = ann.create(content_type="application/vnd.agience.workspace+json",
                    context={"title": "W"})["id"]
    kept = ann.create(content_type="text/markdown", context={"title": "Kept"}, parent=ws)["id"]
    gone = ann.create(content_type="text/markdown", context={"title": "Gone"}, parent=ws)["id"]
    live = ann.create(content_type="text/markdown", context={"title": "Live"}, parent=ws)["id"]

    assert ann.archive(kept)["state"] == "archived"
    ann.trash(gone)
    _age(core, kept, TRASH_DAYS + 1)
    _age(core, gone, TRASH_DAYS + 1)

    assert core.purge_expired(at=time.time()) == {"deleted": 1, "refused": 0, "observations": 0}
    assert ann.read(kept)["state"] == "archived"
    with pytest.raises(NotFound):
        ann.read(gone)
    assert _ids(ann.list(ws, archived=True)) == [kept]
    assert _ids(ann.list(ws)) == [live]
    assert [i["id"] for i in ann.trashed()] == []

    assert ann.unarchive(kept)["state"] == "live"
    assert _ids(ann.list(ws)) == [kept, live]
    assert _ids(ann.list(ws, archived=True)) == []


def test_trash_is_left_out_of_archived_and_delete_from_the_archive_starts_the_clock(core):
    ann = core.session("ann")
    ws = ann.create(content_type="application/vnd.agience.workspace+json",
                    context={"title": "W"})["id"]
    a = ann.create(content_type="text/markdown", context={"title": "A"}, parent=ws)["id"]
    b = ann.create(content_type="text/markdown", context={"title": "B"}, parent=ws)["id"]
    ann.trash(b)
    ann.archive(a)
    assert _ids(ann.list(ws, archived=True)) == [a]
    assert [i["id"] for i in ann.trashed()] == [b]

    _age(core, a, TRASH_DAYS + 1)
    ann.trash(a)                                   # deleted from the archive: Trash from now
    assert sorted(i["id"] for i in ann.trashed()) == sorted([a, b])
    assert _ids(ann.list(ws, archived=True)) == []
    assert core.purge_expired()["deleted"] == 0
    assert ann.unarchive(a)["state"] == "archived"  # unarchive leaves Trash alone

    ann.archive(b)                                 # out of Trash into the archive
    assert [i["id"] for i in ann.trashed()] == [a]
    assert _ids(ann.list(ws, archived=True)) == [b]


def test_archive_needs_update_and_leaving_trash_needs_delete(core):
    ann, bob = core.session("ann"), core.session("bob")
    ws = ann.create(content_type="application/vnd.agience.workspace+json",
                    context={"title": "W"})["id"]
    n = ann.create(content_type="text/markdown", context={"title": "N"}, parent=ws)["id"]
    with pytest.raises(NotFound):
        bob.archive(n)
    with pytest.raises(NotFound):
        bob.unarchive(n)
    ann.trash(n)
    assert ann.archive(n)["state"] == "archived"


def test_an_older_store_s_trash_stays_trash_once_folded_into_its_nodes(tmp_path):
    import sqlite3

    path = str(tmp_path / "old.db")
    cx = sqlite3.connect(path)
    cx.execute("CREATE TABLE nodes (id TEXT PRIMARY KEY, root_id TEXT NOT NULL, content_type TEXT "
               "NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, sealed BLOB, "
               "content_ref TEXT)")
    cx.execute("INSERT INTO nodes VALUES ('n1', 'n1', 'text/plain', 0, 0, NULL, NULL)")
    cx.execute("CREATE TABLE archived (node_id TEXT PRIMARY KEY, at REAL NOT NULL, by TEXT NOT NULL)")
    cx.execute("INSERT INTO archived VALUES ('n1', 0, 'ann')")
    cx.commit()
    cx.close()
    s = Store(path)
    try:
        assert s.trashed_among(["n1"]) == {"n1"} and s.kept_among(["n1"]) == set()
        assert s.archived_before(1.0) == [("n1", "ann")]
    finally:
        s.close()


def test_the_routes_archive_and_unarchive(core):
    from mantle.core.router import get_core, router
    from mantle.services.dependencies import AuthContext, get_auth

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann", principal_type="user",
                                                             user_id="ann")
    with TestClient(app) as c:
        ws = c.post("/core/nodes", json={"context": {"title": "W"}}).json()["id"]
        n = c.post("/core/nodes", json={"context": {"title": "N"}, "parent": ws}).json()["id"]
        assert c.post(f"/core/nodes/{n}/archive").json()["state"] == "archived"
        listed = c.get(f"/core/nodes/{ws}/children", params={"state": "archived"}).json()["items"]
        assert [i["id"] for i in listed] == [n]
        assert c.post(f"/core/nodes/{n}/unarchive").json()["state"] == "live"
        assert c.post("/core/nodes/nope/archive").status_code == 404
