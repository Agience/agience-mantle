"""Pilot A11, on the core: a delete erases what a node held, every version of it, from the shard's
files.

The pilot measured the old store: create, update twice, delete; the content store's blob count went
132 -> 133 -> 134 -> 135 and stayed 135 after the delete, so every version's content was still on
disk. Here a node's file is put three times (three versions, three blobs) and deleted through the
core's HTTP API, over a real content store on disk: the blob count returns to what it was before the
create, the versions are gone, and a blob another row still names is reported and kept, not removed.
The store's own file keeps no page of what was erased (`secure_delete`, then a truncating
checkpoint).
"""
from __future__ import annotations

import os
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Node, Store
from mantle.db.content_cache import FileContentCache
from mantle.db.content_tier import TieredContentStore
from mantle.services.dependencies import AuthContext, get_auth


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    cas = tmp_path / "cas"
    tier = TieredContentStore(FileContentCache(str(cas), key=os.urandom(32)))
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: tier)
    monkeypatch.setattr(core_router, "_core", core)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann", principal_type="user",
                                                             user_id="ann")
    with TestClient(app) as client:
        yield client, core, cas
    core.store.close()


def _blobs(cas) -> int:
    return sum(len(files) for _, _, files in os.walk(cas)) if cas.exists() else 0


def _put(client, nid, data: bytes):
    r = client.put(f"/core/nodes/{nid}/content", content=data,
                   headers={"Content-Type": "application/octet-stream"})
    assert r.status_code == 200, r.text


def test_create_update_twice_and_delete_leaves_the_blob_count_where_it_began(world):
    client, core, cas = world
    desk = client.post("/core/nodes", json={"context": {"title": "Desk"}}).json()["id"]
    before = _blobs(cas)
    nid = client.post("/core/nodes", json={"content_type": "text/plain", "parent": desk,
                                           "context": {"title": "call transcript"}}).json()["id"]
    counts = []
    for text in (b"first take of the call", b"second take of the call", b"third take of the call"):
        _put(client, nid, text)
        counts.append(_blobs(cas))
    assert counts == [before + 1, before + 2, before + 3], "each version keeps its own blob"
    assert len(client.get(f"/core/nodes/{nid}/versions").json()["items"]) >= 3

    r = client.delete(f"/core/nodes/{nid}")
    assert r.status_code == 200, r.text
    assert r.json()["deleted"] == [nid] and r.json()["blobs"] == 3 and r.json()["shared_blobs"] == []
    assert _blobs(cas) == before, "every version's blob is gone"
    assert client.get(f"/core/nodes/{nid}").status_code == 404
    assert client.get(f"/core/nodes/{nid}/versions").status_code == 404
    assert core.store.content_refs([nid]) == set(), "no row or version names a blob"


def test_a_blob_another_row_still_names_is_reported_and_kept(world):
    client, core, cas = world
    desk = client.post("/core/nodes", json={"context": {"title": "Desk"}}).json()["id"]
    nid = client.post("/core/nodes", json={"parent": desk, "context": {"title": "notes"}}).json()["id"]
    _put(client, nid, b"the same recording")
    ref = core.store.node(nid).content_ref
    other = core.store.node(nid)
    core.store.put_node(Node("other-node", desk, other.content_type, other.created_at, other.updated_at,
                             other.sealed, ref))
    held = _blobs(cas)

    r = client.delete(f"/core/nodes/{nid}")
    assert r.status_code == 200, r.text
    assert r.json()["shared_blobs"] == [ref] and r.json()["blobs"] == 0
    assert _blobs(cas) == held, "a blob another row names is not removed"


def test_the_store_file_keeps_no_page_of_what_was_erased(world, tmp_path):
    client, core, _ = world
    desk = client.post("/core/nodes", json={"context": {"title": "Desk"}}).json()["id"]
    nid = client.post("/core/nodes", json={"parent": desk, "context": {"title": "erase me"},
                                           "content": "x" * 4000}).json()["id"]
    sealed = core.store.node(nid).sealed
    assert client.delete(f"/core/nodes/{nid}").status_code == 200
    assert core.store.connect().execute("PRAGMA secure_delete").fetchone()[0] == 1
    raw = b"".join(p.read_bytes() for p in tmp_path.iterdir() if p.name.startswith("core.db"))
    assert sealed[:64] not in raw, "the erased row's sealed bytes are not in the store's files"
    assert sqlite3  # the store is SQLite: the check reads its main file and WAL as bytes


def _file_node(client):
    desk = client.post("/core/nodes", json={"context": {"title": "Desk"}}).json()["id"]
    return client.post("/core/nodes", json={"content_type": "text/plain", "parent": desk,
                                            "context": {"title": "notes"}}).json()["id"]


def test_a_version_written_while_the_delete_waits_for_its_lock_is_erased_too(world, monkeypatch):
    client, core, cas = world
    before = _blobs(cas)
    nid = _file_node(client)
    _put(client, nid, b"the first take")
    from mantle.core import service
    real = service.Session._in_one
    raced = []

    def late_write_then(self, fn):
        if not raced:                       # a writer commits between the delete's walk and its lock
            raced.append(core.session("ann").put_bytes(nid, b"a take written in the gap"))
        return real(self, fn)

    monkeypatch.setattr(service.Session, "_in_one", late_write_then)
    r = client.delete(f"/core/nodes/{nid}")
    assert r.status_code == 200 and raced, r.text
    assert r.json()["blobs"] == 2, "both takes' blobs are removed"
    assert _blobs(cas) == before, "no blob is left that no row names"


def test_a_delete_stopped_after_its_rows_leaves_a_record_the_next_sweep_clears(world, monkeypatch):
    client, core, cas = world
    before = _blobs(cas)
    nid = _file_node(client)
    _put(client, nid, b"one take")
    _put(client, nid, b"another take")
    real = Core.sweep_blobs
    monkeypatch.setattr(Core, "sweep_blobs", lambda self: (_ for _ in ()).throw(RuntimeError("stopped")))
    with pytest.raises(RuntimeError):
        core.session("ann").delete(nid)
    assert core.store.node(nid) is None, "the rows are gone"
    assert _blobs(cas) == before + 2 and len(core.store.blob_drops()) == 2, \
        "the blobs are still there, and recorded"
    monkeypatch.setattr(Core, "sweep_blobs", real)
    core.purge_expired()
    assert _blobs(cas) == before and core.store.blob_drops() == [], "the next sweep removes them"
