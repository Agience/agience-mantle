"""An artifact grows by appends on the core: each append is sealed apart from the node, searchable
once it returns, and keeps no version, so a thousand appends leave History empty and recall still
finds a word from the last one within a second. Finalising joins the appends into the content as
one version and stops further appends; only a person who may update the node appends to it."""
from __future__ import annotations

import os
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth

APPENDS = 1000


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    who = {"auth": AuthContext(principal_id="ann", principal_type="user", user_id="ann")}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: who["auth"]
    with TestClient(app) as client:
        yield client, who, core, tmp_path
    core.store.close()


def _as(who, name):
    who["auth"] = AuthContext(principal_id=name, principal_type="user", user_id=name)


def _files(root):
    return {p for p in root.rglob("*") if p.is_file() and not p.name.startswith("core.db")}


def test_a_thousand_appends_keep_no_version_and_the_last_is_found_within_a_second(world):
    client, _, core, tmp_path = world
    nid = client.post("/core/nodes", json={"context": {"title": "Standup transcript"},
                                           "content_type": "text/plain"}).json()["id"]
    before = client.get(f"/core/nodes/{nid}").json()["version"]
    files = _files(tmp_path)
    for n in range(APPENDS - 1):
        r = client.post(f"/core/nodes/{nid}/segments", json={"text": f"line {n} of the meeting"})
        assert r.status_code == 201, r.text
    last = client.post(f"/core/nodes/{nid}/segments", json={"text": "we close on quetzalcoatl"})
    assert last.json()["segment"] == APPENDS - 1

    started = time.perf_counter()
    hits = client.get("/core/search", params={"q": "quetzalcoatl"}).json()["items"]
    assert time.perf_counter() - started < 1.0, "recall of the last append is within a second"
    assert [h["id"] for h in hits] == [nid]

    node = client.get(f"/core/nodes/{nid}").json()
    assert node["version"] == before, "an append does not rewrite the node"
    assert node["stream"] == {"state": "open", "segments": APPENDS}
    lines = node["content"].split("\n")
    assert len(lines) == APPENDS and lines[0] == "line 0 of the meeting"
    assert lines[-1] == "we close on quetzalcoatl"
    assert client.get(f"/core/nodes/{nid}/versions").json() == {"items": []}, \
        "no append keeps a version"
    assert _files(tmp_path) == files, "no append writes a file of its own"
    raw = core.store.connect().execute("SELECT sealed FROM segments WHERE node_id = ?",
                                       (nid,)).fetchall()
    assert all(b"quetzalcoatl" not in bytes(b) for (b,) in raw), "a segment is stored sealed"


def test_finalising_joins_the_appends_as_one_version_and_stops_appends(world):
    client, _, _, _ = world
    nid = client.post("/core/nodes", json={"context": {"title": "Call"}}).json()["id"]
    for text in ("first part", "second part"):
        client.post(f"/core/nodes/{nid}/segments", json={"text": text})
    done = client.post(f"/core/nodes/{nid}/finalise")
    assert done.status_code == 200, done.text
    stream = done.json()["stream"]
    assert (stream["state"], stream["segments"]) == ("final", 2) and len(stream["sha256"]) == 64
    node = client.get(f"/core/nodes/{nid}").json()
    assert node["content"] == "first part\nsecond part" and node["stream"] == stream
    assert len(client.get(f"/core/nodes/{nid}/versions").json()["items"]) == 1, \
        "the whole stream is one version"
    refused = client.post(f"/core/nodes/{nid}/segments", json={"text": "late"})
    assert refused.status_code == 409
    assert client.post(f"/core/nodes/{nid}/finalise").json()["stream"] == stream, \
        "finalising again answers as it is"
    assert [h["id"] for h in client.get("/core/search", params={"q": "second"}).json()["items"]] \
        == [nid], "what was appended stays searchable"


def test_only_a_person_who_may_update_the_node_appends_or_finds_it(world):
    client, who, _, _ = world
    nid = client.post("/core/nodes", json={"context": {"title": "Private"}}).json()["id"]
    client.post(f"/core/nodes/{nid}/segments", json={"text": "zanzibar"})
    _as(who, "bob")
    assert client.post(f"/core/nodes/{nid}/segments", json={"text": "mine"}).status_code == 404
    assert client.post(f"/core/nodes/{nid}/finalise").status_code == 404
    assert client.get("/core/search", params={"q": "zanzibar"}).json()["items"] == []


def test_deleting_the_node_erases_its_appends_and_their_postings(world):
    client, _, core, _ = world
    nid = client.post("/core/nodes", json={"context": {"title": "Gone"}}).json()["id"]
    client.post(f"/core/nodes/{nid}/segments", json={"text": "ephemeral"})
    assert client.delete(f"/core/nodes/{nid}").status_code == 200
    cx = core.store.connect()
    assert cx.execute("SELECT COUNT(*) FROM segments").fetchone() == (0,)
    assert cx.execute("SELECT COUNT(*) FROM stream_postings").fetchone() == (0,)
