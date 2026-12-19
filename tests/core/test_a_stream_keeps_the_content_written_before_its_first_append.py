"""A stream keeps what its node held before the first append: an open stream reads as that
content, then its segments, and finalising writes the same, so nothing written before the stream
lives only in History. A node never appended to has no stream to finalise and is refused. A
finalise names the version it read once appends stopped, so a context edit made after the first
append is kept."""
from __future__ import annotations

import hashlib
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core, NoStream, Session
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id="ann", principal_type="user", user_id="ann")
    with TestClient(app) as client:
        yield client, core
    core.store.close()


def _note(client, content="Agenda: budget, hiring"):
    return client.post("/core/nodes", json={"context": {"title": "Call"}, "content": content,
                                            "content_type": "text/plain"}).json()["id"]


def test_an_open_stream_reads_as_its_content_then_its_segments(world):
    client, _ = world
    nid = _note(client)
    client.post(f"/core/nodes/{nid}/segments", json={"text": "we start"})
    client.post(f"/core/nodes/{nid}/segments", json={"text": "we close"})
    node = client.get(f"/core/nodes/{nid}").json()
    assert node["content"] == "Agenda: budget, hiring\nwe start\nwe close"
    assert node["stream"] == {"state": "open", "segments": 2}


def test_finalising_keeps_the_content_ahead_of_the_segments(world):
    client, _ = world
    nid = _note(client)
    client.post(f"/core/nodes/{nid}/segments", json={"text": "we start"})
    done = client.post(f"/core/nodes/{nid}/finalise")
    assert done.status_code == 200, done.text
    joined = "Agenda: budget, hiring\nwe start"
    assert done.json()["stream"] == {"state": "final", "segments": 1,
                                     "sha256": hashlib.sha256(joined.encode()).hexdigest()}
    assert client.get(f"/core/nodes/{nid}").json()["content"] == joined


def test_a_stream_with_no_content_before_it_reads_as_its_segments_alone(world):
    client, _ = world
    nid = _note(client, content="")
    client.post(f"/core/nodes/{nid}/segments", json={"text": "only line"})
    assert client.get(f"/core/nodes/{nid}").json()["content"] == "only line"
    client.post(f"/core/nodes/{nid}/finalise")
    assert client.get(f"/core/nodes/{nid}").json()["content"] == "only line"


def test_finalising_a_node_never_appended_to_is_refused_and_changes_nothing(world):
    client, core = world
    nid = _note(client)
    before = client.get(f"/core/nodes/{nid}").json()
    refused = client.post(f"/core/nodes/{nid}/finalise")
    assert refused.status_code == 409, refused.text
    after = client.get(f"/core/nodes/{nid}").json()
    assert after["content"] == "Agenda: budget, hiring" and after["version"] == before["version"]
    assert core.store.stream_state(nid) is None
    with pytest.raises(NoStream):
        core.session("ann").finalise(nid)


def test_finalise_names_the_version_it_read_and_keeps_a_context_edit(world, monkeypatch):
    client, core = world
    nid = _note(client)
    client.post(f"/core/nodes/{nid}/segments", json={"text": "we start"})
    client.put(f"/core/nodes/{nid}", json={"context": {"title": "Budget call"}})
    seen = []
    real = Session.update

    def update(self, node_id, **kw):
        seen.append(kw.get("if_match"))
        return real(self, node_id, **kw)

    monkeypatch.setattr(Session, "update", update)
    client.post(f"/core/nodes/{nid}/finalise")
    assert seen and seen[0], "finalise names the version it read"
    node = client.get(f"/core/nodes/{nid}").json()
    assert node["context"]["title"] == "Budget call"
    assert node["content"] == "Agenda: budget, hiring\nwe start"


def test_a_write_between_the_read_and_the_update_is_read_again_not_overwritten(world, monkeypatch):
    client, core = world
    nid = _note(client)
    client.post(f"/core/nodes/{nid}/segments", json={"text": "we start"})
    real = Session.update
    raced = []

    def update(self, node_id, **kw):
        if kw.get("if_match") and not raced:
            raced.append(1)
            real(self, node_id, context={"title": "Renamed meanwhile"})
        return real(self, node_id, **kw)

    monkeypatch.setattr(Session, "update", update)
    client.post(f"/core/nodes/{nid}/finalise")
    node = client.get(f"/core/nodes/{nid}").json()
    assert node["context"]["title"] == "Renamed meanwhile"
    assert node["stream"]["state"] == "final" and raced
