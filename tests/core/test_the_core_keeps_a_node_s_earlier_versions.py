"""The core keeps each update's replaced version of a node, and History lists, reads and restores
them, each held to the node's reach (B-6915: History read the old store, so a card edited since
the cutover showed stale versions)."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth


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
        yield client, who
    core.store.close()


def _as(who, name):
    who["auth"] = AuthContext(principal_id=name, principal_type="user", user_id=name)


def test_history_lists_reads_and_restores_a_node_s_earlier_versions(world):
    client, who = world
    nid = client.post("/core/nodes", json={"context": {"title": "v1"}, "content": "one"}).json()["id"]
    first = client.get(f"/core/nodes/{nid}").json()["version"]
    assert client.get(f"/core/nodes/{nid}/versions").json() == {"items": []}
    assert client.put(f"/core/nodes/{nid}", json={"context": {"title": "v2"}, "content": "two"}).status_code == 200
    assert client.put(f"/core/nodes/{nid}", json={"context": {"title": "v3"}, "content": "three"}).status_code == 200
    items = client.get(f"/core/nodes/{nid}/versions").json()["items"]
    assert len(items) == 2 and items[-1]["version"] == first, "newest first; the first write is the oldest"
    assert [i["title"] for i in items] == ["v2", "v1"]
    old = client.get(f"/core/nodes/{nid}/versions/{first}").json()
    assert (old["context"]["title"], old["content"]) == ("v1", "one")
    back = client.post(f"/core/nodes/{nid}/versions/{first}/restore")
    assert back.status_code == 200, back.text
    now = client.get(f"/core/nodes/{nid}").json()
    assert (now["context"]["title"], now["content"]) == ("v1", "one")
    assert len(client.get(f"/core/nodes/{nid}/versions").json()["items"]) == 3, "the restore kept v3"

    _as(who, "bob")
    for r in (client.get(f"/core/nodes/{nid}/versions"),
              client.get(f"/core/nodes/{nid}/versions/{first}"),
              client.post(f"/core/nodes/{nid}/versions/{first}/restore")):
        assert r.status_code == 404, "a person who does not reach the node sees none of its History"
    _as(who, "ann")
    assert client.get(f"/core/nodes/{nid}/versions/nosuch").status_code == 404
