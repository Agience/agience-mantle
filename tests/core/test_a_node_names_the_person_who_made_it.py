"""Every node read from the core names the person who made it, a root and a member alike, and an
update keeps it: what a person made can be told apart from what was shared with them."""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core.artifacts import as_artifact
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth


def test_a_root_and_its_member_name_their_maker_through_an_update(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id="ann", principal_type="user", user_id="ann")
    try:
        with TestClient(app) as client:
            box = client.post("/core/nodes", json={"context": {"title": "Box"}}).json()
            item = client.post("/core/nodes", json={"context": {"title": "Item"},
                                                    "parent": box["id"]}).json()
            assert box["created_by"] == "ann" and item["created_by"] == "ann"
            client.put(f"/core/nodes/{item['id']}", json={"context": {"title": "Renamed"}})
            got = client.get(f"/core/nodes/{item['id']}").json()
            assert got["context"]["title"] == "Renamed" and got["created_by"] == "ann"
            listed = client.get(f"/core/nodes/{box['id']}/children").json()["items"]
            assert [n["created_by"] for n in listed] == ["ann"]
            assert as_artifact(got)["created_by"] == "ann"
    finally:
        core.store.close()
