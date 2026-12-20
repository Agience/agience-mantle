"""Offline, the person's own node answers the feed from what it holds (Pharos design/feed.md, "How
it is served"): the feed reads the node's own two stores, so with every connection off the machine
refused it still answers, both stores' rows and Needs you included."""
from __future__ import annotations

import json
import os
import socket

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.db import lattice_api as la
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.routers.artifacts_router import router
from mantle.services.dependencies import AuthContext, get_auth, get_store_db

pytestmark = pytest.mark.usefixtures("content_keys")

WORKSPACE = "application/vnd.agience.workspace+json"
SLIP = "application/vnd.agience.permission-slip+json"
ANN = "u-ann"


def test_with_the_network_gone_the_node_answers_the_feed(tmp_path, monkeypatch):
    db = la.LatticeDatabase(str(tmp_path / "store.db"), origin="node-offline")
    la.create_artifact(db, Artifact(id="desk", root_id="desk", collection_id="", name="desk",
                                    content_type=WORKSPACE, content="", created_by=ANN,
                                    modified_by=ANN))
    la.create_grant(db, Grant(resource_id="desk", grantee_type="user", grantee_id=ANN,
                              granted_by=ANN, effect=Grant.EFFECT_ALLOW, can_read=True))
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    ann = core.session(ANN)
    home = ann.create(content_type=WORKSPACE, context={"title": "Home"})["id"]
    ask = ann.create(content_type=SLIP, context={"title": "May the build ship?"}, parent=home,
                     content=json.dumps({"grantor": ANN, "actions": ["invoke"]}))["id"]

    connect, create = socket.socket.connect, socket.create_connection

    def away(address) -> bool:          # the event loop's own pipe is a loopback pair
        host = address[0] if isinstance(address, tuple) else ""
        return host not in ("127.0.0.1", "::1", "localhost")

    def offline_connect(sock, address, *a, **k):
        if away(address):
            raise OSError("the network is down")
        return connect(sock, address, *a, **k)

    def offline_create(address, *a, **k):
        if away(address):
            raise OSError("the network is down")
        return create(address, *a, **k)
    monkeypatch.setattr(socket.socket, "connect", offline_connect)
    monkeypatch.setattr(socket, "create_connection", offline_create)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_store_db] = lambda: db
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=ANN, principal_type="user", user_id=ANN)
    r = TestClient(app).get("/artifacts/visible", params={"order": "changed", "limit": 50})
    assert r.status_code == 200, r.text
    items = {d["id"]: d for d in r.json()["items"]}
    assert "desk" in items and ask in items, "both stores' rows, read from the node alone"
    assert items[ask]["needs"] == "asks your approval"
    core.store.close()
