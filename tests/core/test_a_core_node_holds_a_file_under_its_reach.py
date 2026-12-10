"""A file uploaded into a core workspace is held by the core: its node is made pending, its bytes
are sealed under the node's root and held by content address, and they read back only for a
person who reads the node (B-6887: uploads and downloads went through the old store, so a file put
in a core workspace made no core node and a core node's bytes could not be fetched)."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.seal import MAGIC
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth

BYTES = b"%PDF-1.7 the quarterly figures\x00\x01\x02"


class Tier:
    """A content store held in a dict, as the node's local tier holds one on disk."""

    def __init__(self):
        self.held = {}

    def put(self, ref, blob, collection=None):
        self.held[ref] = blob

    def get(self, ref, collection=None):
        return self.held[ref]


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    tier = Tier()
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: tier)
    monkeypatch.setattr(core_router, "_core", core)
    who = {"auth": AuthContext(principal_id="ann", principal_type="user", user_id="ann")}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: who["auth"]
    with TestClient(app) as client:
        yield client, who, tier
    core.store.close()


def _as(who, name):
    who["auth"] = AuthContext(principal_id=name, principal_type="user", user_id=name)


def test_a_file_uploaded_into_a_workspace_reads_back_through_the_core(world):
    client, who, tier = world
    workspace = client.post("/core/nodes", json={"context": {"title": "Reports"}}).json()["id"]

    started = client.post(f"/core/nodes/{workspace}/uploads",
                          json={"filename": "q3.pdf", "content_type": "application/pdf",
                                "size": len(BYTES)})
    assert started.status_code == 201, started.text
    up = started.json()
    nid = up["upload_id"]
    assert (up["mode"], up["method"], up["url"]) == ("proxied", "PUT", f"/core/nodes/{nid}/content")
    assert up["artifact"]["context"]["upload"]["status"] == "pending"
    assert client.get(f"/core/nodes/{nid}/content-url").status_code == 404, "no file yet"

    v = client.get(f"/core/nodes/{nid}").json()["version"]
    assert client.patch(f"/core/nodes/{nid}/upload", json={"status": "uploading",
                                                          "progress": 0.2}).status_code == 200
    moved = client.get(f"/core/nodes/{nid}").json()["version"]
    assert moved != v
    client.patch(f"/core/nodes/{nid}/upload", json={"status": "uploading", "progress": 0.6})
    assert client.get(f"/core/nodes/{nid}").json()["version"] == moved, "progress alone writes nothing"
    put = client.put(up["url"], content=BYTES, headers={"content-type": "application/pdf"})
    assert put.status_code == 200, put.text
    ctx = put.json()["context"]
    assert ctx["upload"]["status"] == "complete" and ctx["content_bytes"] == len(BYTES)

    assert [b for b in tier.held.values()] and all(b.startswith(MAGIC) and BYTES not in b
                                                    for b in tier.held.values()), "held sealed"
    assert client.get(f"/core/nodes/{nid}/content-url").json()["url"] == up["url"]
    got = client.get(up["url"])
    assert got.status_code == 200 and got.content == BYTES
    assert got.headers["content-type"].startswith("application/pdf")
    assert "q3.pdf" in got.headers["content-disposition"]
    assert client.get(up["url"], headers={"if-none-match": got.headers["etag"]}).status_code == 304

    again = client.put(up["url"], content=BYTES)
    assert again.status_code == 200 and len(tier.held) == 1, "the same bytes again write nothing"

    _as(who, "bob")
    for r in (client.get(up["url"]), client.get(f"/core/nodes/{nid}/content-url"),
              client.put(up["url"], content=b"not mine"),
              client.post(f"/core/nodes/{workspace}/uploads", json={"filename": "x.txt"})):
        assert r.status_code == 404, "a person who does not reach the node gets nothing of it"


def test_a_restored_version_brings_back_its_file(world):
    client, _, _ = world
    workspace = client.post("/core/nodes", json={"context": {"title": "W"}}).json()["id"]
    nid = client.post(f"/core/nodes/{workspace}/uploads", json={"filename": "a.txt"}).json()["upload_id"]
    client.put(f"/core/nodes/{nid}/content", content=b"first")
    first = client.get(f"/core/nodes/{nid}").json()["version"]
    client.put(f"/core/nodes/{nid}/content", content=b"second")
    assert client.get(f"/core/nodes/{nid}/content").content == b"second"
    assert client.post(f"/core/nodes/{nid}/versions/{first}/restore").status_code == 200
    assert client.get(f"/core/nodes/{nid}/content").content == b"first"
