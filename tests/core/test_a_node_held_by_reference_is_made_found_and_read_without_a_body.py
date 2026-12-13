"""Pilot A1, on the core: content by reference. A node with a `source_uri`, a `content_hash`, an
embedding and a short summary, and no body, is made, found and read; the read answers the reference,
not a failure for the missing body, and nothing was put in the content store.
"""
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

REFERENCE = {
    "title": "Weekly planning call",
    "description": "the roadmap review with the platform team",
    "source_uri": "https://meetings.example/recordings/4471",
    "content_hash": "sha256:9f2b6c1e0d4a7f3b8e5c2a1d6f9b0e3c7a4d1f8b2e5c9a6d3f0b7e4a1c8d5f2b",
    "embedding": [0.12, -0.03, 0.88, 0.41],
}


class Tier:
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
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann", principal_type="user",
                                                             user_id="ann")
    with TestClient(app) as client:
        yield client, tier
    core.store.close()


def test_a_node_with_only_a_reference_is_made_found_and_read(world):
    client, tier = world
    desk = client.post("/core/nodes", json={"context": {"title": "Desk"}}).json()["id"]
    made = client.post("/core/nodes", json={"content_type": "application/vnd.pilot.meeting+json",
                                            "parent": desk, "context": REFERENCE})
    assert made.status_code == 201, made.text
    nid = made.json()["id"]
    assert tier.held == {}, "no body was stored"

    for word in ("planning", "roadmap"):
        found = client.get("/core/search", params={"q": word}).json()["items"]
        assert [i["id"] for i in found] == [nid], word

    got = client.get(f"/core/nodes/{nid}")
    assert got.status_code == 200, got.text
    ctx = got.json()["context"]
    for key in ("source_uri", "content_hash", "embedding"):
        assert ctx[key] == REFERENCE[key], key
    assert got.json().get("content") in (None, ""), "the read answers the reference, not a body"
    assert client.get(f"/core/nodes/{nid}/content").status_code == 404, "there is no file to fetch"
