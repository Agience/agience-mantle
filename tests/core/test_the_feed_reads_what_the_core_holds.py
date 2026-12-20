"""The feed reads both stores a node holds artifacts in (Pharos design/feed.md). The web and the
personas make artifacts on the core, so a person's feed holds what changed there, beside what
changed in the current store, newest first, each with the container that brings it in; the
cursor reads on through both without repeating a row, and another person's core work is never in
it."""
from __future__ import annotations

import os
import time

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
COLLECTION = "application/vnd.agience.collection+json"
NOTE = "text/markdown"
ANN, BOB = "u-ann", "u-bob"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Ann reads a workspace in the current store with a note in it, and on the core holds a
    workspace with a collection of three notes; Bob has a workspace of his own on the core."""
    db = la.LatticeDatabase(str(tmp_path / "store.db"), origin="node-feed")
    for aid, cid, ct in (("old-desk", "", COLLECTION), ("old-note", "old-desk", NOTE)):
        la.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id=cid, name=aid,
                                        content_type=ct, content="", created_by=BOB,
                                        modified_by=BOB))
    la.create_grant(db, Grant(resource_id="old-desk", grantee_type="user", grantee_id=ANN,
                              granted_by=BOB, effect=Grant.EFFECT_ALLOW, can_read=True))
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    ann = core.session(ANN)
    home = ann.create(content_type=WORKSPACE, context={"title": "Home"})["id"]
    boiler = ann.create(content_type=COLLECTION, context={"title": "Boiler parts"}, parent=home)["id"]
    parts = []
    for name in ("valve", "pump", "gauge"):
        time.sleep(0.01)
        parts.append(ann.create(content_type=NOTE, context={"title": name}, content=name,
                                parent=boiler)["id"])
    bob = core.session(BOB)
    hidden = bob.create(content_type=NOTE, context={"title": "Bob's"},
                        parent=bob.create(content_type=WORKSPACE, context={"title": "Bob"})["id"])["id"]
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_store_db] = lambda: db
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=ANN, principal_type="user", user_id=ANN)
    yield TestClient(app), {"home": home, "boiler": boiler, "parts": parts, "hidden": hidden}
    core.store.close()


def _feed(client, cursor=None, limit=50):
    r = client.get("/artifacts/visible", params={"order": "changed", "limit": limit,
                                                 **({"cursor": cursor} if cursor else {})})
    assert r.status_code == 200, r.text
    return r.json()


def test_what_changed_on_the_core_is_in_the_feed_with_its_container(world):
    client, w = world
    items = {d["id"]: d for d in _feed(client)["items"]}
    assert set(w["parts"]) <= set(items), "the core's changes are in the feed"
    assert {items[p]["why"] for p in w["parts"]} == {w["boiler"]}
    assert items[w["parts"][0]]["name"] == "valve"
    assert "old-note" in items, "the current store's changes are in it too"
    assert w["hidden"] not in items, "another person's core work never is"
    newest = [d["id"] for d in _feed(client)["items"] if d["id"] in w["parts"]]
    assert newest == list(reversed(w["parts"])), "newest first"


def test_the_cursor_reads_on_through_both_stores_without_repeating(world):
    client, w = world
    page = _feed(client, limit=2)
    seen = [d["id"] for d in page["items"]]
    while page["has_more"]:
        page = _feed(client, page["next_cursor"], limit=2)
        seen += [d["id"] for d in page["items"]]
    assert len(seen) == len(set(seen))
    assert set(w["parts"]) | {w["home"], w["boiler"], "old-desk", "old-note"} <= set(seen)
    assert w["hidden"] not in seen
