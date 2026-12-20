"""Who wrote it, how far the reader trusts them, and an end (Pharos design/feed.md, "Who wrote it,
and how far you trust them" and "It ends"). An agent's item names the agent, the person it acts
for and its prompt; an unknown maker's item ranks below a vouched maker's; after the last new item
the feed says the person is caught up and pages no further."""
from __future__ import annotations

import os
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import artifacts as core_artifacts
from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.db import lattice_api as la
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.routers.artifacts_router import router
from mantle.services import vouches
from mantle.services.dependencies import AuthContext, get_auth, get_store_db

pytestmark = pytest.mark.usefixtures("content_keys")

WORKSPACE = "application/vnd.agience.workspace+json"
COLLECTION = "application/vnd.agience.collection+json"
NOTE = "text/markdown"
ANN, BOB, CAROL = "u-ann", "u-bob", "u-carol"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Ann reads Bob's desk in the current store, with a note from Bob (whom Ann vouched for) and a
    newer one from Carol (whom no one did). On the core her agent wrote her a summary, prompted by
    a note of hers."""
    db = la.LatticeDatabase(str(tmp_path / "store.db"), origin="node-feed")
    la.create_artifact(db, Artifact(id="desk", root_id="desk", collection_id="", name="desk",
                                    content_type=COLLECTION, content="", created_by=BOB, modified_by=BOB))
    la.create_grant(db, Grant(resource_id="desk", grantee_type="user", grantee_id=ANN,
                              granted_by=BOB, effect=Grant.EFFECT_ALLOW, can_read=True))
    for aid, who in (("from-bob", BOB), ("from-carol", CAROL)):
        time.sleep(0.01)
        la.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id="desk", name=aid,
                                        content_type=NOTE, content=aid, created_by=who, modified_by=who))
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    ann = core.session(ANN)
    home = ann.create(content_type=WORKSPACE, context={"title": "Home"})["id"]
    prompt = ann.create(content_type=NOTE, context={"title": "Summarise the week"}, content="?", parent=home)["id"]
    summary = core_artifacts.call(ann, "create_artifact",
                                  {"name": "The week", "content": "...", "container_id": home},
                                  {"via": "mcp", "client": "agent-ann-assistant"})["id"]
    ann.link(summary, "prompted-by", prompt)
    monkeypatch.setattr(vouches, "graph", lambda reader, **_: {ANN: {BOB}} if reader == ANN else {})
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_store_db] = lambda: db
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id=ANN, principal_type="user", user_id=ANN)
    yield TestClient(app), {"prompt": prompt, "summary": summary}
    core.store.close()


def _feed(client, cursor=None, limit=50):
    r = client.get("/artifacts/visible", params={"order": "changed", "limit": limit,
                                                 **({"cursor": cursor} if cursor else {})})
    assert r.status_code == 200, r.text
    return r.json()


def test_an_agent_s_item_shows_the_agent_the_person_it_acts_for_and_its_prompt(world):
    client, w = world
    items = {d["id"]: d for d in _feed(client)["items"]}
    summary = items[w["summary"]]
    assert summary["maker"] == {"kind": "agent", "person": ANN, "agent": "agent-ann-assistant"}
    assert summary["prompt"] == w["prompt"], "the prompt is kept with its output"
    assert items["from-bob"]["maker"] == {"kind": "person", "person": BOB}
    assert "prompt" not in items["from-bob"]


def test_an_unknown_maker_s_item_ranks_below_a_vouched_maker_s(world):
    client, _ = world
    items = _feed(client)["items"]
    order = [d["id"] for d in items]
    dist = {d["id"]: d["distance"] for d in items}
    assert dist["from-bob"] == 1 and dist["from-carol"] is None
    assert order.index("from-bob") < order.index("from-carol"), "Carol's newer item ranks below Bob's"
    assert set(order) >= {"from-bob", "from-carol"}, "a vouch orders the page and removes nothing from it"


def test_after_the_last_new_item_the_feed_is_caught_up_and_pages_no_further(world):
    client, _ = world
    page = _feed(client, limit=1)
    assert page["has_more"] and not page["caught_up"]
    while page["has_more"]:
        page = _feed(client, page["next_cursor"], limit=1)
    assert page["caught_up"] and page["next_cursor"] is None
