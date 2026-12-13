"""Pilot A15, on the core: a write is refused rather than half-kept, a type lists with no search term,
and tags are set on create.

The pilot measured the old store: `POST /artifacts` dropped an unknown field (`tags`) and answered
201, a filter alone was refused as "not a recall", and tags could not be set on create. Here the
same calls go to a workspace on the core, through `/artifacts` as a persona or an agent makes them
and through the core's own routes as the web makes them.
"""
from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest

from mantle.core import router as core_router
from mantle.core.router import get_core
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.main import app
from mantle.routers import artifacts_router
from mantle.services.dependencies import AuthContext, get_auth, get_store_db

WORKSPACE = "application/vnd.agience.workspace+json"
TRANSCRIPT = "application/vnd.pilot.transcript+json"


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    monkeypatch.setattr(core_router, "_core", core)
    monkeypatch.setattr(artifacts_router, "_find_artifact", lambda db, aid: None)
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann", principal_type="user",
                                                             user_id="ann")
    app.dependency_overrides[get_store_db] = lambda: MagicMock()
    app.dependency_overrides[get_core] = lambda: core
    desk = core.session("ann").create(content_type=WORKSPACE, context={"title": "Desk"})["id"]
    yield desk, core
    app.dependency_overrides.pop(get_store_db, None)
    app.dependency_overrides.pop(get_core, None)
    core.store.close()


@pytest.mark.asyncio
async def test_a_create_with_an_unknown_field_is_refused_and_keeps_nothing(client, world):
    desk, core = world
    r = await client.post("/artifacts", json={"container_id": desk, "name": "weekly sync",
                                              "labels": ["ops"]})
    assert r.status_code == 422, r.text
    assert "labels" in r.text, "the refusal names the field"
    assert core.session("ann").list(desk)["items"] == [], "nothing was made"


@pytest.mark.asyncio
async def test_tags_set_on_create_are_kept_and_found(client, world):
    desk, core = world
    r = await client.post("/artifacts", json={"container_id": desk, "name": "weekly sync",
                                              "content_type": TRANSCRIPT, "tags": ["ops", "q3"]})
    assert r.status_code in (200, 201), r.text
    made = r.json()["id"]
    assert json.loads(r.json()["context"])["tags"] == ["ops", "q3"]
    assert core.session("ann").read(made)["context"]["tags"] == ["ops", "q3"]
    found = await client.get("/core/search", params={"q": "q3"})
    assert [i["id"] for i in found.json()["items"]] == [made], "a tag is searchable"


@pytest.mark.asyncio
async def test_a_type_lists_with_no_search_term(client, world):
    desk, core = world
    made = []
    for name in ("monday call", "tuesday call"):
        r = await client.post("/artifacts", json={"container_id": desk, "name": name,
                                                  "content_type": TRANSCRIPT})
        made.append(r.json()["id"])
    await client.post("/artifacts", json={"container_id": desk, "name": "a note"})
    r = await client.get("/core/visible", params={"content_type": TRANSCRIPT})
    assert r.status_code == 200, r.text
    assert sorted(i["id"] for i in r.json()["items"]) == sorted(made)
