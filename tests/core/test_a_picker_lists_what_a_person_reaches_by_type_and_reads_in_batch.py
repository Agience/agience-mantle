"""A picker on the core lists every node of the asked types a person reaches for an action, nested
ones included, each once and nothing out of reach or in Trash; a batch read answers the nodes of a
list of ids the person reads, in order, with one in Trash read as archived."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.attenuation import Mask
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.db.constants import STATE_ARCHIVED, STATE_LIVE
from mantle.services.dependencies import AuthContext, get_auth

COLLECTION = "application/vnd.agience.collection+json"
WORKSPACE = "application/vnd.agience.workspace+json"


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    who = {"auth": AuthContext(principal_id="ann", principal_type="user", user_id="ann")}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: who["auth"]

    def as_(user):
        who["auth"] = AuthContext(principal_id=user, principal_type="user", user_id=user)
    with TestClient(app) as client:
        yield client, as_, core
    core.store.close()


def _make(client, title, content_type="text/markdown", parent=None):
    r = client.post("/core/nodes", json={"content_type": content_type, "context": {"title": title},
                                         "parent": parent})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _names(client, *types, action="read"):
    r = client.get("/core/visible", params={"content_type": list(types), "action": action})
    assert r.status_code == 200, r.text
    return sorted(n["context"]["title"] for n in r.json()["items"])


def test_the_picker_lists_nested_places_of_the_asked_types_once(world):
    client, _, _ = world
    ws = _make(client, "Desk", WORKSPACE)
    shelf = _make(client, "Shelf", COLLECTION, parent=ws)
    _make(client, "Box", COLLECTION, parent=shelf)
    _make(client, "Note", parent=shelf)
    client.post(f"/core/nodes/{ws}/children", json={"node": _make(client, "Loose", COLLECTION)})
    assert _names(client, COLLECTION) == ["Box", "Loose", "Shelf"]
    assert _names(client, COLLECTION, WORKSPACE) == ["Box", "Desk", "Loose", "Shelf"]


def test_the_picker_keeps_to_the_action_and_leaves_out_trash(world):
    client, as_, core = world
    top = _make(client, "Shared", COLLECTION)
    inner = _make(client, "Inner", COLLECTION, parent=top)
    gone = _make(client, "Gone", COLLECTION, parent=top)
    client.post(f"/core/nodes/{gone}/trash")
    core.store.put_grant(GrantRow("g-bob", "bob", top, Mask.of(["read"]).code, "active"))
    as_("bob")
    assert _names(client, COLLECTION) == ["Inner", "Shared"]
    assert _names(client, COLLECTION, action="create") == []
    as_("ann")
    assert _names(client, COLLECTION, action="create") == ["Inner", "Shared"]
    assert client.get("/core/visible", params={"content_type": COLLECTION,
                                               "action": "fly"}).status_code == 422
    assert inner


def test_a_batch_read_answers_what_the_person_reads_in_order(world):
    client, as_, core = world
    a, b = _make(client, "A"), _make(client, "B")
    hidden = _make(client, "Hidden")
    client.post(f"/core/nodes/{b}/trash")
    core.store.put_grant(GrantRow("g-bob-a", "bob", a, Mask.of(["read"]).code, "active"))
    core.store.put_grant(GrantRow("g-bob-b", "bob", b, Mask.of(["read"]).code, "active"))
    as_("bob")
    r = client.post("/core/batch", json={"ids": [b, hidden, a, b]})
    assert r.status_code == 200, r.text
    assert [(n["id"], n["state"]) for n in r.json()["items"]] == [(b, STATE_ARCHIVED), (a, STATE_LIVE)]
