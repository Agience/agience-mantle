"""A person removes what they hold Delete on in the core: Trash archives a node, so it leaves every
list and search and waits in their Trash until they take it back or delete it, and delete erases a
node and every member reached only through it. A Key in Trash, inside a container in Trash, or
deleted, no longer authenticates."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.attenuation import Mask
from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import FULL, Core
from mantle.core.store import GrantRow, Store
from mantle.services import artifact_tokens, type_offers
from mantle.services.dependencies import AuthContext, get_auth

KEY = "application/vnd.example.key+json"
RULE = {"stamp": "token", "prefix": "agk_", "hint": "hint", "acts": "agent",
        "reach": "collections", "actions": "actions", "ends": "expires_at"}
NONE_HERE = NS(artifacts=NS(versions_of=lambda root_id: []))


@pytest.fixture
def world(tmp_path, monkeypatch):
    type_offers.set_definitions({KEY: {"content_type": KEY,
                                       "fields": {"token_hash": {"on_create": RULE}}}})
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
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
    type_offers.set_definitions({})


def _make(client, title, parent=None):
    r = client.post("/core/nodes", json={"context": {"title": title}, "parent": parent})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _kids(client, node):
    return [n["id"] for n in client.get(f"/core/nodes/{node}/children").json()["items"]]


def _key(client, ws):
    later = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    r = client.post("/core/nodes", json={"content_type": KEY, "parent": ws, "context": {
        "title": "k", "collections": [ws], "actions": ["read"], "expires_at": later}})
    assert r.status_code == 201, r.text
    return r.json()["id"], r.json()["issued"]["token_hash"]


def test_trash_takes_a_node_out_of_view_and_untrash_brings_it_back(world):
    client, _, _ = world
    ws = _make(client, "Board")
    plan = _make(client, "Quarterly plan", parent=ws)
    r = client.post(f"/core/nodes/{plan}/trash")
    assert r.status_code == 200 and r.json()["state"] == "archived"
    assert _kids(client, ws) == []
    assert client.get("/core/search", params={"q": "quarterly"}).json()["items"] == []
    assert client.get(f"/core/nodes/{plan}").json()["state"] == "archived"
    assert [n["id"] for n in client.get("/core/trash").json()["items"]] == [plan]
    assert client.post(f"/core/nodes/{plan}/untrash").json()["state"] == "live"
    assert _kids(client, ws) == [plan] and client.get("/core/trash").json()["items"] == []
    client.post(f"/core/nodes/{ws}/trash")
    assert client.get("/core/roots").json()["items"] == []


def test_one_without_delete_cannot_trash_or_delete_and_is_told_it_is_not_found(world):
    client, as_, core = world
    ws = _make(client, "Board")
    core.store.put_grant(GrantRow("g-bob", "bob", ws, Mask.of(["read"]).code, "active"))
    as_("bob")
    assert client.get(f"/core/nodes/{ws}").status_code == 200
    assert client.post(f"/core/nodes/{ws}/trash").status_code == 404
    assert client.delete(f"/core/nodes/{ws}").status_code == 404
    as_("ann")
    assert client.get(f"/core/nodes/{ws}").json()["state"] == "live"


def test_delete_erases_a_node_and_what_is_reached_only_through_it(world):
    client, _, core = world
    ws = _make(client, "Board")
    other = _make(client, "Archive")
    box = _make(client, "Box", parent=ws)
    alone = _make(client, "inner", parent=box)
    deeper = _make(client, "deeper", parent=alone)
    shared = _make(client, "both places", parent=box)
    core.store.put_edge(other, shared, origin=False, propagate=FULL)
    r = client.delete(f"/core/nodes/{box}")
    assert r.status_code == 200 and r.json()["deleted"] == sorted([box, alone, deeper])
    for gone in (box, alone, deeper):
        assert client.get(f"/core/nodes/{gone}").status_code == 404
        assert core.store.node(gone) is None and not core.store.parents(gone)
    assert _kids(client, ws) == [] and _kids(client, other) == [shared]
    assert client.get("/core/search", params={"q": "inner"}).json()["items"] == []


def test_a_key_in_trash_inside_trash_or_deleted_does_not_authenticate(world):
    client, _, _ = world
    ws = _make(client, "Board")
    kid, token = _key(client, ws)
    assert artifact_tokens.auth_of(NONE_HERE, token) is not None
    client.post(f"/core/nodes/{kid}/trash")
    assert artifact_tokens.auth_of(NONE_HERE, token) is None
    client.post(f"/core/nodes/{kid}/untrash")
    assert artifact_tokens.auth_of(NONE_HERE, token) is not None
    client.post(f"/core/nodes/{ws}/trash")
    assert artifact_tokens.auth_of(NONE_HERE, token) is None
    client.post(f"/core/nodes/{ws}/untrash")
    assert client.delete(f"/core/nodes/{kid}").status_code == 200
    assert artifact_tokens.auth_of(NONE_HERE, token) is None
