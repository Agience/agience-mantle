"""A work item's type may give it no workflow: the item's ``workflow`` field then names a workflow
artifact, whose block guards each state move, so a team writes its own process as data and the
type stays as it is. A move the artifact does not declare is refused 409; an item that names no
workflow moves freely; a write that drops the name is still guarded by the stored one."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import type_offers
from mantle.services.dependencies import AuthContext, get_auth

ITEM = "application/vnd.example.work-item+json"
FLOW = {
    "field": "state",
    "initial": "open",
    "states": {"open": {}, "working": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working"},
        {"from": "working", "to": "done", "guard": {"matches": {"resolution": "^(fixed|wont-do)$"}}},
    ],
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "fields": {}}})
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann", principal_type="user",
                                                             user_id="ann")
    with TestClient(app) as c:
        yield c
    core.store.close()
    type_offers.set_definitions({})


def _make(client, ctx, ct=ITEM):
    r = client.post("/core/nodes", json={"content_type": ct, "context": ctx})
    assert r.status_code in (200, 201), r.text
    return r.json()["id"]


def _move(client, nid, ctx):
    return client.put(f"/core/nodes/{nid}", json={"context": ctx})


def test_the_named_workflow_guards_each_move(client):
    flow = _make(client, {"title": "Board process", "workflow": FLOW}, ct="application/json")
    nid = _make(client, {"title": "t", "workflow": flow})
    assert _move(client, nid, {"title": "t", "workflow": flow, "state": "done"}).status_code == 409
    assert _move(client, nid, {"title": "t", "workflow": flow, "state": "working"}).status_code == 200
    refused = _move(client, nid, {"title": "t", "workflow": flow, "state": "done"})
    assert refused.status_code == 409, refused.text
    done = _move(client, nid, {"title": "t", "workflow": flow, "state": "done", "resolution": "fixed"})
    assert done.status_code == 200, done.text


def test_dropping_the_name_does_not_escape_the_guard(client):
    flow = _make(client, {"title": "Board process", "workflow": FLOW}, ct="application/json")
    nid = _make(client, {"title": "t", "workflow": flow})
    assert _move(client, nid, {"title": "t", "state": "done"}).status_code == 409


def test_an_item_that_names_no_workflow_moves_freely(client):
    nid = _make(client, {"title": "t"})
    assert _move(client, nid, {"title": "t", "state": "done"}).status_code == 200
