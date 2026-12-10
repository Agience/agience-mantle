"""A type's workflow guards its state on the core as on /artifacts (`services.workflow`): a new one
starts in the initial state, a move is a declared transition whose guard holds, and a refused move
answers the guard's reason and writes nothing (B-6905: the core's writes skipped every guard)."""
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

TICKET = "application/vnd.example.ticket+json"
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "working": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working", "guard": {"required": ["assignee"]}},
        {"from": "working", "to": "done", "guard": {"matches": {"resolution": "^(fixed|wont-do)$"}}},
    ],
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    type_offers.set_definitions({TICKET: {"content_type": TICKET, "workflow": FLOW}})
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


def _status(client, nid):
    return client.get(f"/core/nodes/{nid}").json()["context"].get("status")


def _put(client, nid, **ctx):
    return client.put(f"/core/nodes/{nid}", json={"context": {"title": "t", **ctx}})


def test_a_new_one_starts_in_the_initial_state_and_no_other(client):
    made = client.post("/core/nodes", json={"content_type": TICKET, "context": {"title": "t"}})
    assert made.status_code == 201, made.text
    assert _status(client, made.json()["id"]) == "open"
    refused = client.post("/core/nodes", json={"content_type": TICKET,
                                               "context": {"title": "t", "status": "done"}})
    assert refused.status_code >= 400 and "starts in 'open'" in refused.text


def test_a_move_runs_its_guard_and_a_refused_one_writes_nothing(client):
    nid = client.post("/core/nodes", json={"content_type": TICKET, "context": {"title": "t"}}).json()["id"]
    r = _put(client, nid, status="working")
    assert r.status_code >= 400 and "assignee" in r.text
    assert _status(client, nid) == "open"
    r = _put(client, nid, status="done")
    assert r.status_code >= 400 and "no transition" in r.text
    assert _put(client, nid, status="working", assignee="bo").status_code == 200
    assert _status(client, nid) == "working"
    r = _put(client, nid, status="done", assignee="bo", resolution="maybe")
    assert r.status_code >= 400 and _status(client, nid) == "working"
    assert _put(client, nid, status="done", assignee="bo", resolution="fixed").status_code == 200
    assert _status(client, nid) == "done"
