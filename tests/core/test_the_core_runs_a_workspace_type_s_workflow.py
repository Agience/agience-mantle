"""A type a workspace declares, as a type node made in it, guards the state of the nodes of that
type made in it or below it on the core, as on /artifacts (B-6993: the core's writes found only
platform types, so a workspace's own workflow was skipped)."""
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
from mantle.services.bootstrap_types import TYPE_DEFINITION_CONTENT_TYPE
from mantle.services.dependencies import AuthContext, get_auth

ISSUE = "application/vnd.example.issue+json"
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "working": {}},
    "transitions": [{"from": "open", "to": "working", "guard": {"required": ["assignee"]}}],
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    type_offers.set_definitions({})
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


def _make(client, parent=None, content_type="application/json", **ctx):
    body = {"content_type": content_type, "context": {"title": "t", **ctx}}
    if parent:
        body["parent"] = parent
    made = client.post("/core/nodes", json=body)
    assert made.status_code == 201, made.text
    return made.json()["id"]


def _status(client, nid):
    return client.get(f"/core/nodes/{nid}").json()["context"].get("status")


def test_a_workspace_type_s_guard_refuses_a_move_below_it(client):
    workspace = _make(client)
    _make(client, workspace, TYPE_DEFINITION_CONTENT_TYPE, target_content_type=ISSUE,
          definition={"content_type": ISSUE, "workflow": FLOW})
    inner = _make(client, workspace)
    issue = _make(client, inner, ISSUE)
    assert _status(client, issue) == "open", "a new one starts in the workspace workflow's initial state"

    r = client.put(f"/core/nodes/{issue}", json={"context": {"title": "t", "status": "working"}})
    assert r.status_code >= 400 and "assignee" in r.text
    assert _status(client, issue) == "open"
    r = client.put(f"/core/nodes/{issue}", json={"context": {"title": "t", "status": "working",
                                                             "assignee": "bo"}})
    assert r.status_code == 200, r.text
    assert _status(client, issue) == "working"


def test_outside_the_workspace_the_type_has_no_workflow(client):
    workspace = _make(client)
    _make(client, workspace, TYPE_DEFINITION_CONTENT_TYPE, target_content_type=ISSUE,
          definition={"content_type": ISSUE, "workflow": FLOW})
    elsewhere = _make(client)
    issue = _make(client, elsewhere, ISSUE)
    assert _status(client, issue) is None
    r = client.put(f"/core/nodes/{issue}", json={"context": {"title": "t", "status": "working"}})
    assert r.status_code == 200, r.text
