"""Needs you (Pharos design/feed.md): the feed marks each row that names the person in an action it
is waiting for, with the reason, by one rule over the row's own fields for every type. A slip
awaiting them, a work item assigned to them, a mention and a notice in their Inbox are in it, each
saying why; a signed slip, a notice done and a row that names no one are not."""
from __future__ import annotations

import json
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.db import lattice_api as la
from mantle.routers.artifacts_router import router
from mantle.services.dependencies import AuthContext, get_auth, get_store_db

pytestmark = pytest.mark.usefixtures("content_keys")

WORKSPACE = "application/vnd.agience.workspace+json"
COLLECTION = "application/vnd.agience.collection+json"
SLIP = "application/vnd.agience.permission-slip+json"
NOTICE = "application/vnd.agience.notice+json"
WORK = "application/vnd.agience.work-item+json"
NOTE = "text/markdown"
ANN = "u-ann"


@pytest.fixture
def feed(tmp_path, monkeypatch):
    db = la.LatticeDatabase(str(tmp_path / "store.db"), origin="node-needs")
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    ann = core.session(ANN)
    home = ann.create(content_type=WORKSPACE, context={"title": "Home"})["id"]
    inbox = ann.create(content_type=COLLECTION, context={"title": "Inbox"}, parent=home)["id"]
    from mantle.services.seed_provisioning import user_provisioning
    monkeypatch.setattr(user_provisioning, "inbox_of", lambda _db, who: inbox if who == ANN else None)

    def make(name, ct, context, content="", parent=home):
        return name, ann.create(content_type=ct, context={"title": name, **context},
                                content=content, parent=parent)["id"]
    rows = dict([
        make("request", SLIP, {}, json.dumps({"grantor": ANN, "actions": ["read"]})),
        make("signed", SLIP, {}, json.dumps({"grantor": ANN, "actions": ["read"], "sig": "s"})),
        make("ticket", WORK, {"kind": "task", "state": "open", "assignee": ANN}),
        make("mention", NOTE, {"mentions": ["u-bob", ANN]}),
        make("notice", NOTICE, {"status": "open"}, parent=inbox),
        make("notice done", NOTICE, {"status": "done"}, parent=inbox),
        make("kept", NOTE, {}, parent=inbox),
        make("plain", NOTE, {}),
    ])
    # The notice's workflow, as its type declares it, read when the feed is (the rows above were
    # made before it, so the one done needs no walk through its transitions).
    from mantle.services import type_offers
    monkeypatch.setitem(type_offers._definitions, NOTICE, {"workflow": {
        "field": "status", "initial": "open",
        "states": {"open": {}, "snoozed": {}, "done": {"closes": True}},
        "transitions": [{"from": "open", "to": "done"}, {"from": "snoozed", "to": "done"}]}})
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_store_db] = lambda: db
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=ANN, principal_type="user", user_id=ANN)
    r = TestClient(app).get("/artifacts/visible", params={"order": "changed", "limit": 50})
    assert r.status_code == 200, r.text
    by_id = {d["id"]: d for d in r.json()["items"]}
    yield {name: by_id[i].get("needs") for name, i in rows.items() if i in by_id}
    core.store.close()


def test_what_waits_on_the_person_is_in_needs_you_saying_why(feed):
    assert feed["request"] == "asks your approval"
    assert feed["ticket"] == "assigned to you"
    assert feed["mention"] == "you are mentioned"
    assert feed["notice"] == "in your Inbox"


def test_what_is_answered_or_names_no_one_is_not(feed):
    assert feed["signed"] is None
    assert feed["notice done"] is None
    assert feed["plain"] is None
    assert feed["kept"] is None, "a note the person keeps in their Inbox asks nothing of them"
