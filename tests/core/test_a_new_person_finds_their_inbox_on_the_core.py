"""A person whose first workspace was made only in the current store (everyone who signed up after
the core was migrated) has an Inbox on the core from their first request, under the id the
current store gives it, so the web app opens a workspace for them. One with a workspace of their
own named Inbox already gets no second one, one whose workspaces are named otherwise or not at
all gets one, and making it twice makes one."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE as WORKSPACE
from mantle.services.dependencies import AuthContext, get_auth
from mantle.services.seed_provisioning.user_provisioning import inbox_workspace_id

WITH_INBOX = core_router.with_inbox


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(core_router, "with_inbox", WITH_INBOX)
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    who = {"id": "ann"}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=who["id"], principal_type="user", user_id=who["id"])
    with TestClient(app) as client:
        yield client, core, who
    core.store.close()


def _workspaces(client):
    return client.get("/core/roots", params={"content_type": WORKSPACE}).json()["items"]


def test_a_new_person_s_first_request_finds_their_inbox(world):
    client, core, _ = world
    got = _workspaces(client)
    assert [(w["id"], w["context"]["title"], w["created_by"]) for w in got] == [
        (inbox_workspace_id("ann"), "Inbox", "ann")]
    assert "create" in got[0]["allowed_actions"]
    core.inboxed.clear()                                  # a restart: checked again, made once
    assert [w["id"] for w in _workspaces(client)] == [inbox_workspace_id("ann")]


def _made_first(client, core, who, title):
    core.inboxed.add("bob")
    who["id"] = "bob"
    made = client.post("/core/nodes", json={"content_type": WORKSPACE,
                                            "context": {"title": title}}).json()
    core.inboxed.clear()
    return made["id"]


def test_one_whose_oldest_workspace_is_their_inbox_gets_no_second(world):
    client, core, who = world
    made = _made_first(client, core, who, "Inbox")
    assert [w["id"] for w in _workspaces(client)] == [made]


@pytest.mark.parametrize("title", ["Desk", ""])
def test_one_made_before_the_inbox_gets_one_and_keeps_their_own(world, title):
    client, core, who = world
    made = _made_first(client, core, who, title)
    assert [w["id"] for w in _workspaces(client)] == [made, inbox_workspace_id("bob")]
    core.inboxed.clear()
    assert [w["id"] for w in _workspaces(client)] == [made, inbox_workspace_id("bob")]
