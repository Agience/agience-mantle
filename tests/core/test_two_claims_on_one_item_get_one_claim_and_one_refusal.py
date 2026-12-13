"""A state move is written only on the version its guards ran on (`Session.update`): of two
claims that read an open item at once, one moves it and the other is refused with a 409 that
names the state it holds now and its holder, and nothing of the second is written. A failing
guard refuses with its own reason."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.attenuation import Mask
from mantle.core import router as core_router
from mantle.core import service
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.services import type_offers
from mantle.services.dependencies import AuthContext, get_auth

ITEM = "application/vnd.example.item+json"
FLOW = {
    "field": "state",
    "initial": "open",
    "states": {"open": {}, "working": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working"},
        {"from": "working", "to": "done", "guard": {"matches": {"resolution": "^(fixed|wont-do)$"}}},
    ],
}
DEFINITION = {"content_type": ITEM, "workflow": FLOW, "fields": {
    "holder": {"on_update": {"stamp": "caller", "when": "state", "to": ["working"]}}}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    type_offers.set_definitions({ITEM: DEFINITION})
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    who = {"auth": _as("ann")}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: who["auth"]
    with TestClient(app) as client:
        nid = client.post("/core/nodes", json={"content_type": ITEM, "context": {"title": "t"}}).json()["id"]
        core.store.put_grant(GrantRow("g-bo", "bo", nid, Mask.of(["read", "update"]).code, "active"))
        yield client, who, nid, core
    core.store.close()
    type_offers.set_definitions({})


def _as(name):
    return AuthContext(principal_id=name, principal_type="user", user_id=name)


def _claim(client, nid):
    return client.put(f"/core/nodes/{nid}", json={"context": {"title": "t", "state": "working"}})


def _ctx(client, nid):
    return client.get(f"/core/nodes/{nid}").json()["context"]


def test_two_claims_read_at_once_get_one_claim_and_one_refusal_naming_the_holder(world, monkeypatch):
    client, _, nid, core = world
    ruled, answers = service._ruled, {}

    def bo_claims_meanwhile(*args, **kwargs):
        move = ruled(*args, **kwargs)
        if not answers:  # ann's guards have run on the open item; bo claims it before she writes
            answers["bo"] = None
            answers["bo"] = service.Session(core, "bo").update(
                nid, context={"title": "t", "state": "working"})
        return move

    monkeypatch.setattr(service, "_ruled", bo_claims_meanwhile)
    ann = _claim(client, nid)
    assert answers["bo"]["context"]["holder"] == "bo"
    assert ann.status_code == 409, ann.text
    assert "'working'" in ann.text and "holder is bo" in ann.text
    assert _ctx(client, nid)["holder"] == "bo"


def test_a_claim_on_a_version_it_read_moves_the_state_and_stamps_its_holder(world):
    client, _, nid, _ = world
    assert _claim(client, nid).status_code == 200
    ctx = _ctx(client, nid)
    assert ctx["state"] == "working" and ctx["holder"] == "ann"


def test_a_failing_guard_refuses_with_its_reason_and_writes_nothing(world):
    client, _, nid, _ = world
    assert _claim(client, nid).status_code == 200
    r = client.put(f"/core/nodes/{nid}", json={"context": {"title": "t", "state": "done",
                                                            "resolution": "maybe"}})
    assert r.status_code == 409 and "resolution" in r.text
    assert _ctx(client, nid)["state"] == "working"
