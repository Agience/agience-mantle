"""A node sits in more than one container on the core: a person files it in another (Create there,
Read on it), takes it out of one it was filed in (Evict there), and takes it out of the one it was
made in (Delete on it), where another holder becomes its home, resealed under that root, or, with
none, it goes to Trash. A container never holds one of its own containers, and the picker's
memberships call reads and changes all of this at once."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.attenuation import Mask
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.services.dependencies import AuthContext, get_auth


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


def _make(client, title, parent=None):
    r = client.post("/core/nodes", json={"context": {"title": title}, "content": f"body of {title}",
                                         "parent": parent})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _kids(client, node):
    return sorted(n["id"] for n in client.get(f"/core/nodes/{node}/children").json()["items"])


def test_a_node_filed_in_a_second_place_shows_in_both_and_unfiles_from_the_second(world):
    client, _, _ = world
    home, shelf = _make(client, "Home"), _make(client, "Shelf")
    plan = _make(client, "Plan", parent=home)
    assert client.post(f"/core/nodes/{shelf}/children", json={"node": plan}).status_code == 201
    assert _kids(client, home) == [plan] and _kids(client, shelf) == [plan]
    r = client.delete(f"/core/nodes/{shelf}/children/{plan}")
    assert r.status_code == 200 and r.json() == {"id": plan, "removed": True,
                                                 "container_id": shelf, "archived": False}
    assert _kids(client, shelf) == [] and _kids(client, home) == [plan]


def test_unfiling_from_where_it_was_made_moves_its_home_and_it_still_opens(world):
    client, _, core = world
    home, other = _make(client, "Home"), _make(client, "Other")
    plan = _make(client, "Plan", parent=home)
    inner = _make(client, "Inner", parent=plan)
    client.post(f"/core/nodes/{other}/children", json={"node": plan})
    assert client.delete(f"/core/nodes/{home}/children/{plan}").json()["archived"] is False
    assert core.store.node(plan).root_id == other == core.store.node(inner).root_id
    assert client.get(f"/core/nodes/{inner}").json()["content"] == "body of Inner"
    assert [e.src for e in core.store.parents(plan) if e.origin] == [other]


def test_unfiling_from_its_only_place_puts_it_in_trash(world):
    client, _, _ = world
    home = _make(client, "Home")
    plan = _make(client, "Plan", parent=home)
    r = client.delete(f"/core/nodes/{home}/children/{plan}")
    assert r.json()["archived"] is True and _kids(client, home) == []
    assert [n["id"] for n in client.get("/core/trash").json()["items"]] == [plan]


def test_a_container_never_holds_its_own_container_and_strangers_cannot_file(world):
    client, as_, core = world
    top = _make(client, "Top")
    mid = _make(client, "Mid", parent=top)
    assert client.post(f"/core/nodes/{mid}/children", json={"node": top}).status_code == 409
    assert client.post(f"/core/nodes/{mid}/children", json={"node": mid}).status_code == 409
    other = _make(client, "Other")
    core.store.put_grant(GrantRow("g-bob", "bob", top, Mask.of(["read"]).code, "active"))
    as_("bob")
    assert client.post(f"/core/nodes/{top}/children", json={"node": other}).status_code == 404
    assert client.delete(f"/core/nodes/{top}/children/{mid}").status_code == 404


def test_the_memberships_call_reads_and_changes_as_a_picker_asks(world):
    client, _, _ = world
    a, b, c = _make(client, "A"), _make(client, "B"), _make(client, "C")
    x, y = _make(client, "x", parent=a), _make(client, "y", parent=a)
    client.post(f"/core/nodes/{b}/children", json={"node": x})
    got = client.post("/core/memberships", json={"artifact_ids": [x, y]}).json()
    assert got["all"] == [a] and got["some"] == [b] and got["failed"] == []
    assert {i["id"]: sorted(i["container_ids"]) for i in got["items"]} == {
        x: sorted([a, b]), y: [a]}
    changed = client.post("/core/memberships",
                          json={"artifact_ids": [x, y], "held": [a, c], "cleared": [b]}).json()
    assert changed["all"] == sorted([a, c]) and changed["some"] == [] and not changed["failed"]
    assert _kids(client, b) == []
