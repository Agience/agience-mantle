"""A field the core sets over a named link (`services.on_create`'s ``from_edge``): the container a
node is made in, or one above it, names a node, and the create does there what that node's type
declares, in the create's transaction. ``number`` takes the next number and key, ``add`` adds an
amount up to a limit and refuses past it, and ``create`` makes a part in the place its spec names
and links it from the new node. Named links are made, listed and removed over /core, need Update
on the node linked from and Read on the node linked to, and conduct nothing."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.attenuation import Mask
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.services import type_offers
from mantle.services.dependencies import AuthContext, get_auth

ITEM = "application/vnd.example.backlog-item+json"
NUMBERS = "application/vnd.example.number-provider+json"
SPEND = "application/vnd.example.spend+json"
BUDGET = "application/vnd.example.budget+json"
ASK = "application/vnd.example.release-request+json"
MAKER = "application/vnd.example.initializer+json"
PART = "application/vnd.example.part+json"


@pytest.fixture
def world(tmp_path):
    type_offers.set_definitions({
        ITEM: {"content_type": ITEM, "fields": {
            "number": {"on_create": {"from_edge": "numbered_by", "key": "key"}}}},
        NUMBERS: {"content_type": NUMBERS, "on_create": {"does": "number"}},
        SPEND: {"content_type": SPEND, "fields": {"budget": {"on_create": {
            "from_edge": "charged_to", "amount": "amount", "to": "spent", "limit": "limit"}}}},
        BUDGET: {"content_type": BUDGET, "on_create": {"does": "add"}},
        ASK: {"content_type": ASK, "fields": {"part": {"on_create": {"from_edge": "initialized_by"}}}},
        MAKER: {"content_type": MAKER, "on_create": {"does": "create"}},
        PART: {"content_type": PART},
    })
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
    type_offers.set_definitions({})


def _post(client, content_type, context, parent=None):
    return client.post("/core/nodes", json={"content_type": content_type, "context": context,
                                            "parent": parent})


def _make(client, content_type, context, parent=None):
    r = _post(client, content_type, context, parent)
    assert r.status_code == 201, r.text
    return r.json()


def _link(client, src, label, dst):
    r = client.post(f"/core/nodes/{src}/links", json={"relationship": label, "target": dst})
    assert r.status_code == 201, r.text


def test_a_numbered_container_numbers_each_item_made_in_it_or_below_it(world):
    client, _, core = world
    ws = _make(client, "text/markdown", {"title": "Board"})["id"]
    counter = _make(client, NUMBERS, {"prefix": "B", "width": 3, "last": 0}, parent=ws)["id"]
    _link(client, ws, "numbered_by", counter)
    first = _make(client, ITEM, {"title": "one", "number": 99}, parent=ws)
    shelf = _make(client, "text/markdown", {"title": "shelf"}, parent=ws)["id"]
    second = _make(client, ITEM, {"title": "two"}, parent=shelf)
    assert (first["context"]["number"], first["context"]["key"]) == (1, "B-001")
    assert (second["context"]["number"], second["context"]["key"]) == (2, "B-002")
    assert client.get(f"/core/nodes/{counter}").json()["context"]["last"] == 2


def test_an_add_is_held_to_its_limit_and_a_refused_one_writes_nothing(world):
    client, _, core = world
    ws = _make(client, "text/markdown", {"title": "Team"})["id"]
    budget = _make(client, BUDGET, {"limit": 10, "spent": 0}, parent=ws)["id"]
    _link(client, ws, "charged_to", budget)
    spend = _make(client, SPEND, {"title": "lunch", "amount": 4}, parent=ws)
    assert spend["context"]["budget"] == budget
    r = _post(client, SPEND, {"title": "dinner", "amount": 7}, parent=ws)
    assert r.status_code == 409
    assert client.get(f"/core/nodes/{budget}").json()["context"]["spent"] == 4
    kids = client.get(f"/core/nodes/{ws}/children").json()["items"]
    assert sorted(k["context"]["title"] for k in kids if k["content_type"] == SPEND) == ["lunch"]


def test_a_create_makes_its_part_where_the_spec_says_and_links_it(world):
    client, _, core = world
    ws = _make(client, "text/markdown", {"title": "Releases"})["id"]
    home = _make(client, "text/markdown", {"title": "Parts"})["id"]
    maker = _make(client, MAKER, {"creates": PART, "in": home, "link": "part_of",
                                  "fields": {"title": "a part"}, "conducts": ["read"]},
                  parent=ws)["id"]
    _link(client, ws, "initialized_by", maker)
    ask = _make(client, ASK, {"title": "ship it"}, parent=ws)
    part = ask["context"]["part"]
    assert client.get(f"/core/nodes/{part}").json()["context"]["title"] == "a part"
    assert [n["id"] for n in client.get(f"/core/nodes/{home}/children").json()["items"]] == [part]
    out = client.get(f"/core/nodes/{ask['id']}/links", params={"direction": "out"}).json()
    assert [(n["relationship"], n["id"]) for n in out["items"]] == [("part_of", part)]
    edge = [e for e in core.store.parents(part) if e.src == ask["id"]]
    assert edge and edge[0].propagate == Mask.of(["read"]).code and not edge[0].origin


def test_links_are_made_listed_and_removed_by_one_who_may_and_conduct_nothing(world):
    client, as_, core = world
    a = _make(client, "text/markdown", {"title": "a"})["id"]
    b = _make(client, "text/markdown", {"title": "b"})["id"]
    _link(client, a, "see_also", b)
    both = client.get(f"/core/nodes/{b}/links").json()["items"]
    assert [(n["relationship"], n["direction"], n["id"]) for n in both] == [("see_also", "in", a)]
    assert client.post(f"/core/nodes/{a}/links",
                       json={"relationship": "bad name", "target": b}).status_code == 422

    core.store.put_grant(GrantRow("g-bob", "bob", a, Mask.of(["read", "update"]).code, "active"))
    as_("bob")
    assert client.get(f"/core/nodes/{b}").status_code == 404           # the link conducts nothing
    assert client.get(f"/core/nodes/{a}/links").json()["items"] == []  # nor shows what bob can't
    assert client.post(f"/core/nodes/{a}/links",
                       json={"relationship": "x", "target": b}).status_code == 404
    as_("ann")
    r = client.delete(f"/core/nodes/{a}/links/see_also")
    assert r.status_code == 200 and r.json()["removed"] == 1
    assert client.get(f"/core/nodes/{a}/links").json()["items"] == []
