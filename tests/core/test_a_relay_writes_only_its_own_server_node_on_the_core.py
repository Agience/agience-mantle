"""A person's desktop relay writes their relay server node on the core, and nothing else.

Crystal registers a relay (`crystal/relay_registry.py`) on the delegation Origin narrowed to the
relay (scope `relay:host`): it finds the node among the person's roots of the mcp-server type,
makes it once, and reads and writes its online flag. Each of those reaches the core
(`RELAY_SERVER_ROUTES`), and `relay_core_allowed` holds each to that one node (B-7057).
"""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import dependencies as D

RELAY = D.RELAY_CONTENT_TYPE
MINE = {"identity": "relay:ann", "title": "Desktop relay",
        "mcp_server": {"kind": "relay", "online": True}}


def _relay():
    return D.AuthContext(principal_id="ann", principal_type="user", user_id="ann",
                         actor="agience-server-crystal", delegation_aud="mantle", narrowed=True,
                         scope="relay:host")


def _person():
    return D.AuthContext(principal_id="ann", principal_type="user", user_id="ann")


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    who = {"auth": _relay}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[D.get_auth] = lambda: who["auth"]()
    with TestClient(app) as client:
        yield client, who
    core.store.close()


@pytest.mark.parametrize("method,path", [
    ("GET", "/core/roots"), ("POST", "/core/nodes"), ("GET", "/core/nodes/n-1"),
    ("PUT", "/core/nodes/n-1")])
def test_the_relay_reaches_the_core_routes_it_registers_through(method, path):
    D.enforce_narrowed_bounds(_relay(), Request({"type": "http", "method": method, "headers": [],
                                                 "path": path, "query_string": b""}))


@pytest.mark.parametrize("method,path", [
    ("GET", "/core/visible"), ("DELETE", "/core/nodes/n-1"), ("POST", "/core/nodes/n-1/links"),
    ("POST", "/core/nodes/n-1/children")])
def test_the_relay_reaches_no_other_core_route(method, path):
    with pytest.raises(HTTPException):
        D.enforce_narrowed_bounds(_relay(), Request({"type": "http", "method": method,
                                                     "headers": [], "path": path,
                                                     "query_string": b""}))


def test_the_relay_finds_makes_reads_and_marks_its_own_node(world):
    client, _ = world
    assert client.get("/core/roots", params={"content_type": RELAY}).json()["items"] == []
    made = client.post("/core/nodes", json={"content_type": RELAY, "context": MINE})
    assert made.status_code == 201, made.text
    nid = made.json()["id"]
    assert [n["id"] for n in client.get("/core/roots",
                                        params={"content_type": RELAY}).json()["items"]] == [nid]
    node = client.get(f"/core/nodes/{nid}").json()
    off = {**node["context"], "mcp_server": {"kind": "relay", "online": False}}
    put = client.put(f"/core/nodes/{nid}", json={"context": off})
    assert put.status_code == 200, put.text
    assert put.json()["context"]["mcp_server"]["online"] is False


@pytest.mark.parametrize("body", [
    {"content_type": "text/markdown", "context": MINE},
    {"content_type": RELAY, "context": {**MINE, "identity": "relay:bob"}},
    {"content_type": RELAY, "context": {**MINE, "note": "more"}},
    {"content_type": RELAY, "context": {**MINE, "mcp_server": {"kind": "http", "url": "x"}}},
    {"content_type": RELAY, "context": MINE, "content": "body"},
    {"content_type": RELAY, "context": MINE, "parent": "n-1"},
])
def test_the_relay_makes_nothing_but_its_own_node(world, body):
    client, _ = world
    assert client.post("/core/nodes", json=body).status_code == 403


def test_the_relay_lists_no_roots_but_its_own_type(world):
    client, _ = world
    assert client.get("/core/roots").status_code == 403
    assert client.get("/core/roots", params={"content_type": "text/markdown"}).status_code == 403


def test_the_relay_reads_and_writes_no_other_node(world):
    client, who = world
    who["auth"] = _person
    note = client.post("/core/nodes", json={"content_type": "text/markdown",
                                            "context": {"title": "mine"}}).json()["id"]
    who["auth"] = _relay
    assert client.get(f"/core/nodes/{note}").status_code == 403
    assert client.put(f"/core/nodes/{note}", json={"context": MINE}).status_code == 403
    nid = client.post("/core/nodes", json={"content_type": RELAY, "context": MINE}).json()["id"]
    wider = client.put(f"/core/nodes/{nid}", json={"context": {**MINE, "note": "more"}})
    assert wider.status_code == 403
