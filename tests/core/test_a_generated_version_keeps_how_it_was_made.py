"""A version an agent writes keeps how it was made (Pharos architecture §22.1): the model, tokens,
wall time, effort and acting agent its writer states as `generation`, over MCP and the API. They
are kept in the version's signed record and returned on its read; a later version carries only
its own write's, and the earlier version still answers with what it was written with. A field the
section does not name, or one of the wrong type, is refused and nothing is written.
"""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.main import app
from mantle.services.dependencies import AuthContext, get_auth, get_store_db

MADE = {"model": "claude-opus-5-5", "tokens_in": 1200, "tokens_out": 340,
        "tokens_cache_read": 900, "tokens_cache_write": 0, "wall_ms": 5400, "effort": "high",
        "agent": "agience-dev-2"}


class _NoStore:
    def __getattr__(self, name):
        raise AssertionError(f"a core write touched the current store ({name})")


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    desk = core.session("ann").create(content_type="text/markdown", context={"title": "Desk"})["id"]
    monkeypatch.setattr(core_router, "_core", core)
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id="ann", principal_type="user", user_id="ann")
    app.dependency_overrides[get_store_db] = lambda: _NoStore()
    yield TestClient(app), core, desk
    app.dependency_overrides.pop(get_auth, None)
    app.dependency_overrides.pop(get_store_db, None)
    core.store.close()


def _call(client, name, arguments):
    """The tool's result; a refused call (a JSON-RPC error) as a result that is an error."""
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                  "params": {"name": name, "arguments": arguments}})
    assert r.status_code == 200, r.text
    body = r.json()
    if "error" in body:
        return {"isError": True, "error": body["error"]}
    return body["result"]


def test_an_mcp_write_keeps_its_generation_on_that_version_only(world):
    client, core, desk = world
    made = _call(client, "create_artifact", {"container_id": desk, "content": "a draft",
                                             "generation": MADE})
    assert made.get("isError") is not True, made
    first = made["structuredContent"]
    assert first["generation"] == MADE

    got = _call(client, "get_artifact", {"artifact_id": first["id"]})["structuredContent"]
    assert got["generation"] == MADE

    edited = _call(client, "update_artifact", {"artifact_id": first["id"], "content": "by hand"})
    assert "generation" not in edited["structuredContent"]
    again = _call(client, "update_artifact", {"artifact_id": first["id"],
                                              "generation": {"model": "m2", "wall_ms": 10}})
    assert again["structuredContent"]["generation"] == {"model": "m2", "wall_ms": 10}

    ann = core.session("ann")
    was = ann.version(first["id"], first["version"].strip('"'))
    assert was["generation"] == MADE and was["content"] == "a draft"


def test_an_api_write_keeps_its_generation_and_a_read_returns_it(world):
    client, core, desk = world
    r = client.post("/core/nodes", json={"context": {"title": "Note"}, "content": "x",
                                         "parent": desk, "generation": MADE})
    assert r.status_code == 201, r.text
    node = r.json()
    assert node["generation"] == MADE
    assert client.get("/core/nodes/%s" % node["id"]).json()["generation"] == MADE

    r = client.put("/core/nodes/%s" % node["id"],
                   json={"content": "y", "generation": {"tokens_out": 7}})
    assert r.status_code == 200, r.text
    assert r.json()["generation"] == {"tokens_out": 7}
    assert core.session("ann").read(node["id"])["generation"] == {"tokens_out": 7}


@pytest.mark.parametrize("bad", [{"tokens_in": -1}, {"tokens_out": "many"}, {"prompt": "secret"}])
def test_a_generation_with_an_unknown_or_ill_typed_field_is_refused(world, bad):
    client, core, desk = world
    before = core.store.children(desk, after="", limit=100)
    r = client.post("/core/nodes", json={"content": "x", "parent": desk, "generation": bad})
    assert r.status_code == 422, r.text
    refused = _call(client, "create_artifact", {"container_id": desk, "content": "x",
                                                "generation": bad})
    assert refused["isError"] is True
    assert core.store.children(desk, after="", limit=100) == before


def test_a_session_refuses_a_generation_that_is_not_an_object(world):
    _, core, desk = world
    with pytest.raises(ValueError):
        core.session("ann").create(content_type="text/markdown", context={}, parent=desk,
                                   generation="claude")
