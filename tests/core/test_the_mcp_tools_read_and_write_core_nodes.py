"""The MCP tools a client pages, reads and writes with answer from core nodes in `/artifacts`'
shapes, as the credential's person held to its reach and actions, and no call touches the current
store. A versioned update naming a stale
version is a 412 carrying the current version; archiving is an update to `state: archived`."""
from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.db.constants import STATE_ARCHIVED
from mantle.main import app
from mantle.services.dependencies import AGENT_SCOPE, AuthContext, get_auth, get_store_db

NOTE = "application/vnd.example.note+json"


class _NoStore:
    def __getattr__(self, name):
        raise AssertionError(f"an MCP call on the core touched the current store ({name})")


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    ann = core.session("ann")
    board = ann.create(content_type="text/markdown", context={"title": "Board"})["id"]
    ticket = ann.create(content_type="text/markdown", context={"title": "T"}, parent=board)["id"]
    other = ann.create(content_type="text/markdown", context={"title": "O"})["id"]
    who = {}

    def key(actions):
        who["auth"] = (AuthContext(principal_id="ann", principal_type="user", user_id="ann")
                       if actions is None else
                       AuthContext(principal_id="ann", principal_type="user", user_id="ann",
                                   actor="agent-1", scope=AGENT_SCOPE, job_reach=(board,),
                                   reach_actions=frozenset(actions)))
    key({"read", "create", "update"})
    monkeypatch.setattr(core_router, "_core", core)
    app.dependency_overrides[get_auth] = lambda: who["auth"]
    app.dependency_overrides[get_store_db] = lambda: _NoStore()
    yield TestClient(app), key, core, {"board": board, "ticket": ticket, "other": other}
    core.store.close()


def _call(client, name, arguments):
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                  "params": {"name": name, "arguments": arguments}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "error" not in body, body
    return body["result"]


def test_a_key_writes_pages_reads_and_versions_notes_on_the_core(world):
    client, _, core, ids = world
    made = _call(client, "create_artifact", {"container_id": ids["ticket"], "content_type": NOTE,
                                             "context": json.dumps({"kind": "progress"}),
                                             "content": "first"})["structuredContent"]
    assert made["collection_id"] == ids["ticket"] and made["version"].startswith('"')
    page = _call(client, "get_children", {"artifact_id": ids["ticket"],
                                          "content_type": NOTE})["structuredContent"]
    assert [i["id"] for i in page["items"]] == [made["id"]] and page["has_more"] is False
    got = _call(client, "get_artifact", {"artifact_id": made["id"]})["structuredContent"]
    ctx = json.loads(got["context"])
    assert ctx.pop("writer")["via"] == "mcp", "the server names the MCP write (B-9221)"
    assert ctx == {"kind": "progress"} and got["content"] == "first"
    moved = _call(client, "update_artifact", {"artifact_id": made["id"], "if_match": got["version"],
                                              "content": "second"})["structuredContent"]
    assert moved["version"] != got["version"]
    stale = _call(client, "update_artifact", {"artifact_id": made["id"],
                                              "if_match": got["version"], "content": "third"})
    assert stale["isError"] is True and stale["content"][0]["text"].startswith("412")
    assert stale["structuredContent"]["current"]["content"] == "second"
    assert core.session("ann").read(made["id"])["content"] == "second"


def test_a_key_archives_and_restores_inside_its_reach_and_reads_the_archived_page(world):
    """A credential held to a reach archives what it may update there, as its person would, and reads
    a page by its state: a state filter on a read is not an archive."""
    client, key, core, ids = world
    made = _call(client, "create_artifact", {"container_id": ids["ticket"], "content_type": NOTE,
                                             "context": {}})["structuredContent"]
    done = _call(client, "update_artifact", {"artifact_id": made["id"], "state": STATE_ARCHIVED})
    assert done["structuredContent"]["state"] == STATE_ARCHIVED
    live = _call(client, "get_children", {"artifact_id": ids["ticket"]})["structuredContent"]
    gone = _call(client, "get_children", {"artifact_id": ids["ticket"],
                                          "state": STATE_ARCHIVED})["structuredContent"]
    assert made["id"] not in [i["id"] for i in live["items"]]
    assert [i["id"] for i in gone["items"]] == [made["id"]]
    back = _call(client, "update_artifact", {"artifact_id": made["id"], "state": "live"})
    assert back["structuredContent"]["state"] == "live"
    outside = _call(client, "update_artifact", {"artifact_id": ids["other"], "state": STATE_ARCHIVED})
    assert outside["isError"] is True and outside["content"][0]["text"].startswith("404")
    key({"read"})
    page = _call(client, "get_children", {"artifact_id": ids["ticket"], "state": STATE_ARCHIVED})
    assert page["structuredContent"]["items"] == []
    refused = _call(client, "update_artifact", {"artifact_id": made["id"], "state": STATE_ARCHIVED})
    assert refused["isError"] is True and refused["content"][0]["text"].startswith("404")
    assert core.session("ann").read(ids["other"])["state"] == "live"


def test_a_key_is_held_to_its_reach_and_actions(world):
    client, key, _, ids = world
    inside = _call(client, "get_artifact", {"artifact_id": ids["ticket"]})
    assert inside["structuredContent"]["name"] == "T"
    outside = _call(client, "get_artifact", {"artifact_id": ids["other"]})
    assert outside["isError"] is True and outside["content"][0]["text"].startswith("404")
    key({"read"})
    refused = _call(client, "create_artifact", {"container_id": ids["ticket"],
                                                "content_type": NOTE, "context": {}})
    assert refused["isError"] is True and refused["content"][0]["text"].startswith("404")


def test_pages_follow_the_cursor_and_skip_the_offset(world):
    client, _, _, ids = world
    made = [_call(client, "create_artifact", {"container_id": ids["ticket"], "content_type": NOTE,
                                              "context": {"n": n}})["structuredContent"]["id"]
            for n in range(5)]
    first = _call(client, "get_children", {"artifact_id": ids["ticket"], "limit": 2})
    first = first["structuredContent"]
    assert first["has_more"] is True and len(first["items"]) == 2
    rest = _call(client, "get_children", {"artifact_id": ids["ticket"], "limit": 10,
                                          "cursor": first["next_cursor"]})["structuredContent"]
    assert sorted([i["id"] for i in first["items"] + rest["items"]]) == sorted(made)
    skipped = _call(client, "get_children", {"artifact_id": ids["ticket"], "limit": 10,
                                             "offset": 3})["structuredContent"]
    assert len(skipped["items"]) == 2


def _grant_key(resource, actions):
    """A grant key (``agk_``) as the current store resolves it: issued by ann, its grants."""
    from mantle.attenuation import ACTIONS
    from mantle.entities.grant import Grant
    root = Grant(id="k-1", resource_id=resource, grantee_type=Grant.GRANTEE_GRANT_KEY,
                 grantee_id="hash", granted_by="ann", **{f"can_{a}": a in actions for a in ACTIONS})
    return AuthContext(principal_id=root.id, principal_type="grant_key", user_id=None,
                       grants=[root], grant_key_id=root.id, bearer_grant=root)


def test_a_grant_key_acts_for_its_issuer_held_to_its_grants_in_every_tool(world):
    client, key, core, ids = world
    key(None)
    app.dependency_overrides[get_auth] = lambda: _grant_key(
        ids["board"], {"read", "create", "update", "delete"})
    assert _call(client, "get_artifact", {"artifact_id": ids["ticket"]})[
        "structuredContent"]["name"] == "T"
    outside = _call(client, "get_artifact", {"artifact_id": ids["other"]})
    assert outside["isError"] is True and outside["content"][0]["text"].startswith("404")
    made = _call(client, "create_artifact", {"container_id": ids["ticket"], "content_type": NOTE,
                                             "context": {}, "content": "a"})["structuredContent"]
    page = _call(client, "get_children", {"artifact_id": ids["ticket"]})["structuredContent"]
    assert [i["id"] for i in page["items"]] == [made["id"]]
    _call(client, "update_artifact", {"artifact_id": made["id"], "content": "b"})
    assert core.session("ann").read(made["id"])["content"] == "b"
    _call(client, "update_artifact", {"artifact_id": made["id"], "state": STATE_ARCHIVED})
    gone = _call(client, "get_children", {"artifact_id": ids["ticket"],
                                          "state": STATE_ARCHIVED})["structuredContent"]
    assert [i["id"] for i in gone["items"]] == [made["id"]]
    _call(client, "delete_artifact", {"artifact_id": ids["ticket"]})
    app.dependency_overrides[get_auth] = lambda: _grant_key(ids["board"], {"read"})
    refused = _call(client, "create_artifact", {"container_id": ids["board"],
                                                "content_type": NOTE, "context": {}})
    assert refused["isError"] is True and refused["content"][0]["text"].startswith("404")
    assert _call(client, "get_children", {"artifact_id": ids["board"]})[
        "structuredContent"]["items"] == []


def test_what_a_client_writes_it_finds_lists_and_unlinks_on_the_core(world):
    client, key, _, ids = world
    key(None)                                     # list and recall answer the person's whole reach
    made = _call(client, "create_artifact", {"container_id": ids["board"], "content_type": NOTE,
                                             "context": {"title": "Quasar lantern"}})["structuredContent"]
    found = _call(client, "search", {"query": "quasar"})["structuredContent"]
    assert [r["id"] for r in found["results"]] == [made["id"]]
    assert found["results"][0]["title"] == "Quasar lantern"
    listed = _call(client, "list_artifacts", {"content_type": NOTE})["structuredContent"]
    assert [i["id"] for i in listed["items"]] == [made["id"]]
    _call(client, "create_artifact", {"container_id": made["id"], "source_artifact_id": ids["ticket"],
                                      "relationship": "numbered_by"})
    links = _call(client, "list_links", {"artifact_id": made["id"], "direction": "out"})
    assert [(i["id"], i["relationship"]) for i in links["structuredContent"]["items"]] == [
        (ids["ticket"], "numbered_by")]
    gone = _call(client, "remove_links", {"artifact_id": made["id"], "relationship": "numbered_by"})
    assert gone["structuredContent"]["removed"] == 1
    assert _call(client, "list_links", {"artifact_id": made["id"]})["structuredContent"]["items"] == []
    _call(client, "create_artifact", {"container_id": ids["other"], "source_artifact_id": made["id"]})
    held = _call(client, "get_children", {"artifact_id": ids["other"]})["structuredContent"]
    assert [i["id"] for i in held["items"]] == [made["id"]]


def test_an_oauth_client_acts_as_its_person_and_reaches_no_further(world):
    client, _, core, ids = world
    bob = core.session("bob").create(content_type="text/markdown", context={"title": "Bob's"})["id"]
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id="ann", principal_type="mcp_client", user_id="ann", actor="client-1")
    assert _call(client, "get_artifact", {"artifact_id": ids["ticket"]})["structuredContent"]["name"] == "T"
    made = _call(client, "create_artifact", {"container_id": ids["board"], "content_type": NOTE,
                                             "context": {"title": "From the client"}})["structuredContent"]
    assert core.session("ann").read(made["id"])["context"]["title"] == "From the client"
    hidden = _call(client, "get_artifact", {"artifact_id": bob})
    assert hidden["isError"] is True and hidden["content"][0]["text"].startswith("404")


def test_a_create_naming_an_identity_again_writes_the_one_artifact_it_made(world):
    client, _, core, ids = world
    args = {"container_id": ids["ticket"], "content_type": NOTE, "identity": "file:README.md",
            "context": {"title": "Readme"}, "content": "first"}
    first = _call(client, "create_artifact", args)["structuredContent"]
    again = _call(client, "create_artifact", {**args, "content": "second"})["structuredContent"]
    assert again["id"] == first["id"]
    page = _call(client, "get_children", {"artifact_id": ids["ticket"]})["structuredContent"]
    assert [i["id"] for i in page["items"]] == [first["id"]]
    assert core.session("ann").read(first["id"])["content"] == "second"


def test_a_key_appends_to_a_note_and_finalises_it_on_the_core(world):
    client, _, core, ids = world
    for text in ("opening remarks", "closing remarks"):
        added = _call(client, "append_to_artifact", {"artifact_id": ids["ticket"], "text": text})
        assert added.get("isError") is not True, added
    done = _call(client, "append_to_artifact", {"artifact_id": ids["ticket"],
                                                "finalise": True})["structuredContent"]
    assert (done["stream"]["state"], done["stream"]["segments"]) == ("final", 2)
    assert core.session("ann").read(ids["ticket"])["content"] == "opening remarks\nclosing remarks"
    late = _call(client, "append_to_artifact", {"artifact_id": ids["ticket"], "text": "late"})
    assert late["isError"] is True and late["content"][0]["text"].startswith("409")
    outside = _call(client, "append_to_artifact", {"artifact_id": ids["other"], "text": "x"})
    assert outside["isError"] is True, "a key appends only within its reach"


def test_a_key_appends_a_second_of_transcript_as_one_call(world):
    client, _, core, ids = world
    added = _call(client, "append_to_artifact",
                  {"artifact_id": ids["ticket"], "chunks": ["first line", "second line", "third"]})
    assert added.get("isError") is not True, added
    assert added["structuredContent"]["added"] == 3
    assert core.session("ann").read(ids["ticket"])["content"] == "first line\nsecond line\nthird"
