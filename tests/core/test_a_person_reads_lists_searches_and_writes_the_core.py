"""A signed-in person reads, lists, searches and writes the core over /core: what they made is
theirs, what is inside it is theirs through the container, and anything else answers 404 like a
node that does not exist."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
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

    def as_(user, kind="user"):
        who["auth"] = AuthContext(principal_id=user, principal_type=kind,
                                  user_id=user if kind == "user" else None)
    with TestClient(app) as client:
        yield client, as_, core
    core.store.close()


def _make(client, title, parent=None, **extra):
    r = client.post("/core/nodes", json={"context": {"title": title, **extra},
                                         "content": f"body of {title}", "parent": parent})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_what_a_person_makes_they_read_and_the_body_is_sealed(world):
    client, _, core = world
    nid = _make(client, "Quarterly plan")
    got = client.get(f"/core/nodes/{nid}").json()
    assert got["context"]["title"] == "Quarterly plan" and got["content"] == "body of Quarterly plan"
    raw = core.store.node(nid).sealed
    assert b"Quarterly" not in raw and b"body of" not in raw


def test_a_member_is_reached_through_its_container_and_paged_by_keyset(world):
    client, _, core = world
    box = _make(client, "Box")
    members = [_make(client, f"item {i}", parent=box) for i in range(5)]     # listed as made
    first = client.get(f"/core/nodes/{box}/children", params={"limit": 3}).json()
    assert [m["id"] for m in first["items"]] == members[:3] and first["next"]
    rest = client.get(f"/core/nodes/{box}/children",
                      params={"after": first["next"], "limit": 3}).json()
    assert [m["id"] for m in rest["items"]] == members[3:] and rest["next"] is None
    assert first["items"][0]["content"].startswith("body of item")   # opened from the list as it is
    assert not core.store.grants_of_on("ann", members)      # no grant of their own



def test_every_answer_names_the_actions_the_person_holds_so_a_workspace_offers_new(world):
    client, as_, core = world
    ws = _make(client, "Board")
    item = _make(client, "Plan", parent=ws)
    full = sorted(core.session("ann").reach.held_on(ws))
    assert "create" in full
    roots = client.get("/core/roots").json()["items"]
    assert [r["allowed_actions"] for r in roots] == [full]
    kids = client.get(f"/core/nodes/{ws}/children").json()["items"]
    assert kids[0]["id"] == item and "update" in kids[0]["allowed_actions"]
    hits = client.get("/core/search", params={"q": "plan"}).json()["items"]
    assert hits and all("allowed_actions" in h for h in hits)
    assert "allowed_actions" in client.put(f"/core/nodes/{item}", json={"content": "x"}).json()

def test_another_person_gets_404_for_a_node_like_one_that_does_not_exist(world):
    client, as_, _ = world
    box = _make(client, "Private box")
    inner = _make(client, "Private item", parent=box)
    as_("bob")
    for path in (f"/core/nodes/{box}", f"/core/nodes/{inner}", f"/core/nodes/{box}/children",
                 "/core/nodes/no-such-node"):
        assert client.get(path).status_code == 404
    assert client.put(f"/core/nodes/{inner}", json={"content": "x"}).status_code == 404
    r = client.post("/core/nodes", json={"context": {"title": "sneak"}, "parent": box})
    assert r.status_code == 404
    assert client.get("/core/search", params={"q": "private"}).json() == {"items": []}


def test_search_finds_titles_tags_and_body_words_within_reach(world):
    client, as_, _ = world
    a = _make(client, "Garden plan", tags=["outdoors"])
    b = _make(client, "Shopping list")
    hits = client.get("/core/search", params={"q": "plans outdoors"}).json()["items"]
    assert [h["id"] for h in hits] == [a] and hits[0]["covers"] == 2
    assert {h["id"] for h in client.get("/core/search", params={"q": "body"}).json()["items"]} \
        == {a, b}
    as_("bob")
    assert client.get("/core/search", params={"q": "garden"}).json() == {"items": []}


def test_an_update_reseals_and_reindexes(world):
    client, _, _ = world
    nid = _make(client, "Draft")
    r = client.put(f"/core/nodes/{nid}", json={"context": {"title": "Final"}})
    assert r.status_code == 200 and r.json()["content"] == "body of Draft"
    assert client.put(f"/core/nodes/{nid}", json={"content": "rewritten"}).status_code == 200
    assert client.get("/core/search", params={"q": "draft"}).json() == {"items": []}
    assert [h["id"] for h in client.get("/core/search", params={"q": "final"}).json()["items"]] \
        == [nid]


def test_a_person_lists_their_roots_by_type_and_reads_what_they_may_do(world):
    client, as_, _ = world
    space = client.post("/core/nodes", json={"content_type": "workspace",
                                             "context": {"title": "Home"}}).json()["id"]
    _make(client, "Loose note")
    _make(client, "Inside", parent=space)
    roots = client.get("/core/roots", params={"content_type": "workspace"}).json()["items"]
    assert [r["id"] for r in roots] == [space]
    assert len(client.get("/core/roots").json()["items"]) == 2
    assert "update" in client.get(f"/core/nodes/{space}").json()["allowed_actions"]
    as_("bob")
    assert client.get("/core/roots").json() == {"items": []}


def test_only_a_person_is_served(world):
    client, as_, _ = world
    as_("key-1", kind="grant_key")
    assert client.get("/core/search", params={"q": "x"}).status_code == 403


def test_a_failed_write_leaves_nothing_behind(world, monkeypatch):
    client, _, core = world
    box = _make(client, "Box")

    def boom(*a, **k):
        raise RuntimeError("index down")
    monkeypatch.setattr(core.index, "put", boom)
    with pytest.raises(RuntimeError):
        client.post("/core/nodes", json={"context": {"title": "lost"}, "parent": box})
    assert core.store.children(box) == []


def test_an_update_naming_a_version_the_node_no_longer_holds_writes_nothing(tmp_path):
    import os as _os

    from mantle.core.service import Core as _Core, Stale
    from mantle.core.store import Store as _Store
    secret = _os.urandom(32)
    core = _Core(_Store(str(tmp_path / "v.db")), lambda: secret)
    s = core.session("ann")
    made = s.create(content_type="text/markdown", context={"title": "Counter", "n": 1})
    first = s.update(made["id"], context={"title": "Counter", "n": 2}, if_match=made["version"])
    assert first["version"] != made["version"]
    with pytest.raises(Stale) as stale:
        s.update(made["id"], context={"title": "Counter", "n": 3}, if_match=made["version"])
    assert stale.value.current == first["version"]
    assert s.read(made["id"])["context"]["n"] == 2
    core.store.close()


def test_a_container_lists_its_archived_members_apart_from_its_live_ones_and_trash(world):
    client, _, _ = world
    box = _make(client, "Box")
    kept, binned = _make(client, "kept", parent=box), _make(client, "binned", parent=box)
    shelved = _make(client, "shelved", parent=box)
    assert client.delete(f"/core/nodes/{box}/children/{binned}").json()["archived"] is True
    assert client.post(f"/core/nodes/{shelved}/archive").json()["state"] == "archived"
    live = client.get(f"/core/nodes/{box}/children").json()["items"]
    gone = client.get(f"/core/nodes/{box}/children", params={"state": "archived"}).json()["items"]
    assert [m["id"] for m in live] == [kept]
    assert [m["id"] for m in gone] == [shelved] and gone[0]["state"] == "archived"
    assert [m["id"] for m in client.get("/core/trash").json()["items"]] == [binned]
    assert client.get(f"/core/nodes/{box}/children", params={"state": "gone"}).status_code == 422


def test_a_client_write_never_sets_a_key_the_store_owns(world):
    client, _, core = world
    keys = client.get("/core/store-keys").json()["keys"]
    assert "uri" in keys and "access" in keys and "title" not in keys
    made = client.post("/core/nodes", json={"context": {"title": "Report", "uri": "https://elsewhere",
                                                        "access": "public"}}).json()
    assert made["context"] == {"title": "Report"}
    nid = made["id"]
    s = core.session("ann")                       # the store's own writer records one
    node = core.store.node(nid)
    opened = s.seal.open(node.root_id, nid, node.sealed)
    opened["context"]["content_sha256"] = "abc"
    from mantle.core.store import Node
    core.store.put_node(Node(nid, node.root_id, node.content_type, node.created_at, node.updated_at,
                             s.seal.seal(node.root_id, nid, opened), node.content_ref))
    got = client.put(f"/core/nodes/{nid}", json={"context": {"title": "Report 2",
                                                            "content_sha256": "forged"}}).json()
    assert got["context"] == {"title": "Report 2", "content_sha256": "abc"}
