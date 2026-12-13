"""The core's search reads its query in the search language: the web asks for a picker's choices
as `<text> type:<content types>`, and the filter keeps the nodes of those types rather than being
searched as the words type, application, vnd, agience, collection and json, whose matches would
fill the page ahead of the one collection the text names."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth

COLLECTION = "application/vnd.agience.collection+json"


@pytest.fixture
def client(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann",
                                                             principal_type="user", user_id="ann")
    with TestClient(app) as c:
        yield c
    core.store.close()


def _make(client, title, content_type="text/markdown", **extra):
    r = client.post("/core/nodes", json={"content_type": content_type,
                                         "context": {"title": title, **extra}})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _ids(client, q, **params):
    r = client.get("/core/search", params={"q": q, **params})
    assert r.status_code == 200, r.text
    return [h["id"] for h in r.json()["items"]]


def test_a_picker_s_query_finds_the_collection_its_text_names(client):
    board = _make(client, "Board", COLLECTION)
    # Notes whose titles hold the filter's words: read as words, they cover more of the query
    # than the collection does and fill the page.
    for i in range(25):
        _make(client, f"Agience collection json type application vnd note {i}")
    assert _ids(client, f"Board type:{COLLECTION}") == [board]


def test_a_type_filter_keeps_only_nodes_of_its_types(client):
    note = _make(client, "Garden plan")
    box = _make(client, "Garden plan", COLLECTION)
    assert _ids(client, f"garden type:{COLLECTION}") == [box]
    assert _ids(client, "garden type:text/markdown") == [note]
    assert sorted(_ids(client, f"garden type:{COLLECTION},text/markdown")) == sorted([note, box])
    assert _ids(client, f"garden !type:{COLLECTION}") == [note]


def test_a_tag_filter_keeps_only_nodes_carrying_the_tag(client):
    tagged = _make(client, "Field notes", tags=["outdoors"])
    _make(client, "Field notes", tags=["indoors"])
    assert _ids(client, "field tag:outdoors") == [tagged]


def test_a_filter_the_language_cannot_resolve_is_refused(client):
    _make(client, "Anything")
    r = client.get("/core/search", params={"q": "anything state:archived"})
    assert r.status_code == 400 and "state" in r.text


def test_words_alone_search_as_before(client):
    a = _make(client, "Quarterly plan")
    assert _ids(client, "plan") == [a]
    assert _ids(client, '="Quarterly plan"') == [a]


def test_a_picker_s_listing_finds_a_title_from_part_of_a_word(client):
    board = _make(client, "Board", COLLECTION)
    _make(client, "Notes", COLLECTION)
    _make(client, "Board notes")                       # not a collection
    def listed(named):
        r = client.get("/core/visible", params={"content_type": COLLECTION, "named": named})
        assert r.status_code == 200, r.text
        return [n["id"] for n in r.json()["items"]]
    assert listed("boar") == [board] and listed("B") == [board] and len(listed("  ")) == 2
    assert sorted(listed("")) == sorted(listed("o"))
