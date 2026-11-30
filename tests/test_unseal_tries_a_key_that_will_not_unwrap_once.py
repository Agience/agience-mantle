"""`seal_titles --unseal` on a store whose keys were wrapped under another node's KEK, as the
release candidate's copy of production's store is: each collection key is tried once, and every
row under a key that will not unwrap is left sealed without being tried as each actor.

2026-11-29, on the release candidate: every row was tried as each holder and the platform, each
try failed on the same key, and the pass ran past its 30-minute limit.

Runs on a real store with real content encryption.
"""
from __future__ import annotations

import json
from collections import Counter

from fastapi.responses import Response
from starlette.requests import Request

from mantle.db import doc_boundary
from mantle.routers import artifacts_router as artifacts
from mantle.search.mantle import wiring
from mantle.search.mantle.custody import MasterKeyUnavailable
from mantle.search.mantle.oracle import LatticeMasterKeyStore, collection_key_id
from mantle.services import content_crypto
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext
from mantle.system import seal_titles

from .test_there_is_no_promotion_state import USER, real_node

import pytest


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


async def _shelf_of_notes(db, n):
    auth = AuthContext(principal_id=USER, principal_type="user", user_id=USER)
    req = Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts",
                   "query_string": b""})
    with acting_as(USER, principal_type="user"):
        shelf = ws.create_container(db, USER, content_type="application/vnd.agience.collection+json",
                                    name="Shelf").id
        ids = []
        for i in range(n):
            doc = await artifacts.create_artifact(
                request=req, response=Response(), auth=auth, store_db=db,
                body=artifacts.CreateArtifactRequest(
                    container_id=shelf, content="figures",
                    context=json.dumps({"title": f"Note {i}", "kind": "note"})))
            ids.append(doc["id"])
    return shelf, ids


class _AnotherNodesStore(LatticeMasterKeyStore):
    """The release candidate's copy of production's key store: each key is stored,
    wrapped under a KEK this node does not hold, so it will not unwrap."""

    def __init__(self):
        self.asked = Counter()

    def get(self, principal_id):
        self.asked[principal_id] += 1
        raise MasterKeyUnavailable(f"a wrapped master key exists for {principal_id!r} "
                                   "but could not be unwrapped")


async def test_a_key_that_will_not_unwrap_is_tried_once_and_its_rows_stay_sealed(db, monkeypatch):
    shelf, ids = await _shelf_of_notes(db, 3)
    before = {i: db.artifacts.get_artifact(i)["context"] for i in ids}
    assert all(doc_boundary.SEALED in json.loads(c) for c in before.values())

    root = doc_boundary.content_key_principal(db.artifacts.get_artifact(ids[0]))
    store = _AnotherNodesStore()
    monkeypatch.setattr(wiring._build_oracle(), "_store", store)
    tried = Counter()
    decrypt = content_crypto.decrypt_content

    def counted(*a, **k):
        tried["decrypt"] += 1
        return decrypt(*a, **k)
    monkeypatch.setattr(content_crypto, "decrypt_content", counted)

    counts = seal_titles.unseal_stored_titles(db)

    assert store.asked and set(store.asked.values()) == {1}, store.asked
    assert store.asked.keys() <= {root, collection_key_id(shelf)}, store.asked
    assert tried["decrypt"] == 0, "a row under that key was still tried as each actor"
    assert counts["left_sealed"] >= len(ids) and counts["denied"] == 0, counts
    assert {i: db.artifacts.get_artifact(i)["context"] for i in ids} == before, \
        "left sealed as stored, never emptied"
    for plane in ("rc", "home", "production"):
        monkeypatch.setenv("AGIENCE_PLANE", plane)
        assert seal_titles.exit_code(counts) == 0, plane


async def test_a_blob_its_key_does_not_open_is_tried_once_for_the_whole_key(db, monkeypatch):
    """A key that unwraps but does not authenticate the rows sealed under it (a key minted here in
    place of one this store never held) opens none of them for any actor: the first row under it is
    tried once, and the rest are left sealed untried."""
    from cryptography.exceptions import InvalidTag

    _, ids = await _shelf_of_notes(db, 4)
    before = {i: db.artifacts.get_artifact(i)["context"] for i in ids}
    tried = Counter()

    def does_not_authenticate(*a, **k):
        tried["decrypt"] += 1
        raise InvalidTag()
    monkeypatch.setattr(content_crypto, "decrypt_content", does_not_authenticate)

    counts = seal_titles.unseal_stored_titles(db)

    keys = {seal_titles._row_key(db.artifacts.get_artifact(i)) for i in ids}
    assert "" not in keys
    assert tried["decrypt"] <= len(keys) < len(ids), (tried, keys)
    assert counts["left_sealed"] >= len(ids) and counts["denied"] == 0, counts
    assert {i: db.artifacts.get_artifact(i)["context"] for i in ids} == before
    monkeypatch.setenv("AGIENCE_PLANE", "production")
    assert seal_titles.exit_code(counts) == 0


async def test_a_key_that_unwraps_goes_the_ordinary_way(db):
    _, ids = await _shelf_of_notes(db, 2)
    counts = seal_titles.unseal_stored_titles(db)
    assert counts["denied"] == 0 and counts["left_sealed"] == 0 and counts["unsealed"] >= len(ids)
    for i in ids:
        ctx = json.loads(db.artifacts.get_artifact(i)["context"])
        assert doc_boundary.SEALED not in ctx and ctx["title"].startswith("Note ")
