"""A page's allowed actions read each document and each edge set once, and decide the same.

`allowed_actions` asks `check_access` once per action, and a page asks it of every member. Without a
shared read memo, each of those walks read the member's document and the container's inbound edges
again: nine reads of each per member, for rows that cannot change within one request. The memo holds
those rows, never a verdict, so every action is still decided by its own walk.
"""
from __future__ import annotations

import pytest

from mantle.db import lattice_api
from mantle.db.edge import LatticeGraphStore
from mantle.db import backend
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as ar
from mantle.services.dependencies import AuthContext, allowed_actions

pytestmark = pytest.mark.usefixtures("content_keys")

AUTH = AuthContext(principal_id="u-1", principal_type="user", user_id="u-1")
N = 6


def _board(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "board.db"), origin="node-a")
    lattice_api.create_artifact(db, Artifact(id="board", root_id="board", collection_id="",
                                             name="board", content="", created_by="u-1",
                                             modified_by="u-1"))
    for i in range(N):
        aid = "t-%d" % i
        lattice_api.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id="board",
                                                 name=aid, content="x", created_by="u-1",
                                                 modified_by="u-1"))
        lattice_api.add_artifact_to_collection(db, "board", aid)
    lattice_api.create_grant(db, Grant(id="g1", resource_id="board", grantee_type="user",
                                       grantee_id="u-1", granted_by="admin", can_read=True,
                                       can_update=True, effect="allow", state="active"))
    return db


def _counting(monkeypatch):
    """Each id a read asks for, alone or in a batch: a page may read a row in either way, once."""
    seen = {"edges": [], "docs": []}
    real_edges, real_edges_many = LatticeGraphStore.edges_of, LatticeGraphStore.edges_of_many
    real_doc, real_docs = backend.get_raw_artifact, backend.get_raw_artifacts

    def edges_of(self, node, *a, **kw):
        seen["edges"].append(node)
        return real_edges(self, node, *a, **kw)

    def edges_of_many(self, nodes, *a, **kw):
        nodes = list(nodes)
        seen["edges"].extend(nodes)
        return real_edges_many(self, nodes, *a, **kw)

    def get_raw_artifact(db, aid, *a, **kw):
        seen["docs"].append(aid)
        return real_doc(db, aid, *a, **kw)

    def get_raw_artifacts(db, aids, *a, **kw):
        aids = list(aids)
        seen["docs"].extend(aids)
        return real_docs(db, aids, *a, **kw)

    monkeypatch.setattr(LatticeGraphStore, "edges_of", edges_of)
    monkeypatch.setattr(LatticeGraphStore, "edges_of_many", edges_of_many)
    monkeypatch.setattr(backend, "get_raw_artifact", get_raw_artifact)
    monkeypatch.setattr(backend, "get_raw_artifacts", get_raw_artifacts)
    return seen


def test_the_page_reads_each_document_and_edge_set_once(tmp_path, monkeypatch):
    db = _board(tmp_path)
    docs = [{"id": "t-%d" % i} for i in range(N)]
    seen = _counting(monkeypatch)
    ar._attach_allowed_actions(db, AUTH, docs)
    for i in range(N):
        assert seen["docs"].count("t-%d" % i) == 1, seen["docs"]
        assert seen["edges"].count("t-%d" % i) == 1, seen["edges"]
    assert seen["edges"].count("board") <= 1, "the container's edges were read once per member"
    assert all({"read", "update"} <= set(d["allowed_actions"]) for d in docs), docs


def test_the_memo_decides_what_each_walk_decides_alone(tmp_path):
    """A member's own deny still wins under the shared memo, and only on that member."""
    db = _board(tmp_path)
    deny = Grant(id="d3", resource_id="t-3", grantee_type="user", grantee_id="u-1",
                 granted_by="admin", can_update=True, effect="deny", state="active")
    lattice_api.create_grant(db, deny)
    docs = [{"id": "t-%d" % i} for i in range(N)]
    ar._attach_allowed_actions(db, AUTH, docs)
    alone = [allowed_actions(AUTH, "t-%d" % i, db) for i in range(N)]
    assert [d["allowed_actions"] for d in docs] == alone
    assert "update" not in docs[3]["allowed_actions"]
    assert all("update" in d["allowed_actions"] for j, d in enumerate(docs) if j != 3)
