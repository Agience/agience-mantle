"""A search works out what it needs from the principal's grants once while they are held.

On an account holding tens of thousands of grants, each search sorted every grant into the
resources it allows and denies, and read a document per directly granted artifact to learn its
collection: two thirds of a first search, done again on every one, which held concurrent searches
for many times their own work. The seed sets are held beside the grants they come from, and the
granted artifacts' collections beside them until a reach step names one of those artifacts: a grant
of the principal's or an edge into or out of a granted artifact moves past them and the next search
sees it, and a write elsewhere, which moves the generation on a busy node every few seconds, does
not make every search read them again (B-7401).
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from mantle.db import lattice_api
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.search.mantle import lightcone
from mantle.search.mantle.lightcone import LightConeResolver, _custody_contexts

pytestmark = pytest.mark.usefixtures("content_keys")


def _store(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "held.db"), origin="node-a")
    for aid, col in (("a", "c-1"), ("b", "c-2")):
        lattice_api.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id=col, name=aid,
                                                 content="x", created_by="u-1", modified_by="u-1"))
    return db


def _grant(db, gid, resource):
    lattice_api.create_grant(db, Grant(id=gid, resource_id=resource, grantee_type="user",
                                       grantee_id="u-1", granted_by="admin", can_read=True,
                                       state="active"))


def _counting(name, calls):
    real = getattr(lightcone, name)

    def counted(*a, **k):
        calls.append(name)
        return real(*a, **k)
    return patch.object(lightcone, name, side_effect=counted)


def test_the_seed_sets_are_worked_out_once_per_grant_set(tmp_path):
    db = _store(tmp_path)
    _grant(db, "g-a", "a")
    calls: list = []
    with _counting("_seed_sets", calls):
        first = LightConeResolver(db).seeds("u-1", "user", "read")
        assert LightConeResolver(db).seeds("u-1", "user", "read") == first
        assert calls == ["_seed_sets"], "a second request sorted the grants again"
        _grant(db, "g-b", "b")
        assert LightConeResolver(db).seeds("u-1", "user", "read")[0] == {"a", "b"}
        assert len(calls) == 2


def test_the_granted_artifacts_collections_are_read_once_per_reach_generation(tmp_path):
    db = _store(tmp_path)
    _grant(db, "g-a", "a")
    calls: list = []

    def custody():
        lc = LightConeResolver(db)
        return _custody_contexts(db, lc, "u-1", "read", "user")

    with _counting("_collections_of", calls), \
            patch("mantle.search.mantle.principal.resolve_cell_principals",
                  side_effect=lambda _db, cols: {c: "cell-" + c for c in cols}):
        assert custody() == [("cell-c-1", "c-1")]
        assert custody() == [("cell-c-1", "c-1")]
        assert calls == ["_collections_of"], "a second search read the granted artifacts again"
        _grant(db, "g-b", "b")
        assert custody() == [("cell-c-1", "c-1"), ("cell-c-2", "c-2")]
        assert len(calls) == 2


def _custody_counted(db, calls):
    def custody():
        return _custody_contexts(db, LightConeResolver(db), "u-1", "read", "user")
    return custody


def test_a_write_elsewhere_leaves_the_granted_artifacts_collections_held(tmp_path):
    db = _store(tmp_path)
    _grant(db, "g-a", "a")
    calls: list = []
    custody = _custody_counted(db, calls)
    with _counting("_collections_of", calls),             patch("mantle.search.mantle.principal.resolve_cell_principals",
                  side_effect=lambda _db, cols: {c: "cell-" + c for c in cols}):
        assert custody() == [("cell-c-1", "c-1")]
        # Another person's grant, on an artifact this person holds a grant on too, and an edge
        # between two other nodes: each moves the reach generation and names nothing granted here.
        lattice_api.create_grant(db, Grant(id="g-other", resource_id="a", grantee_type="user",
                                           grantee_id="u-2", granted_by="admin", can_read=True,
                                           state="active"))
        db.graph.add_edges([("c-7", "x-1", "contains", {"is_origin": 1})])
        assert custody() == [("cell-c-1", "c-1")]
        assert calls == ["_collections_of"], "a write elsewhere made the search read them again"


def test_an_edge_on_a_granted_artifact_reads_its_collection_again(tmp_path):
    db = _store(tmp_path)
    _grant(db, "g-a", "a")
    calls: list = []
    custody = _custody_counted(db, calls)
    with _counting("_collections_of", calls),             patch("mantle.search.mantle.principal.resolve_cell_principals",
                  side_effect=lambda _db, cols: {c: "cell-" + c for c in cols}):
        custody()
        db.graph.add_edges([("c-7", "a", "contains", {"is_origin": 0})])
        custody()
        assert len(calls) == 2, "an edge into a granted artifact left its collection held"


def test_a_step_the_log_no_longer_holds_reads_them_again(tmp_path, monkeypatch):
    db = _store(tmp_path)
    _grant(db, "g-a", "a")
    calls: list = []
    custody = _custody_counted(db, calls)
    with _counting("_collections_of", calls),             patch("mantle.search.mantle.principal.resolve_cell_principals",
                  side_effect=lambda _db, cols: {c: "cell-" + c for c in cols}):
        custody()
        db.graph.add_edges([("c-7", "x-1", "contains", {"is_origin": 1})])
        monkeypatch.setattr(lightcone._seq, "REACH_LOG_KEEP", 0)
        custody()
        assert len(calls) == 2


def test_the_granted_artifacts_collections_come_from_sql_with_no_document_parsed(tmp_path):
    # On prod a person holds a grant on each of 74,000 artifacts, and custody parsed each one's
    # document for its collection on nearly every search (B-7401). Only the field is read now.
    db = _store(tmp_path)
    calls: list = []
    with _counting("_raw_artifacts", calls):
        got = lightcone._collections_of(db, ["a", "b"])
    assert got == {"a": "c-1", "b": "c-2"}
    assert calls == [], "an id the store holds was read whole"
    assert lightcone._collections_of(db, ["a", "not-held"]) == {"a": "c-1"}


def test_the_person_s_own_new_grant_reads_only_its_artifact(tmp_path):
    # On prod nearly every write is the one person's, and each artifact they make adds their owner
    # grant: custody reads that artifact's collection alone, not every granted one again (B-7401).
    db = _store(tmp_path)
    _grant(db, "g-a", "a")
    asked: list = []
    real = lightcone._collections_of

    def counted(store_db, ids):
        asked.append(sorted(ids))
        return real(store_db, ids)
    custody = _custody_counted(db, asked)
    with patch.object(lightcone, "_collections_of", side_effect=counted), \
            patch("mantle.search.mantle.principal.resolve_cell_principals",
                  side_effect=lambda _db, cols: {c: "cell-" + c for c in cols}):
        custody()
        _grant(db, "g-b", "b")
        assert custody() == [("cell-c-1", "c-1"), ("cell-c-2", "c-2")]
    assert asked == [["a"], ["b"]]
