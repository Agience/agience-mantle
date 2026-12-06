"""A search works out what it needs from the principal's grants once while they are held.

On an account holding tens of thousands of grants, each search sorted every grant into the
resources it allows and denies, and read a document per directly granted artifact to learn its
collection: two thirds of a first search, done again on every one, which held concurrent searches
for many times their own work. The seed sets are held beside the grants they come from, and the
granted artifacts' collections beside them at the reach generation, so a grant or an edge written
moves past both and the next search sees it.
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

    with _counting("_raw_artifacts", calls), \
            patch("mantle.search.mantle.principal.resolve_cell_principals",
                  side_effect=lambda _db, cols: {c: "cell-" + c for c in cols}):
        assert custody() == [("cell-c-1", "c-1")]
        assert custody() == [("cell-c-1", "c-1")]
        assert calls == ["_raw_artifacts"], "a second search read the granted artifacts again"
        _grant(db, "g-b", "b")
        assert custody() == [("cell-c-1", "c-1"), ("cell-c-2", "c-2")]
        assert len(calls) == 2
