"""A cone's seeds read the principal's grants from the hold at the reach generation.

Every search seeds its cone from the grants the principal holds. Read from the store each time, an
account holding tens of thousands of grants made concurrent searches wait on one another: sqlite3
gives up the GIL on every row, so each read took many times its own work under load. The grants
are held per store at the reach generation, so a request after the first reads no grant rows, and
a grant written moves the generation and is read alone, by its id, and seen at once.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from mantle.db import lattice_api
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.search.mantle.lightcone import LightConeResolver

pytestmark = pytest.mark.usefixtures("content_keys")


def _store(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "seeds.db"), origin="node-a")
    for aid in ("a", "b"):
        lattice_api.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id="", name=aid,
                                                 content="x", created_by="u-1", modified_by="u-1"))
    return db


def _grant(db, gid, resource):
    lattice_api.create_grant(db, Grant(id=gid, resource_id=resource, grantee_type="user",
                                       grantee_id="u-1", granted_by="admin", can_read=True,
                                       state="active"))


def test_the_grants_are_read_once_across_requests_and_again_when_one_is_written(tmp_path):
    db = _store(tmp_path)
    _grant(db, "g-a", "a")
    reads = []
    real = lattice_api._reach_rows

    def counted(*a, **k):
        reads.append(a[1:])
        return real(*a, **k)

    with patch.object(lattice_api, "_reach_rows", side_effect=counted):
        first = LightConeResolver(db).seeds("u-1", "user", "read")
        again = LightConeResolver(db).seeds("u-1", "user", "read")
        assert first == again and first[0] == {"a"}
        assert len(reads) == 1, "a second request read the grant rows again"

        _grant(db, "g-b", "b")
        assert LightConeResolver(db).seeds("u-1", "user", "read")[0] == {"a", "b"}
        assert len(reads) == 1, "a grant written was read with every other (it is read by its id)"
