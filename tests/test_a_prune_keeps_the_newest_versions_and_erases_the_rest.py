"""A prune keeps the newest earlier versions and erases the rest; the artifact stays.

B-4773 (pilot A15): pruning old versions by a retention count without deleting the artifact. An
artifact updated three times has three earlier versions, each with its own blob in the shard's CAS.
`POST /artifacts/{id}/versions/prune {"keep": 1}` erases the two oldest: their rows and their blob
files go, while the newest earlier version and the current one, with their blobs, stay.

Run on a real shard, as the erase test is (`test_an_erased_artifact_leaves_no_byte_of_its_content`).
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from mantle.routers import artifacts_router as artifacts

from .test_an_erased_artifact_leaves_no_byte_of_its_content import (
    _blob_path, _create, _shelf, _update, shard)  # noqa: F401 — `shard` is a fixture
from .test_there_is_no_promotion_state import _auth

pytestmark = pytest.mark.real_content_store

BODIES = ("osprey-ONE-4773", "osprey-TWO-4773", "osprey-THREE-4773", "osprey-FOUR-4773")


def _lineage(db, root):
    return db.artifacts.versions_of(root)


@pytest.mark.asyncio
async def test_a_prune_keeps_the_newest_versions_and_erases_the_rest(shard):
    db, data, _ = shard
    shelf = _shelf(db)
    aid = await _create(db, shelf, BODIES[0])
    for body in BODIES[1:]:
        await _update(db, aid, body)
    root = db.artifacts.get_artifact(aid).get("root_id") or aid
    rows = _lineage(db, root)
    assert len(rows) == 4
    blobs = [_blob_path(data, r["content_ref"]) for r in rows]
    assert all(b.exists() for b in blobs)

    got = await artifacts.prune_versions(artifact_id=aid, body=artifacts.PruneVersionsRequest(keep=1),
                                         auth=_auth(), store_db=db)
    assert got["kept_versions"] == 1
    assert got["destroyed"]["versions"] == 2
    assert got["destroyed"]["blobs"] == 2
    left = _lineage(db, root)
    assert [r["id"] for r in left] == [r["id"] for r in rows[2:]], "the two oldest are gone"
    assert [b.exists() for b in blobs] == [False, False, True, True]
    assert db.artifacts.get_artifact(aid) is not None, "the artifact stays"

    again = await artifacts.prune_versions(artifact_id=aid, body=artifacts.PruneVersionsRequest(keep=0),
                                           auth=_auth(), store_db=db)
    assert (again["kept_versions"], again["destroyed"]["versions"]) == (0, 1)
    assert [r["id"] for r in _lineage(db, root)] == [rows[3]["id"]], "only the current version is left"
    assert blobs[3].exists()


def test_a_prune_takes_no_negative_count():
    with pytest.raises(ValidationError):
        artifacts.PruneVersionsRequest(keep=-1)


@pytest.mark.asyncio
async def test_a_prune_of_an_unknown_artifact_is_refused(shard):
    db, _, _ = shard
    with pytest.raises(HTTPException) as e:
        await artifacts.prune_versions(artifact_id="no-such-artifact",
                                       body=artifacts.PruneVersionsRequest(keep=1), auth=_auth(), store_db=db)
    assert e.value.status_code in (403, 404)
