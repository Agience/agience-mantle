"""The expiry run erases an artifact past its expiry, as a delete erases it, and keeps the rest.

B-4861 (pilot A15): a retention policy on an artifact (`PUT /artifacts/{id}/retention`) or on its
type (`retention_days` in the type's definition), and a run that erases what has expired through
`artifact_erasure.erase_artifact`, so expiry leaves no version or blob behind.

Run on a real shard, as the erase and prune tests are.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi import Response
from pydantic import ValidationError

from mantle.routers import artifacts_router as artifacts
from mantle.services import retention, type_offers

from .test_an_erased_artifact_leaves_no_byte_of_its_content import (
    _blob_path, _create, _req, _shelf, _update, shard)  # noqa: F401 — `shard` is a fixture
from .test_there_is_no_promotion_state import _auth

pytestmark = pytest.mark.real_content_store

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


def _set(db, aid, when):
    return artifacts.set_retention(artifact_id=aid, body=artifacts.RetentionRequest(expires_at=when),
                                   auth=_auth(), store_db=db)


@pytest.mark.asyncio
async def test_an_artifact_past_its_expiry_is_erased_and_one_before_it_is_kept(shard):
    db, data, _ = shard
    shelf = _shelf(db)
    gone = await _create(db, shelf, "heron-GONE-4861")
    await _update(db, gone, "heron-GONE-TWO-4861")
    kept = await _create(db, shelf, "heron-KEPT-4861")
    root = db.artifacts.get_artifact(gone).get("root_id") or gone
    blobs = [_blob_path(data, r["content_ref"]) for r in db.artifacts.versions_of(root)]
    assert len(blobs) == 2 and all(b.exists() for b in blobs)

    said = await _set(db, gone, NOW - timedelta(hours=1))
    assert said["expires_at"].startswith("2026-12-04T11:00:00")
    await _set(db, kept, NOW + timedelta(days=1))

    counts = retention.erase_expired(db, now=NOW)
    assert counts == {"erased": 1, "failed": 0}
    assert db.artifacts.versions_of(root) == [], "every version of the expired artifact is gone"
    assert not any(b.exists() for b in blobs), "and its blobs"
    assert db.artifacts.get_artifact(kept) is not None, "the one not yet expired stays"
    assert retention.erase_expired(db, now=NOW) == {"erased": 0, "failed": 0}

    cleared = await _set(db, kept, None)
    assert cleared["expires_at"] is None
    assert retention.erase_expired(db, now=NOW + timedelta(days=2)) == {"erased": 0, "failed": 0}


@pytest.mark.asyncio
async def test_a_type_that_keeps_its_artifacts_n_days_expires_the_older_ones(shard):
    db, _, _ = shard
    shelf = _shelf(db)
    ct = "application/vnd.test.heron+json"
    made_doc = await artifacts.create_artifact(
        request=_req(), response=Response(), auth=_auth(), store_db=db,
        body=artifacts.CreateArtifactRequest(container_id=shelf, content="heron-TYPED-4861", content_type=ct))
    aid = made_doc["id"]
    made = retention.parse(db.artifacts.get_artifact(aid).get("created_time"))
    saved = dict(type_offers._definitions)
    try:
        type_offers.set_definitions({**saved, ct: {"retention_days": 7}})
        assert retention.erase_expired(db, now=made + timedelta(days=6)) == {"erased": 0, "failed": 0}
        assert retention.erase_expired(db, now=made + timedelta(days=8)) == {"erased": 1, "failed": 0}
        assert db.artifacts.get_artifact(aid) is None
    finally:
        type_offers.set_definitions(saved)


def test_retention_days_must_be_a_positive_whole_number():
    assert "retention_days must be a positive whole number of days" in type_offers.validate_shape(
        {"retention_days": 0})
    assert not type_offers.validate_shape({"retention_days": 30})


def test_a_retention_body_takes_only_expires_at():
    with pytest.raises(ValidationError):
        artifacts.RetentionRequest(expires_at=None, keep=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("extended", [True, False], ids=["extended", "cleared"])
async def test_expiry_is_read_from_the_head_not_an_older_version(shard, extended):
    """An edit snapshots the prior version with the expiry it had. Once the person extends or
    clears the expiry, that older value names nothing: the run keeps the artifact, every version."""
    db, _, _ = shard
    shelf = _shelf(db)
    aid = await _create(db, shelf, "heron-HEAD-5544")
    await _set(db, aid, NOW - timedelta(hours=1))
    await _update(db, aid, "heron-HEAD-TWO-5544")
    root = db.artifacts.get_artifact(aid).get("root_id") or aid
    versions = db.artifacts.versions_of(root)
    assert len(versions) == 2
    assert any(retention.parse(v.get("expires_at")) == NOW - timedelta(hours=1)
               for v in versions if v.get("state") == "archived"), "the snapshot keeps the old expiry"

    await _set(db, aid, NOW + timedelta(days=1) if extended else None)

    assert retention.erase_expired(db, now=NOW) == {"erased": 0, "failed": 0}
    assert len(db.artifacts.versions_of(root)) == 2, "the root keeps both versions"


@pytest.mark.asyncio
async def test_an_expired_head_erases_the_whole_lineage(shard):
    """The head is what is erased, so the run takes every version, not an older one alone."""
    db, _, _ = shard
    shelf = _shelf(db)
    aid = await _create(db, shelf, "heron-ALL-5544")
    await _update(db, aid, "heron-ALL-TWO-5544")
    root = db.artifacts.get_artifact(aid).get("root_id") or aid
    await _set(db, aid, NOW - timedelta(hours=1))
    assert retention.erase_expired(db, now=NOW) == {"erased": 1, "failed": 0}
    assert db.artifacts.versions_of(root) == []
