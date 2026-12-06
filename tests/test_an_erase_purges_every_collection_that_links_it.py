"""Erasing an artifact purges its index entries under every collection that links it in, whatever
the link's label: a named relation indexes it under the linking collection as `contains` does.
Runs on a real shard, as the erase tests do."""
from __future__ import annotations

import pytest
from fastapi import Response

from mantle.routers import artifacts_router as artifacts
from mantle.search.ingest import pipeline_unified
from mantle.services import artifact_erasure

from .test_an_erased_artifact_leaves_no_byte_of_its_content import _create, _req, _shelf, shard  # noqa: F401
from .test_there_is_no_promotion_state import _auth

pytestmark = pytest.mark.real_content_store


@pytest.mark.asyncio
async def test_a_named_link_s_collection_is_purged_with_the_homes(shard, monkeypatch):
    db, _, _ = shard
    home, cites, holds = _shelf(db), _shelf(db), _shelf(db)
    aid = await _create(db, home, "heron-LINKED-5551")
    for container, relation in ((cites, "cites"), (holds, None)):
        await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=container, source_artifact_id=aid,
                                                 **({"relationship": relation} if relation else {})))
    root = db.artifacts.get_artifact(aid).get("root_id") or aid
    labels = {e["src"]: e["label"] for e in db.graph.edges_of(root, direction="in")}
    assert labels.get(cites) not in (None, "contains"), labels

    purged = []
    real = pipeline_unified.purge_artifact_from_index
    monkeypatch.setattr(pipeline_unified, "purge_artifact_from_index",
                        lambda a, r, collection_id=None, **k: purged.append(collection_id) or real(a, r, collection_id=collection_id, **k))
    artifact_erasure.erase_artifact(db, aid, collection_id=home)
    assert {home, cites, holds} <= set(purged), purged
