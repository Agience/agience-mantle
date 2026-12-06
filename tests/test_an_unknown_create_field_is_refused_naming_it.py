"""`POST /artifacts` refuses a field it has no place for, with 422 naming it.

A pilot sent `tags` on create and got 201 with the tags dropped. Create now refuses an unknown
field as the MCP tools do (`"additionalProperties": False`), so a caller learns at once that its
field was not taken.
"""
from __future__ import annotations

import pytest

from mantle.routers.artifacts_router import CreateArtifactRequest


@pytest.mark.asyncio
async def test_an_unknown_field_on_create_is_a_422_that_names_it(client):
    resp = await client.post("/artifacts", json={"name": "x", "content_type": "text/plain",
                                                 "labels": ["budget"], "contentType": "oops"})
    assert resp.status_code == 422, resp.text
    named = {(e["loc"][-1], e["type"]) for e in resp.json()["detail"]}
    assert ("labels", "extra_forbidden") in named, named
    assert ("contentType", "extra_forbidden") in named, named


def test_every_field_crystal_sends_is_one_create_takes():
    """Crystal posts these shapes to create (its dispatcher, push, recents, saved views, invites,
    the relay registry and runs): each is a valid body."""
    for body in ({"content_type": "text/plain", "name": "n", "container_id": "c", "context": "{}",
                  "content": "x"},
                 {"container_id": "c", "source_artifact_id": "s", "relationship": "runs"},
                 {"content_type": "t", "identity": "recents", "name": "Recents"},
                 {"container_id": "c", "before_id": "b", "description": "d", "space_id": "s"}):
        CreateArtifactRequest.model_validate(body)


@pytest.mark.asyncio
async def test_create_files_the_artifact_in_each_tag_group_or_in_none(client):
    """B-4855: `tags` names group artifacts; each must take the caller's add before anything is
    written, and the new artifact gets one non-conducting membership edge from each."""
    from unittest.mock import AsyncMock, patch

    from fastapi import HTTPException

    from mantle.routers import artifacts_router as ar

    made = {"id": "new-1", "root_id": "new-1", "content_type": "text/plain"}
    edges = []

    def access(auth, rid, action, db):
        if rid == "g-theirs":
            raise HTTPException(status_code=403, detail="no")

    with (patch.object(ar, "check_access", side_effect=access),
          patch.object(ar, "_artifact_exists", return_value=True),
          patch.object(ar, "_default_create_artifact", AsyncMock(return_value=made)) as create,
          patch("mantle.db.backend.add_artifact_to_collection",
                side_effect=lambda db, gid, root, **kw: edges.append((gid, root, kw)))):
        resp = await client.post("/artifacts", json={"name": "x", "tags": ["g-mine", "g-theirs"]})
        assert resp.status_code == 403 and "g-theirs" in resp.text, resp.text
        assert not create.called and not edges, "nothing is created when one group refuses"
        resp = await client.post("/artifacts", json={"name": "x", "tags": ["g-mine", "g-two"]})
        assert resp.status_code == 201, resp.text
        assert edges == [("g-mine", "new-1", {"origin": False, "propagate": []}),
                         ("g-two", "new-1", {"origin": False, "propagate": []})]
