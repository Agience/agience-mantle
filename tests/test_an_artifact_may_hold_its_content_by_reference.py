"""An artifact may hold its content by reference: `context.source_uri` (and `source_sha256`) with no
stored body. It is recalled by its metadata (and by its vector: test_vector_ingress), and a content
read answers with the reference rather than failing, never with a redirect to the writer's address.
A stored-body artifact works as before."""
from __future__ import annotations

import hashlib
import json

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.services.acting_principal import acting_as
from mantle.services import workspace_service as ws

from .test_a_hyphenated_word_is_found_by_its_parts import _auth, _found
from .test_there_is_no_promotion_state import USER, real_node

WORKSPACE_CT = "application/vnd.agience.workspace+json"
SOURCE = "https://records.example.org/calls/42"
SHA = hashlib.sha256(b"the call as the system of record holds it").hexdigest()


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _req():
    return Request({"type": "http", "method": "GET", "headers": [], "path": "/", "query_string": b""})


async def _make(db, home, context, content=None, vector=None):
    from fastapi import Response
    with acting_as(USER, principal_type="user"):
        made = await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(
                container_id=home, content=content, context=json.dumps(context),
                vector=vector, space_id="test-space" if vector else None))
    return made["id"]


async def test_a_reference_only_artifact_is_recalled_and_read_back_as_its_reference(db):
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Calls").id
    ref = await _make(db, home, {"title": "Quarterly planning call", "source_uri": SOURCE,
                                 "source_sha256": SHA})
    kept = await _make(db, home, {"title": "Kept note"}, content="the kept body says marmalade")

    # By its metadata here; by its vector in test_vector_ingress (the vector arm needs a seeded
    # AnchorSet, which this node does not have).
    assert ref in await _found(db, "quarterly planning")
    with acting_as(USER, principal_type="user"):
        result = await artifacts.recall_artifacts(
            body=artifacts.ArtifactRecallRequest(query_text="quarterly planning"), auth=_auth(),
            store_db=db)
    hit = next(h for h in result.hits if h.root_id == ref)
    assert (hit.source_uri, hit.source_sha256) == (SOURCE, SHA), "a hit says where its content is"
    assert hit.content_locator is None

    with acting_as(USER, principal_type="user"):
        doc = await artifacts.read_artifact(artifact_id=ref, response=None, auth=_auth(), store_db=db)
        out = await artifacts.get_artifact_content(artifact_id=ref, request=_req(), auth=_auth(),
                                                   store_db=db)
    body = doc if isinstance(doc, dict) else doc.model_dump()
    ctx = json.loads(body["context"]) if isinstance(body["context"], str) else body["context"]
    assert (ctx["source_uri"], ctx["source_sha256"]) == (SOURCE, SHA)
    assert not body.get("content")
    assert out.status_code == 200 and "location" not in out.headers
    assert out.media_type == artifacts.CONTENT_REFERENCE_TYPE
    assert json.loads(out.body) == {"source_uri": SOURCE, "source_sha256": SHA}

    assert kept in await _found(db, "marmalade"), "a stored body is found by its words as before"


@pytest.mark.parametrize("bad", [
    {"source_uri": "records/calls/42"},
    {"source_uri": "javascript:alert(1)"},
    {"source_uri": SOURCE, "source_sha256": "not-a-hash"},
    {"source_uri": SOURCE, "content_locator": "data:text/plain,hi"},
])
async def test_a_reference_that_is_not_one_is_refused(db, bad):
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Calls").id
    with pytest.raises(HTTPException) as e:
        await _make(db, home, dict({"title": "call"}, **bad))
    assert e.value.status_code in (400, 422)
