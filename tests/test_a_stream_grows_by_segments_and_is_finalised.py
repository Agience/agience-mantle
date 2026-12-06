"""A stream grows by segments, an append every few seconds for an hour, and is finalised once.

An append adds a segment, a member of the stream with its own text, times and vector. It never
rewrites, re-hashes or re-embeds the stream: the stream is written once, by the first append,
which marks it open. A client that stops mid-stream leaves the stream readable and marked open,
its segments in order. Finalise joins the segments in order into the stream's content and fixes
its SHA-256; a finalised stream takes no appends.
"""
from __future__ import annotations

import hashlib
import json

import pytest
from fastapi import HTTPException, Response
from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_hyphenated_word_is_found_by_its_parts import _auth
from .test_there_is_no_promotion_state import USER, real_node

WORKSPACE_CT = "application/vnd.agience.workspace+json"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _req():
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/",
                    "query_string": b""})


async def _stream(db):
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Calls").id
        made = await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(
                container_id=home, content_type="text/plain",
                context=json.dumps({"title": "Planning call"})))
    return made["id"]


async def _append(db, stream, text, start, **kw):
    with acting_as(USER, principal_type="user"):
        return await artifacts.append_segment(
            artifact_id=stream, request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.AppendSegmentRequest(text=text, start=start, end=start + 5, **kw))


async def _read(db, artifact_id):
    with acting_as(USER, principal_type="user"):
        doc = await artifacts.read_artifact(artifact_id=artifact_id, response=None, auth=_auth(),
                                            store_db=db)
    return doc if isinstance(doc, dict) else doc.model_dump()


def _ctx(doc):
    c = doc.get("context")
    return json.loads(c) if isinstance(c, str) else (c or {})


async def test_a_stream_stopped_mid_way_is_readable_and_marked_open(db):
    stream = await _stream(db)
    for i, text in enumerate(["first words", "then more", "and the last"]):
        await _append(db, stream, text, 5.0 * i)
    doc = await _read(db, stream)
    assert _ctx(doc)["stream"] == {"state": "open"}
    assert _ctx(doc)["title"] == "Planning call", "the stream's own context is kept"
    members = list(artifacts.store.iter_collection_artifacts(db, stream, decrypt=True))
    assert [m.get("content") for m in members] == ["first words", "then more", "and the last"]
    assert [_ctx(m)["segment"]["start"] for m in members] == [0.0, 5.0, 10.0]


async def test_an_append_never_rewrites_the_stream(db, monkeypatch):
    stream = await _stream(db)
    writes = []
    real = artifacts.update_artifact

    async def _spy(**kw):
        writes.append(kw["artifact_id"])
        return await real(**kw)

    monkeypatch.setattr(artifacts, "update_artifact", _spy)
    # An hour of appends, one every 5 s.
    for i in range(720):
        await _append(db, stream, "segment %d" % i, 5.0 * i)
    assert writes == [stream], "the stream is written once, by the first append, to mark it open"
    members = list(artifacts.store.iter_collection_artifacts(db, stream, decrypt=True))
    assert len(members) == 720 and members[-1].get("content") == "segment 719"


async def test_finalise_joins_the_segments_and_fixes_the_hash(db):
    stream = await _stream(db)
    for i, text in enumerate(["alpha", "beta", "gamma"]):
        await _append(db, stream, text, 5.0 * i)
    with acting_as(USER, principal_type="user"):
        await artifacts.finalise_stream(artifact_id=stream, request=_req(), auth=_auth(),
                                        store_db=db, body=artifacts.FinaliseStreamRequest())
    doc = await _read(db, stream)
    want = "alpha\nbeta\ngamma"
    assert _ctx(doc)["stream"] == {"state": "final", "segments": 3,
                                   "sha256": hashlib.sha256(want.encode()).hexdigest()}
    assert doc.get("content") == want

    with pytest.raises(HTTPException) as e:
        await _append(db, stream, "late", 20.0)
    assert e.value.status_code == 409
    with acting_as(USER, principal_type="user"):
        again = await artifacts.finalise_stream(artifact_id=stream, request=_req(), auth=_auth(),
                                                store_db=db, body=artifacts.FinaliseStreamRequest())
    assert again["id"] == stream
    assert again["stream"]["sha256"] == hashlib.sha256(want.encode()).hexdigest()


async def test_a_segment_carries_its_own_vector(db, monkeypatch):
    stream = await _stream(db)
    seen = []
    real = artifacts.create_artifact

    async def _spy(**kw):
        seen.append(kw["body"])
        return await real(**kw)

    monkeypatch.setattr(artifacts, "create_artifact", _spy)
    await _append(db, stream, "with a vector", 0.0, vector=[0.1, 0.2, 0.3], space_id="test-space")
    assert (seen[0].vector, seen[0].space_id) == ([0.1, 0.2, 0.3], "test-space")
    assert seen[0].container_id == stream, "the segment is a member of the stream"


async def test_a_segment_ending_before_it_starts_is_refused(db):
    stream = await _stream(db)
    with acting_as(USER, principal_type="user"), pytest.raises(HTTPException) as e:
        await artifacts.append_segment(
            artifact_id=stream, request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.AppendSegmentRequest(text="x", start=10, end=5))
    assert e.value.status_code == 400
