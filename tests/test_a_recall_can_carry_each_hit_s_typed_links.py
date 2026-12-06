"""`recall` with `with_links: true` gives each hit the typed links its artifact holds.

A typed link names what one artifact is to another (`attended_by`, `from`, `tracks`). Recall answers
those links on each hit, as a children listing does, so a caller reads the relationships with the
hits and asks for nothing more. An end the reader may not read is left out: a link grants nothing.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.db.batch_read import read_many
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.search.mantle import wiring
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from .test_a_typed_link_names_what_it_links import _create, _setup
from .test_there_is_no_promotion_state import OTHER, USER, real_node


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _hit(doc):
    return SimpleNamespace(doc_id=doc["id"], score=1.0, root_id=doc.get("root_id") or doc["id"],
                           version_id=doc["id"], collection_id=None, title="t", description=None,
                           content=None, tags=None)


async def _recall(db, monkeypatch, hits, user=USER, **body):
    result = SimpleNamespace(hits=hits, total=len(hits), parsed_query="q", applied_filters=[],
                             corrections=[], ordering="coverage")
    monkeypatch.setattr(wiring, "build_sse_search_accessor",
                        lambda db, segment="live": SimpleNamespace(search=lambda query: result))
    auth = AuthContext(principal_id=user, principal_type="user", user_id=user)
    with acting_as(user, principal_type="user"):
        return await artifacts.recall_artifacts(
            body=artifacts.ArtifactRecallRequest(query_text="q", **body), auth=auth, store_db=db)


async def _meeting(db):
    space, accounts, flow, note = await _setup(db)
    await _create(db, container_id=flow["id"], source_artifact_id=accounts, relationship="tracks")
    await _create(db, container_id=flow["id"], source_artifact_id=note["id"], relationship="from")
    return flow, accounts, note


async def test_each_hit_carries_the_links_its_artifact_holds(db, monkeypatch):
    flow, accounts, note = await _meeting(db)
    answer = await _recall(db, monkeypatch, [_hit(flow), _hit(note)], with_links=True)
    held = {(l["relationship"], l["id"]) for l in answer.hits[0].links}
    assert held == {("tracks", accounts), ("from", note.get("root_id") or note["id"])}
    assert answer.hits[1].links == []


async def test_links_are_asked_for(db, monkeypatch):
    flow, _, _ = await _meeting(db)
    answer = await _recall(db, monkeypatch, [_hit(flow)])
    assert answer.hits[0].links is None


async def test_the_artifacts_read_whole_carry_the_same_links(db, monkeypatch):
    flow, accounts, _ = await _meeting(db)
    hit = _hit(flow)
    hit.document = read_many(db, [flow["id"]]).get(flow["id"])   # as recall hydration gives it
    answer = await _recall(db, monkeypatch, [hit], with_links=True, artifacts=True)
    assert {l["relationship"] for l in answer.artifacts[0]["links"]} == {"tracks", "from"}


async def test_an_end_the_reader_may_not_read_is_left_out(db, monkeypatch):
    flow, _, _ = await _meeting(db)
    la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=flow["id"], grantee_type="user",
                              grantee_id=OTHER, granted_by=USER, effect="allow",
                              state=Grant.STATE_ACTIVE, **{f"can_{a}": a == "read" for a in ACTIONS}))
    answer = await _recall(db, monkeypatch, [_hit(flow)], user=OTHER, with_links=True)
    assert answer.hits[0].links == []
