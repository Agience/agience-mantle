"""A workflow guard ``unique: FIELD`` refuses a write when another live item of the same type, made in
the same collection and not done, holds the same value of that field, compared trimmed and
case-folded. Set on the workflow's ``create`` guard, it refuses a duplicate create, naming the live
item; once that item is done, the same key is made again. Runs on a real node."""
from __future__ import annotations

import json

import pytest
from fastapi import HTTPException
from fastapi.responses import Response
from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers, workflow
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from .test_there_is_no_promotion_state import USER, real_node

ITEM = "application/vnd.example.keyed-item+json"
OTHER_TYPE = "application/vnd.example.other-keyed-item+json"
WORKSPACE = "application/vnd.agience.workspace+json"
FLOW = {
    "field": "state",
    "initial": "open",
    "states": {"open": {}, "working": {}, "done": {"closes": True}},
    "create": {"guard": {"unique": "key"}},
    "transitions": [
        {"from": "open", "to": "working"},
        {"from": "working", "to": "done"},
        {"from": "done", "to": "open", "guard": {"unique": "key"}},
    ],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "workflow": FLOW},
                                 OTHER_TYPE: {"content_type": OTHER_TYPE, "workflow": FLOW}})
    yield database
    type_offers.set_definitions({})


def _auth():
    return AuthContext(principal_id=USER, principal_type="user", user_id=USER)


def _req():
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts", "query_string": b""})


def _space(db, name="Queue"):
    with acting_as(USER, principal_type="user"):
        return ws.create_container(db, USER, content_type=WORKSPACE, name=name).id


async def _create(db, space, key, ct=ITEM):
    with acting_as(USER, principal_type="user"):
        return (await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type=ct,
                                                 context=json.dumps({"title": "t", "key": key}),
                                                 content="x")))["id"]


async def _move(db, item, state, key):
    with acting_as(USER, principal_type="user"):
        await artifacts.update_artifact(
            artifact_id=item, response=Response(), auth=_auth(), store_db=db, if_match=None,
            body=artifacts.UpdateArtifactRequest(context={"content_type": ITEM, "title": "t", "key": key,
                                                          "state": state}))


async def _refused(call, *words):
    with pytest.raises(HTTPException) as e:
        await call
    assert e.value.status_code == 409, e.value.detail
    for w in words:
        assert w in str(e.value.detail), e.value.detail


def test_the_definition_is_checked():
    assert workflow.validate_workflow(FLOW) == []
    for bad_guard in ({"unique": ""}, {"unique": None}, {"unique": 3}):
        bad = {**FLOW, "create": {"guard": bad_guard}}
        assert "workflow.create.guard.unique names a field" in workflow.validate_workflow(bad)
    bad = {**FLOW, "transitions": [{"from": "open", "to": "working", "guard": {"unique": " "}}]}
    assert "workflow.transitions[0].guard.unique names a field" in workflow.validate_workflow(bad)
    assert "workflow.create is {guard: {...}}" in workflow.validate_workflow({**FLOW, "create": {"x": 1}})


async def test_a_duplicate_create_is_refused_naming_the_live_item(db):
    space = _space(db)
    first = await _create(db, space, "Disk full on node 7")
    await _refused(_create(db, space, "  disk FULL on node 7 "), "unique", first, "key")
    await _create(db, space, "Disk full on node 8")


async def test_the_key_is_made_again_once_the_live_item_is_done(db):
    space = _space(db)
    first = await _create(db, space, "k-1")
    await _move(db, first, "working", "k-1")
    await _refused(_create(db, space, "k-1"), first)
    await _move(db, first, "done", "k-1")
    second = await _create(db, space, "K-1")
    # The done one cannot come back while the new one is live.
    await _refused(_move(db, first, "open", "k-1"), "unique", second)


async def test_another_collection_or_another_type_is_not_compared(db):
    a, b = _space(db, "A"), _space(db, "B")
    await _create(db, a, "same")
    await _create(db, b, "same")
    await _create(db, a, "same", ct=OTHER_TYPE)


async def test_past_the_limit_the_write_is_refused_not_guessed(db, monkeypatch):
    space = _space(db)
    for k in ("a", "b", "c"):
        await _create(db, space, k)
    monkeypatch.setattr(workflow, "LINKED_LIMIT", 2)
    await _refused(_create(db, space, "d"), "too many to check key")
