"""A transition guarded by ``within: {field, seconds}`` is made only while now is at most that many
seconds after the time in the field, as stored before the write: done back to open within 900 s of
closed_at is allowed at 899 s and refused at 901 s with a 409 naming the guard. A missing time fails
it. Runs on a real node, with the guard's clock set by the test."""
from __future__ import annotations

import json
from datetime import datetime, timezone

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

ITEM = "application/vnd.example.restorable-item+json"
WORKSPACE = "application/vnd.agience.workspace+json"
CLOSED = "2026-12-04T12:00:00Z"
CLOSED_S = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc).timestamp()
FLOW = {
    "field": "state",
    "initial": "open",
    "states": {"open": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "done"},
        {"from": "done", "to": "open", "guard": {"within": {"field": "closed_at", "seconds": 900}}},
    ],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "workflow": FLOW}})
    yield database
    type_offers.set_definitions({})


def _auth():
    return AuthContext(principal_id=USER, principal_type="user", user_id=USER)


async def _update(db, artifact_id, **ctx):
    with acting_as(USER, principal_type="user"):
        return await artifacts.update_artifact(
            artifact_id=artifact_id, response=Response(), auth=_auth(), store_db=db, if_match=None,
            body=artifacts.UpdateArtifactRequest(context={"content_type": ITEM, "title": "t", **ctx}))


def _state(db, artifact_id):
    from mantle.db import backend as store
    with acting_as(USER, principal_type="user"):
        ctx = store.get_artifact(db, artifact_id).context
    return (json.loads(ctx) if isinstance(ctx, str) else dict(ctx)).get("state")


async def _closed_item(db, **closed):
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type=WORKSPACE, name="Queue").id
        req = Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts", "query_string": b""})
        made = await artifacts.create_artifact(
            request=req, response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type=ITEM,
                                                 context=json.dumps({"title": "t"}), content="x"))
    await _update(db, made["id"], state="done", **closed)
    assert _state(db, made["id"]) == "done"
    return made["id"]


def test_the_within_guard_is_checked_in_the_definition():
    assert workflow.validate_workflow(FLOW) == []
    for bad in ({"field": "closed_at"}, {"field": "", "seconds": 9}, {"field": "closed_at", "seconds": "9"},
                {"field": "closed_at", "seconds": -1}, {"field": "closed_at", "seconds": 9, "x": 1}):
        flow = {**FLOW, "transitions": [{"from": "done", "to": "open", "guard": {"within": bad}}]}
        assert "guard.within is {field: name, seconds: N}" in " | ".join(workflow.validate_workflow(flow)), bad


async def test_a_move_inside_the_window_is_made(db, monkeypatch):
    t = await _closed_item(db, closed_at=CLOSED)
    monkeypatch.setattr(workflow, "_now", lambda: CLOSED_S + 899)
    await _update(db, t, state="open", closed_at=CLOSED)
    assert _state(db, t) == "open"


async def test_a_move_past_the_window_is_refused_naming_the_guard(db, monkeypatch):
    t = await _closed_item(db, closed_at=CLOSED)
    monkeypatch.setattr(workflow, "_now", lambda: CLOSED_S + 901)
    with pytest.raises(HTTPException) as e:
        await _update(db, t, state="open", closed_at=CLOSED)
    assert e.value.status_code == 409, e.value.detail
    assert "within 900 seconds of closed_at" in str(e.value.detail), e.value.detail
    assert _state(db, t) == "done"


async def test_a_missing_time_fails_the_guard_and_a_write_cannot_supply_one_in_the_same_step(db, monkeypatch):
    t = await _closed_item(db)
    monkeypatch.setattr(workflow, "_now", lambda: CLOSED_S + 1)
    with pytest.raises(HTTPException) as e:
        await _update(db, t, state="open", closed_at=CLOSED)
    assert e.value.status_code == 409 and "closed_at" in str(e.value.detail)
    assert _state(db, t) == "done"
