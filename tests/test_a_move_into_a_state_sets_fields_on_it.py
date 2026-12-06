"""An ``enters`` rule sets fields on an artifact as it moves into a state: who resolved it and
when, the moment it is done. A person's move names that person; the same move made by a rule
names the rule's actor, the platform.

Runs on a real node: real store, real edges, real sealing."""
from __future__ import annotations

import json

import pytest
from fastapi.responses import Response

from mantle.db import backend as store
from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers, workflow
from mantle.services.acting_principal import acting_as

from .test_a_type_s_workflow_guards_its_state import _auth, _create, _req, _space
from .test_there_is_no_promotion_state import USER, real_node

ISSUE = "application/vnd.example.issue+json"
NOON = 1_796_385_600.0                      # 2026-12-04T12:00:00Z
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "done": {"closes": True}},
    "transitions": [{"from": "open", "to": "done"}],
    "rules": [
        {"on": "closes", "wake": {"edge": "duplicate-of", "set": {"status": "done"}}},
        {"on": "enters", "state": "done",
         "set": {"resolved_by": {"of": "actor"}, "resolved_at": {"of": "now"}, "resolution": "fixed"}},
        {"on": "enters", "state": "open", "set": {"resolved_by": None}},
    ],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({ISSUE: {"content_type": ISSUE, "workflow": FLOW}})
    monkeypatch.setattr(workflow, "_now", lambda: NOON)
    yield database
    type_offers.set_definitions({})


async def _move(db, artifact_id, **ctx):
    with acting_as(USER, principal_type="user"):
        return await artifacts.update_artifact(
            artifact_id=artifact_id, response=Response(), auth=_auth(), store_db=db, if_match=None,
            body=artifacts.UpdateArtifactRequest(context={"content_type": ISSUE, "title": "t", **ctx}))


def _ctx(db, artifact_id):
    with acting_as(USER, principal_type="user"):
        ctx = store.get_artifact(db, artifact_id).context
    return json.loads(ctx) if isinstance(ctx, str) else dict(ctx)


def test_the_rule_is_checked_when_the_type_is_defined():
    assert workflow.validate_workflow(FLOW) == []
    for bad, said in (
            ({"on": "enters", "state": "gone", "set": {"x": "y"}}, ".state is a state"),
            ({"on": "enters", "state": "done", "set": {}}, ".set names the fields"),
            ({"on": "enters", "state": "done", "set": {"status": "open"}}, "not name the state field"),
            ({"on": "enters", "state": "done", "set": {"at": {"of": "yesterday"}}}, "{of: now}"),
            ({"on": "enters", "state": "done", "set": {"x": "y"}, "wake": {}}, "unknown keys wake")):
        problems = " | ".join(workflow.validate_workflow({**FLOW, "rules": [bad]}))
        assert said in problems, problems
    no_close = {**FLOW, "states": {"open": {}, "done": {}}, "rules": [FLOW["rules"][1]]}
    assert workflow.validate_workflow(no_close) == [], "an enters rule needs no state that closes"


async def test_a_move_into_done_names_who_resolved_it_and_when(db):
    issue = (await _create(db, _space(db), content_type=ISSUE))["id"]
    assert "resolved_by" not in _ctx(db, issue) or _ctx(db, issue)["resolved_by"] is None
    await _move(db, issue, status="done")
    got = _ctx(db, issue)
    assert got["status"] == "done"
    assert got["resolved_by"] == USER
    assert got["resolved_at"] == "2026-12-04T12:00:00Z"
    assert got["resolution"] == "fixed", "a fixed value is written as it is"


async def test_a_write_that_keeps_the_state_sets_nothing(db):
    issue = (await _create(db, _space(db), content_type=ISSUE))["id"]
    await _move(db, issue, status="done")
    await _move(db, issue, status="done", resolved_by="someone-else")
    assert _ctx(db, issue)["resolved_by"] == "someone-else", "only a move into the state sets it"


async def test_a_create_enters_the_initial_state(db):
    issue = (await _create(db, _space(db), content_type=ISSUE, resolved_by="stale"))["id"]
    assert _ctx(db, issue)["resolved_by"] is None


async def test_the_same_move_by_a_rule_names_the_rule_s_actor(db):
    from mantle.services.peer_signing import get_system_principal_id
    space = _space(db)
    original = (await _create(db, space, content_type=ISSUE))["id"]
    duplicate = (await _create(db, space, content_type=ISSUE))["id"]
    with acting_as(USER, principal_type="user"):
        await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=duplicate, source_artifact_id=original,
                                                 relationship="duplicate-of"))
    await _move(db, original, status="done")
    got = _ctx(db, duplicate)
    assert got["status"] == "done", "closing the original closes its duplicate"
    platform = get_system_principal_id()
    assert platform and got["resolved_by"] == platform != USER
    assert got["resolved_at"] == "2026-12-04T12:00:00Z"
    assert _ctx(db, original)["resolved_by"] == USER
