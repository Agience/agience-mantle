"""A workflow ``due`` rule moves an artifact to a state once the time in its own field has passed.

The test type parks a ticket in ``waiting`` with a ``wake_at`` time; the rule moves it back to
``open`` and clears ``wake_at`` on the first sweep after that time. The clock the workflow reads
is the test's own, and the rule runs from the queue's lease sweep, as on a node. The move goes
through the transitions: a rule whose move no transition allows leaves the ticket where it is.
Runs on a real node: real store, real light cone, real sealing."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from fastapi.responses import Response
from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers, work_queue, workflow
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from .test_there_is_no_promotion_state import USER, real_node

TICKET = "application/vnd.example.parked-ticket+json"
WORKSPACE = "application/vnd.agience.workspace+json"
WAKES = {"on": "due", "due": {"field": "wake_at", "to": "open"}}
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "waiting": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "waiting", "guard": {"required": ["wake_at"]}},
        {"from": "waiting", "to": "open"},
        {"from": ["open", "waiting"], "to": "done"},
    ],
    "rules": [WAKES],
}
T0 = 1_800_000_000.0


class Clock:
    def __init__(self) -> None:
        self.t = T0

    def __call__(self) -> float:
        return self.t


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(workflow, "_now", c)
    return c


@pytest.fixture
def db(tmp_path, monkeypatch, clock):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({TICKET: {"content_type": TICKET, "workflow": FLOW}})
    yield database
    type_offers.set_definitions({})


def _auth():
    return AuthContext(principal_id=USER, principal_type="user", user_id=USER)


def _req():
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts",
                    "query_string": b""})


async def _create(db, space, **ctx) -> str:
    with acting_as(USER, principal_type="user"):
        made = await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type=TICKET,
                                                 context=json.dumps({"title": "t", **ctx}), content="x"))
    return made["id"]


async def _update(db, artifact_id, **ctx) -> None:
    """Write the ticket's context as ``ctx``: a field left out is cleared."""
    with acting_as(USER, principal_type="user"):
        await artifacts.update_artifact(
            artifact_id=artifact_id, response=Response(), auth=_auth(), store_db=db, if_match=None,
            body=artifacts.UpdateArtifactRequest(context={"content_type": TICKET, "title": "t", **ctx}))


def _ctx(db, artifact_id) -> dict:
    from mantle.db import backend as store
    with acting_as(USER, principal_type="user"):
        ctx = store.get_artifact(db, artifact_id).context
    return json.loads(ctx) if isinstance(ctx, str) else dict(ctx)


def _space(db) -> str:
    with acting_as(USER, principal_type="user"):
        return ws.create_container(db, USER, content_type=WORKSPACE, name="Board").id


def test_a_due_rule_is_checked():
    assert workflow.validate_workflow(FLOW) == []
    bad = {**FLOW, "rules": [{"on": "due", "due": {"to": "nowhere", "x": 1}},
                             {"on": "due", "due": {"field": "", "to": "open"}},
                             {"on": "due"}]}
    problems = " | ".join(workflow.validate_workflow(bad))
    assert "rules[0].due.field names the field" in problems
    assert "rules[0].due.to is a state" in problems and "unknown keys x" in problems
    assert "rules[1].due.field names the field" in problems
    assert "rules[2] is {on: due" in problems


async def test_a_past_due_item_is_moved_and_its_field_cleared_on_the_next_sweep(db, clock):
    space = _space(db)
    t = await _create(db, space)
    await _update(db, t, status="waiting", wake_at=_iso(T0 + 300))

    clock.t = T0 + 299
    work_queue.sweep(db)
    assert _ctx(db, t)["status"] == "waiting", "moved before its time"
    assert _ctx(db, t)["wake_at"] == _iso(T0 + 300)

    clock.t = T0 + 301
    work_queue.sweep(db)
    ctx = _ctx(db, t)
    assert ctx["status"] == "open"
    assert not ctx.get("wake_at"), "the field is cleared with the move"

    work_queue.sweep(db)
    assert _ctx(db, t)["status"] == "open"


async def test_an_item_whose_time_is_later_is_left_alone_and_a_new_time_rearms_it(db, clock):
    space = _space(db)
    t = await _create(db, space)
    await _update(db, t, status="waiting", wake_at=_iso(T0 + 60))
    await _update(db, t, status="waiting", wake_at=_iso(T0 + 3600))   # parked longer

    clock.t = T0 + 120
    work_queue.sweep(db)
    assert _ctx(db, t)["status"] == "waiting", "moved at the time the field held before"

    clock.t = T0 + 3601
    work_queue.sweep(db)
    assert _ctx(db, t)["status"] == "open"


async def test_a_move_no_transition_allows_leaves_the_item_where_it_is(db, clock):
    flow = {**FLOW, "rules": [{"on": "due", "due": {"field": "wake_at", "to": "waiting"}}]}
    type_offers.set_definitions({TICKET: {"content_type": TICKET, "workflow": flow}})
    space = _space(db)
    t = await _create(db, space)
    await _update(db, t, status="done", wake_at=_iso(T0 + 10))

    clock.t = T0 + 11
    assert workflow.sweep_due(db) == 0
    ctx = _ctx(db, t)
    assert ctx["status"] == "done", "done to waiting is no transition of the workflow"
    assert ctx["wake_at"] == _iso(T0 + 10)
