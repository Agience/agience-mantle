"""A workflow ``stays`` rule writes its fields on an artifact that has stayed in a state, unchanged,
for a time.

The test type's rule marks a ticket ``aged`` once it has been open 60 seconds with no write. The
clock the workflow reads is the test's own, and the rule runs from the queue's lease sweep, as on a
node. It writes once per stay: again after a write in the state, or after the ticket leaves and
comes back, each once 60 quiet seconds have passed. A ticket already open when the type takes the
rule is armed from that moment. Runs on a real node:
real store, real light cone, real sealing."""
from __future__ import annotations

import json

import pytest
from fastapi.responses import Response
from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers, work_queue, workflow
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from .test_there_is_no_promotion_state import USER, real_node

TICKET = "application/vnd.example.aging-ticket+json"
WORKSPACE = "application/vnd.agience.workspace+json"
AGES = {"on": "stays", "stays": {"state": "open", "seconds": 60, "set": {"aged": "yes"}}}
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "working": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working"},
        {"from": "working", "to": "open"},
        {"from": "working", "to": "done"},
    ],
    "rules": [AGES],
}


class Clock:
    def __init__(self) -> None:
        self.t = 1_800_000_000.0

    def __call__(self) -> float:
        return self.t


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


async def _create(db, space) -> str:
    with acting_as(USER, principal_type="user"):
        made = await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type=TICKET,
                                                 context=json.dumps({"title": "t"}), content="x"))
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


def _sweep(db) -> None:
    work_queue.sweep(db)


def test_a_stays_rule_is_checked():
    assert workflow.validate_workflow(FLOW) == []
    bad = {**FLOW, "rules": [{"on": "stays", "stays": {"state": "gone", "seconds": 0, "set": {}, "x": 1}},
                             {"on": "stays", "wake": {}}]}
    problems = " | ".join(workflow.validate_workflow(bad))
    assert "stays.state is a state" in problems and "seconds above 0" in problems
    assert "stays.set names the fields" in problems and "unknown keys x" in problems
    assert "rules[1] is {on: stays" in problems
    assert "no state closes" not in " ".join(workflow.validate_workflow(
        {**FLOW, "states": {"open": {}, "working": {}, "done": {}}})), \
        "a stays rule alone needs no state that closes"


async def test_the_field_is_set_once_it_has_stayed_and_not_before_nor_twice_for_one_stay(db, clock):
    space = _space(db)
    t = await _create(db, space)

    clock.t += 59
    _sweep(db)
    assert "aged" not in _ctx(db, t), "written before the ticket had stayed 60 seconds"

    clock.t += 1
    _sweep(db)
    assert _ctx(db, t).get("aged") == "yes"
    assert _ctx(db, t).get("status") == "open"

    clock.t += 3600
    _sweep(db)
    assert _ctx(db, t).get("aged") == "yes"

    await _update(db, t, status="open")          # clears aged, stays open: a new stay
    clock.t += 59
    _sweep(db)
    assert "aged" not in _ctx(db, t), "the stay counted from before the last write"
    clock.t += 1
    _sweep(db)
    assert _ctx(db, t).get("aged") == "yes", "not written after 60 quiet seconds since the write"


async def test_it_is_set_again_after_the_artifact_leaves_the_state_and_comes_back(db, clock):
    space = _space(db)
    t = await _create(db, space)
    clock.t += 60
    _sweep(db)
    assert _ctx(db, t).get("aged") == "yes"

    await _update(db, t, status="working")
    clock.t += 600
    _sweep(db)
    assert "aged" not in _ctx(db, t), "written while the ticket was in another state"

    await _update(db, t, status="open")
    clock.t += 30
    _sweep(db)
    assert "aged" not in _ctx(db, t), "the stay counted from the first entry, not this one"
    clock.t += 30
    _sweep(db)
    assert _ctx(db, t).get("aged") == "yes", "not written again after coming back to the state"


async def test_a_ticket_already_in_the_state_when_the_rule_comes_is_armed_from_then(db, clock):
    type_offers.set_definitions({TICKET: {"content_type": TICKET,
                                          "workflow": {**FLOW, "rules": []}}})
    space = _space(db)
    t = await _create(db, space)
    clock.t += 3600
    _sweep(db)
    assert "aged" not in _ctx(db, t)

    type_offers.set_definitions({TICKET: {"content_type": TICKET, "workflow": FLOW}})
    type_offers._arm_stays(db, [TICKET])
    type_offers._arm_stays(db, [TICKET])        # a second load arms nothing again
    clock.t += 59
    _sweep(db)
    assert "aged" not in _ctx(db, t), "armed from when it entered, which is not recorded"
    clock.t += 1
    _sweep(db)
    assert _ctx(db, t).get("aged") == "yes"
