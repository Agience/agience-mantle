"""A type that declares a workflow moves its state only by a transition whose guard holds, through
the REST handler and MCP alike, and a rule wakes what waits on an artifact when it closes.

The test type has four states and three guards: a field it needs, a pattern a field matches, and
a role the mover holds. Runs on a real node: real store, real light cone, real sealing."""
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

from .test_there_is_no_promotion_state import OTHER, USER, real_node

TICKET = "application/vnd.example.ticket+json"
URGENT = "application/vnd.example.urgent-ticket+json"
WORKSPACE = "application/vnd.agience.workspace+json"
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "working": {}, "waiting": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working", "guard": {"required": ["assignee"]}},
        {"from": "working", "to": "done", "guard": {"matches": {"resolution": "^(fixed|wont-do)$"}}},
        {"from": ["open", "working"], "to": "waiting", "guard": {"grant": "editor"}},
        {"from": ["waiting", "working"], "to": "open"},
    ],
    "rules": [{"on": "closes", "wake": {"edge": "waits-on", "set": {"status": "open"}}}],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({TICKET: {"content_type": TICKET, "workflow": FLOW},
                                 URGENT: {"content_type": URGENT, "inherits": [TICKET]}})
    yield database
    type_offers.set_definitions({})


def _auth(user=USER):
    return AuthContext(principal_id=user, principal_type="user", user_id=user)


def _req():
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts", "query_string": b""})


async def _create(db, space, user=USER, content_type=TICKET, **ctx):
    with acting_as(user, principal_type="user"):
        return await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(user), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type=content_type,
                                                 context=json.dumps({"title": "t", **ctx}), content="x"))


async def _update(db, artifact_id, user=USER, **ctx):
    with acting_as(user, principal_type="user"):
        return await artifacts.update_artifact(
            artifact_id=artifact_id, response=Response(), auth=_auth(user), store_db=db, if_match=None,
            body=artifacts.UpdateArtifactRequest(context={"content_type": TICKET, "title": "t", **ctx}))


def _status(db, artifact_id):
    from mantle.db import backend as store
    with acting_as(USER, principal_type="user"):
        ctx = store.get_artifact(db, artifact_id).context
    return (json.loads(ctx) if isinstance(ctx, str) else dict(ctx)).get("status")


async def _refused(call, *words):
    with pytest.raises(HTTPException) as e:
        await call
    assert e.value.status_code == 409, e.value.detail
    for w in words:
        assert w in str(e.value.detail), e.value.detail


def _space(db):
    with acting_as(USER, principal_type="user"):
        return ws.create_container(db, USER, content_type=WORKSPACE, name="Board").id


def test_the_definition_is_checked():
    assert workflow.validate_workflow(FLOW) == []
    bad = {**FLOW, "initial": "nowhere", "transitions": [{"from": "open", "to": "gone", "guard": {"x": 1}}]}
    problems = " | ".join(workflow.validate_workflow(bad))
    assert "initial" in problems and ".to is a state" in problems and "unknown keys x" in problems


async def test_a_create_starts_in_the_initial_state_and_no_other(db):
    space = _space(db)
    made = await _create(db, space)
    assert _status(db, made["id"]) == "open"
    await _refused(_create(db, space, status="working"), "starts in 'open'")
    child = await _create(db, space, content_type=URGENT)
    assert _status(db, child["id"]) == "open", "a child type keeps its parent's workflow"


async def test_the_api_refuses_a_move_no_transition_allows_or_whose_guard_fails(db):
    space = _space(db)
    t = (await _create(db, space))["id"]
    await _refused(_update(db, t, status="done"), "no transition", "'open' to 'done'")
    await _refused(_update(db, t, status="working"), "it needs assignee")
    await _update(db, t, status="working", assignee="sam")
    assert _status(db, t) == "working"
    await _refused(_update(db, t, status="done", assignee="sam", resolution="maybe"),
                   "resolution must match")
    await _update(db, t, status="done", assignee="sam", resolution="fixed")
    assert _status(db, t) == "done"


async def test_a_write_that_leaves_the_state_out_keeps_it(db):
    space = _space(db)
    t = (await _create(db, space))["id"]
    await _update(db, t, title="renamed")
    assert _status(db, t) == "open"


async def test_mcp_meets_the_same_refusal(db):
    from mantle.routers import mcp_router as mcp
    space = _space(db)
    t = (await _create(db, space))["id"]
    args = {"artifact_id": t, "context": {"content_type": TICKET, "title": "t", "status": "done"}}
    with acting_as(USER, principal_type="user"):
        await _refused(mcp._call_tool("update_artifact", args, auth=_auth(), store_db=db, request=_req()),
                       "no transition")
    assert _status(db, t) == "open"


async def test_a_role_guard_refuses_a_mover_without_the_role(db):
    """OTHER may read and update in the space but does not hold the editor role, so the move the
    role guards is refused to OTHER and allowed to the owner."""
    import uuid

    from mantle.attenuation import ACTIONS
    from mantle.db import lattice_api as la
    from mantle.entities.grant import Grant
    space = _space(db)
    t = (await _create(db, space))["id"]
    with acting_as(USER, principal_type="user"):
        la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=space, grantee_type="user",
                                  grantee_id=OTHER, granted_by=USER, effect="allow", state=Grant.STATE_ACTIVE,
                                  **{f"can_{a}": a in ("read", "update") for a in ACTIONS}))
    await _refused(_update(db, t, user=OTHER, status="waiting"), "takes the editor role")
    assert _status(db, t) == "open"
    await _update(db, t, status="waiting")
    assert _status(db, t) == "waiting", "the owner holds the editor role"


async def test_a_waiter_goes_back_to_open_when_what_it_waits_on_closes(db):
    space = _space(db)
    blocker = (await _create(db, space))["id"]
    waiter = (await _create(db, space))["id"]
    unrelated = (await _create(db, space))["id"]
    await _update(db, waiter, status="waiting")
    await _update(db, unrelated, status="waiting")
    with acting_as(USER, principal_type="user"):
        await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=waiter, source_artifact_id=blocker,
                                                 relationship="waits-on"))
    await _update(db, blocker, status="working", assignee="sam")
    assert _status(db, waiter) == "waiting", "only a close wakes it"
    await _update(db, blocker, status="done", assignee="sam", resolution="fixed")
    assert _status(db, waiter) == "open"
    assert _status(db, unrelated) == "waiting", "what does not wait on it stays"
