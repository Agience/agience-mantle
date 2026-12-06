"""A transition guarded by ``holder: FIELD`` is made only by the principal that FIELD names in the
artifact's context as stored: another principal with the same grants is refused 409 naming the guard,
a write cannot name a new holder and move in one step, and a rule's own write is not held to it.
Runs on a real node: real store, real light cone, real sealing."""
from __future__ import annotations

import json
import uuid

import pytest
from fastapi import HTTPException
from fastapi.responses import Response
from starlette.requests import Request

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers, workflow
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from .test_there_is_no_promotion_state import OTHER, USER, real_node

ITEM = "application/vnd.example.held-item+json"
WORKSPACE = "application/vnd.agience.workspace+json"
#: A third principal, granted exactly what OTHER is granted.
THIRD = str(uuid.UUID(int=0x5307))
FLOW = {
    "field": "state",
    "initial": "open",
    "states": {"open": {}, "working": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working", "guard": {"required": ["claimed_by"]}},
        {"from": "working", "to": "done", "guard": {"holder": "claimed_by"}},
    ],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "workflow": FLOW}})
    yield database
    type_offers.set_definitions({})


def _auth(user):
    return AuthContext(principal_id=user, principal_type="user", user_id=user)


def _req():
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts", "query_string": b""})


async def _update(db, artifact_id, user, **ctx):
    with acting_as(user, principal_type="user"):
        return await artifacts.update_artifact(
            artifact_id=artifact_id, response=Response(), auth=_auth(user), store_db=db, if_match=None,
            body=artifacts.UpdateArtifactRequest(context={"content_type": ITEM, "title": "t", **ctx}))


def _state(db, artifact_id):
    from mantle.db import backend as store
    with acting_as(USER, principal_type="user"):
        ctx = store.get_artifact(db, artifact_id).context
    return (json.loads(ctx) if isinstance(ctx, str) else dict(ctx)).get("state")


async def _refused(call, *words):
    with pytest.raises(HTTPException) as e:
        await call
    assert e.value.status_code == 409, e.value.detail
    for w in words:
        assert w in str(e.value.detail), e.value.detail


async def _held_item(db, holder):
    """An item in a space OTHER and THIRD may both read and update, claimed by holder."""
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type=WORKSPACE, name="Queue").id
        for who in (OTHER, THIRD):
            la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=space, grantee_type="user",
                                      grantee_id=who, granted_by=USER, effect="allow", state=Grant.STATE_ACTIVE,
                                      **{f"can_{a}": True for a in ACTIONS}))
        made = await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(USER), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type=ITEM,
                                                 context=json.dumps({"title": "t"}), content="x"))
    await _update(db, made["id"], USER, state="working", claimed_by=holder)
    assert _state(db, made["id"]) == "working"
    return made["id"]


def test_the_holder_guard_is_checked_in_the_definition():
    assert workflow.validate_workflow(FLOW) == []
    bad = {**FLOW, "transitions": [{"from": "open", "to": "done", "guard": {"holder": ""}}]}
    assert "guard.holder names a field" in " | ".join(workflow.validate_workflow(bad))


async def test_only_the_holder_moves_it_and_the_same_grants_are_not_enough(db):
    t = await _held_item(db, OTHER)
    await _refused(_update(db, t, THIRD, state="done", claimed_by=OTHER), "only the holder named in claimed_by")
    await _refused(_update(db, t, USER, state="done", claimed_by=OTHER), "only the holder named in claimed_by")
    assert _state(db, t) == "working"
    await _update(db, t, OTHER, state="done", claimed_by=OTHER)
    assert _state(db, t) == "done"


async def test_a_write_that_names_itself_holder_does_not_move_in_the_same_step(db):
    t = await _held_item(db, OTHER)
    await _refused(_update(db, t, THIRD, state="done", claimed_by=THIRD), "only the holder named in claimed_by")
    assert _state(db, t) == "working"


async def test_a_rule_s_own_write_is_not_held_to_it(db):
    t = await _held_item(db, OTHER)
    with workflow.by_rule():
        await _update(db, t, THIRD, state="done", claimed_by=OTHER)
    assert _state(db, t) == "done"
