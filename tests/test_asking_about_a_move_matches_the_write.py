"""`POST /artifacts/{id}/move-check` answers whether a workflow move would be allowed, and the refusal
the write would answer when not, with nothing written and no event.

Every transition of one guarded type is asked about and then written, as the same principal with the
same context: once with its guard holding and once with it failing, for each guard key, plus a move
with no guard and a move no transition allows. The ask's verdict is the write's, refusal text and
status included, and the store is the same after each ask as before it. Runs on a real node.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import pytest
from fastapi import HTTPException
from fastapi.responses import Response
from starlette.requests import Request

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from .test_there_is_no_promotion_state import OTHER, USER, real_node

ITEM = "application/vnd.example.asked-item+json"
WORKSPACE = "application/vnd.agience.workspace+json"
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {s: {} for s in ("open", "req", "mat", "grt", "hld", "win", "cnt", "lnk", "free")}
              | {"done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "req", "guard": {"required": ["assignee"]}},
        {"from": "open", "to": "mat", "guard": {"matches": {"assignee": "^sam$"}}},
        {"from": "open", "to": "grt", "guard": {"grant": "editor"}},
        {"from": "open", "to": "hld", "guard": {"holder": "claimed_by"}},
        {"from": "open", "to": "win", "guard": {"within": {"field": "claimed_at", "seconds": 3600}}},
        {"from": "open", "to": "cnt", "guard": {"content_lines": ["^Done:"]}},
        {"from": "open", "to": "lnk", "guard": {"none_linked": {"edge": "waits-on", "states": ["open"]}}},
        {"from": "open", "to": "free"},
    ],
}
NOW = datetime.now(timezone.utc).isoformat()

#: (name, to, who, context the item is made with, content, linked to an open item, allowed).
CASES = [
    ("required holds", "req", USER, {"assignee": "kim"}, "x", False, True),
    ("required fails", "req", USER, {}, "x", False, False),
    ("matches holds", "mat", USER, {"assignee": "sam"}, "x", False, True),
    ("matches fails", "mat", USER, {"assignee": "kim"}, "x", False, False),
    ("grant holds", "grt", USER, {}, "x", False, True),
    ("grant fails", "grt", OTHER, {}, "x", False, False),
    ("holder holds", "hld", OTHER, {"claimed_by": OTHER}, "x", False, True),
    ("holder fails", "hld", USER, {"claimed_by": OTHER}, "x", False, False),
    ("within holds", "win", USER, {"claimed_at": NOW}, "x", False, True),
    ("within fails", "win", USER, {"claimed_at": "2000-01-01T00:00:00Z"}, "x", False, False),
    ("content_lines holds", "cnt", USER, {}, "Done: yes", False, True),
    ("content_lines fails", "cnt", USER, {}, "not yet", False, False),
    ("none_linked holds", "lnk", USER, {}, "x", False, True),
    ("none_linked fails", "lnk", USER, {}, "x", True, False),
    ("no guard", "free", OTHER, {}, "x", False, True),
    ("no transition", "done", USER, {}, "x", False, False),
]


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "workflow": FLOW}})
    events = []
    monkeypatch.setattr(ws, "_emit_event", lambda *a, **k: events.append(a))
    database.events_seen = events
    yield database
    type_offers.set_definitions({})


def _auth(user):
    return AuthContext(principal_id=user, principal_type="user", user_id=user)


def _req():
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts", "query_string": b""})


def _space(db):
    """A space OTHER may read and update in, without the editor role."""
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type=WORKSPACE, name="Queue").id
        la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=space, grantee_type="user",
                                  grantee_id=OTHER, granted_by=USER, effect="allow", state=Grant.STATE_ACTIVE,
                                  **{f"can_{a}": a in ("read", "update") for a in ACTIONS}))
    return space


async def _create(db, space, ctx, content):
    with acting_as(USER, principal_type="user"):
        return (await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(USER), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type=ITEM,
                                                 context=json.dumps({"title": "t", **ctx}), content=content)))["id"]


async def _link(db, item, other):
    with acting_as(USER, principal_type="user"):
        await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(USER), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=item, source_artifact_id=other,
                                                 relationship="waits-on"))


def _snapshot(db, item):
    raw = db.artifacts.get_artifact(item)
    return json.dumps(raw, sort_keys=True, default=str), len(db.graph.edges_of(item, direction="out") or [])


async def _ask(db, item, who, ctx, to):
    with acting_as(who, principal_type="user"):
        return await artifacts.move_check(
            artifact_id=item, auth=_auth(who), store_db=db,
            body=artifacts.MoveCheckRequest(to=to, context={"content_type": ITEM, "title": "t", **ctx}))


async def _write(db, item, who, ctx, to):
    """The write's verdict: (allowed, refusal, status)."""
    try:
        with acting_as(who, principal_type="user"):
            await artifacts.update_artifact(
                artifact_id=item, response=Response(), auth=_auth(who), store_db=db, if_match=None,
                body=artifacts.UpdateArtifactRequest(
                    context={"content_type": ITEM, "title": "t", **ctx, "status": to}))
    except HTTPException as e:
        return False, str(e.detail), e.status_code
    return True, None, None


@pytest.mark.parametrize("name,to,who,ctx,content,linked,allowed", CASES, ids=[c[0] for c in CASES])
async def test_the_ask_answers_what_the_write_does_and_writes_nothing(db, name, to, who, ctx, content,
                                                                      linked, allowed):
    space = _space(db)
    item = await _create(db, space, ctx, content)
    if linked:
        await _link(db, item, await _create(db, space, {}, "x"))
    before, seen = _snapshot(db, item), len(db.events_seen)

    asked = await _ask(db, item, who, ctx, to)

    assert _snapshot(db, item) == before, "the ask changed the store"
    assert len(db.events_seen) == seen, "the ask sent an event"
    assert asked["field"] == "status" and asked["current"] == "open" and asked["to"] == to
    verdict = await _write(db, item, who, ctx, to)
    assert (asked["allowed"], asked["reason"], asked["status"]) == verdict
    assert asked["allowed"] is allowed, asked


async def test_the_ask_carries_content_the_write_would_send(db):
    item = await _create(db, _space(db), {}, "not yet")
    with acting_as(USER, principal_type="user"):
        asked = await artifacts.move_check(
            artifact_id=item, auth=_auth(USER), store_db=db,
            body=artifacts.MoveCheckRequest(to="cnt", content="Done: now"))
    assert asked["allowed"] is True, asked


async def test_a_type_with_no_workflow_has_nothing_to_guard(db):
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type=WORKSPACE, name="Plain").id
        made = await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(USER), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type="text/plain",
                                                 context=json.dumps({"title": "t"}), content="x"))
        asked = await artifacts.move_check(artifact_id=made["id"], auth=_auth(USER), store_db=db,
                                           body=artifacts.MoveCheckRequest(to="anything"))
    assert asked == {"allowed": True, "field": None, "current": None, "to": "anything",
                     "reason": None, "status": None}


async def test_the_ask_needs_what_the_write_needs(db):
    item = await _create(db, _space(db), {}, "x")
    stranger = str(uuid.UUID(int=0x5330))
    with pytest.raises(HTTPException) as e, acting_as(stranger, principal_type="user"):
        await artifacts.move_check(artifact_id=item, auth=_auth(stranger), store_db=db,
                                   body=artifacts.MoveCheckRequest(to="free"))
    assert e.value.status_code in (403, 404)
