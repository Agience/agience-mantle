"""A ``none_linked`` guard refuses a move while an artifact this one links to by a named edge is
still in one of the named states: an epic is done only once none of its children is live.

Runs on a real node: real store, real edges, real sealing."""
from __future__ import annotations

import json

import pytest
from fastapi.responses import Response

from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers, workflow
from mantle.services.acting_principal import acting_as

from .test_a_type_s_workflow_guards_its_state import (FLOW, TICKET, _auth, _create, _refused, _req,
                                                      _space, _status, _update)

from .test_there_is_no_promotion_state import USER, real_node

EPIC = "application/vnd.example.epic+json"
LIVE = ["open", "working", "waiting"]
EPIC_FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "done": {"closes": True}},
    "transitions": [{"from": "open", "to": "done",
                     "guard": {"none_linked": {"edge": "child", "states": LIVE}}}],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({TICKET: {"content_type": TICKET, "workflow": FLOW},
                                 EPIC: {"content_type": EPIC, "workflow": EPIC_FLOW}})
    yield database
    type_offers.set_definitions({})


async def _epic_with_children(db, n=2):
    space = _space(db)
    epic = (await _create(db, space, content_type=EPIC))["id"]
    children = [(await _create(db, space))["id"] for _ in range(n)]
    for child in children:
        with acting_as(USER, principal_type="user"):
            await artifacts.create_artifact(
                request=_req(), response=Response(), auth=_auth(), store_db=db,
                body=artifacts.CreateArtifactRequest(container_id=epic, source_artifact_id=child,
                                                     relationship="child"))
    return epic, children


async def _finish(db, ticket):
    await _update(db, ticket, status="working", assignee="sam")
    await _update(db, ticket, status="done", assignee="sam", resolution="fixed")


async def _move_epic(db, epic):
    await _update_as(db, epic, EPIC, status="done")


async def _update_as(db, artifact_id, content_type, **ctx):
    with acting_as(USER, principal_type="user"):
        return await artifacts.update_artifact(
            artifact_id=artifact_id, response=Response(), auth=_auth(), store_db=db, if_match=None,
            body=artifacts.UpdateArtifactRequest(context={"content_type": content_type, "title": "t",
                                                          **ctx}))


def test_the_guard_is_checked_when_the_type_is_defined():
    assert workflow.validate_workflow(EPIC_FLOW) == []
    bad = {**EPIC_FLOW, "transitions": [{"from": "open", "to": "done",
                                         "guard": {"none_linked": {"edge": "child"}}}]}
    assert any("none_linked" in p for p in workflow.validate_workflow(bad))


async def test_an_epic_is_done_only_once_no_child_is_live(db):
    epic, (first, second) = await _epic_with_children(db)
    await _refused(_move_epic(db, epic), "none_linked", "is linked by child and still open")
    await _finish(db, first)
    await _refused(_move_epic(db, epic), f"{second} is linked by child")   # the live one, not the done
    assert _status(db, epic) == "open"
    await _finish(db, second)
    await _move_epic(db, epic)
    assert _status(db, epic) == "done"


async def test_more_links_than_the_bound_are_refused_not_scanned(db, monkeypatch):
    epic, children = await _epic_with_children(db)
    for child in children:
        await _finish(db, child)
    monkeypatch.setattr(workflow, "LINKED_LIMIT", 1)
    await _refused(_move_epic(db, epic), "more than 1", "too many to check")
    assert _status(db, epic) == "open"
