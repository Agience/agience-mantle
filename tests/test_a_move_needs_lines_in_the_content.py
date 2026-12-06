"""A ``content_lines`` guard refuses a move until, for each pattern, some line of the artifact's text
content matches it: a ticket goes from review to open only with a ``Done when:`` line in its body.

Runs on a real node: real store, real sealing."""
from __future__ import annotations

import json

import pytest
from fastapi.responses import Response

from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers, workflow
from mantle.services.acting_principal import acting_as

from .test_a_type_s_workflow_guards_its_state import _auth, _refused, _req, _space, _status
from .test_there_is_no_promotion_state import USER, real_node

DRAFT = "application/vnd.example.draft-ticket+json"
FLOW = {
    "field": "status",
    "initial": "review",
    "states": {"review": {}, "open": {}},
    "transitions": [{"from": "review", "to": "open",
                     "guard": {"content_lines": ["^Done when:"]}}],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({DRAFT: {"content_type": DRAFT, "workflow": FLOW}})
    yield database
    type_offers.set_definitions({})


async def _create(db, space, content):
    with acting_as(USER, principal_type="user"):
        return (await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type=DRAFT,
                                                 context=json.dumps({"title": "t"}),
                                                 content=content)))["id"]


async def _update(db, artifact_id, content=None, **ctx):
    with acting_as(USER, principal_type="user"):
        return await artifacts.update_artifact(
            artifact_id=artifact_id, response=Response(), auth=_auth(), store_db=db, if_match=None,
            body=artifacts.UpdateArtifactRequest(
                context={"content_type": DRAFT, "title": "t", **ctx},
                **({"content": content} if content is not None else {})))


def test_the_guard_is_checked_when_the_type_is_defined():
    assert workflow.validate_workflow(FLOW) == []
    bad = {**FLOW, "transitions": [{"from": "review", "to": "open",
                                    "guard": {"content_lines": ["(unclosed"]}}]}
    assert any("content_lines" in p for p in workflow.validate_workflow(bad))


async def test_a_body_without_the_line_is_refused_and_one_with_it_moves(db):
    space = _space(db)
    t = await _create(db, space, "Steps: open it\nIt breaks.")
    await _refused(_update(db, t, status="open"), "content_lines", "^Done when:")
    assert _status(db, t) == "review"
    await _refused(_update(db, t, "Steps: open it\nnot Done when: here", status="open"),
                   "^Done when:")
    await _update(db, t, "Steps: open it\nDone when: it opens", status="open")
    assert _status(db, t) == "open"


async def test_a_body_already_holding_the_line_moves_without_rewriting_it(db):
    space = _space(db)
    t = await _create(db, space, "Done when: it opens")
    await _update(db, t, status="open")
    assert _status(db, t) == "open"
