"""A ``closes`` rule gives a waiter back to the holder it had: when what it waits on closes, the
waiter moves to the rule's state with ``held_by`` restored from ``waited_by``, the field kept when
it began waiting. A waiter with nothing kept goes to its queue's open state. A close by the queue
(a claim settled done) wakes it as a close by PATCH does. Runs on a real node."""
from __future__ import annotations

import json

import pytest
from fastapi.responses import Response

from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers, workflow
from mantle.services.acting_principal import acting_as

from .test_a_type_s_workflow_guards_its_state import _auth, _req, _space
from .test_there_is_no_promotion_state import USER, real_node

ITEM = "application/vnd.example.held-item+json"
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "working": {}, "waiting": {}, "done": {"closes": True}},
    "transitions": [
        {"from": ["open", "waiting"], "to": "working"},
        {"from": ["working", "waiting"], "to": "open"},
        {"from": "working", "to": "done"},
        {"from": "working", "to": "waiting"},
    ],
    "queue": {"open": "open", "held": "working", "done": "done"},
    "rules": [{"on": "closes", "wake": {"edge": "waits-on", "set": {"status": "working"},
                                        "restore": {"held_by": "waited_by"}}}],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "workflow": FLOW}})
    yield database
    type_offers.set_definitions({})


async def _create(db, space, **ctx):
    with acting_as(USER, principal_type="user"):
        return (await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=space, content_type=ITEM,
                                                 context=json.dumps({"title": "t", **ctx}),
                                                 content="x")))["id"]


async def _update(db, artifact_id, **ctx):
    with acting_as(USER, principal_type="user"):
        await artifacts.update_artifact(
            artifact_id=artifact_id, response=Response(), auth=_auth(), store_db=db, if_match=None,
            body=artifacts.UpdateArtifactRequest(context={"content_type": ITEM, "title": "t", **ctx}))


async def _waits_on(db, waiter, blocker):
    with acting_as(USER, principal_type="user"):
        await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=waiter, source_artifact_id=blocker,
                                                 relationship="waits-on"))


def _ctx(db, artifact_id):
    from mantle.db import backend as store
    with acting_as(USER, principal_type="user"):
        ctx = store.get_artifact(db, artifact_id).context
    return json.loads(ctx) if isinstance(ctx, str) else dict(ctx)


async def _parked(db, space, blocker, kept):
    item = await _create(db, space)
    await _update(db, item, status="working", held_by="dev-1")
    await _update(db, item, status="waiting", held_by="", waited_by=kept)
    await _waits_on(db, item, blocker)
    return item


async def test_a_waiter_returns_to_the_holder_it_kept_when_its_blocker_closes(db):
    space = _space(db)
    blocker = await _create(db, space)
    item = await _parked(db, space, blocker, "dev-1")
    await _update(db, blocker, status="working")
    assert _ctx(db, item)["status"] == "waiting", "only a close wakes it"
    await _update(db, blocker, status="done")
    ctx = _ctx(db, item)
    assert ctx["status"] == "working" and ctx["held_by"] == "dev-1"
    assert not ctx.get("waited_by"), "the kept field is spent"


async def test_a_waiter_with_nothing_kept_goes_to_the_open_state(db):
    space = _space(db)
    blocker = await _create(db, space)
    item = await _parked(db, space, blocker, "")
    await _update(db, blocker, status="working")
    await _update(db, blocker, status="done")
    ctx = _ctx(db, item)
    assert ctx["status"] == "open" and not ctx.get("held_by")



async def test_a_blocker_settled_done_through_its_queue_wakes_its_waiter_as_a_patch_does(db):
    from mantle.services import work_queue
    space = _space(db)
    blocker = await _create(db, space)
    item = await _parked(db, space, blocker, "dev-1")
    with acting_as(USER, principal_type="user"):
        work_queue.claim_item(db, _auth(), space, blocker)
        assert _ctx(db, item)["status"] == "waiting", "only a close wakes it"
        work_queue.settle(db, _auth(), blocker, "done")
    assert _ctx(db, blocker)["status"] == "done"
    ctx = _ctx(db, item)
    assert ctx["status"] == "working" and ctx["held_by"] == "dev-1"

def test_a_rule_that_restores_needs_a_queue_and_a_field_map():
    no_queue = {k: v for k, v in FLOW.items() if k != "queue"}
    assert any("needs a queue" in p for p in workflow.validate_workflow(no_queue))
    bad = json.loads(json.dumps(FLOW))
    bad["rules"][0]["wake"]["restore"] = {"held_by": ""}
    assert any("restore maps" in p for p in workflow.validate_workflow(bad))
    bad["rules"][0]["wake"]["restore"] = {"held_by": "waited_by"}
    bad["rules"][0]["wake"]["also"] = 1
    assert any("unknown keys also" in p for p in workflow.validate_workflow(bad))
    assert workflow.validate_workflow(FLOW) == []
