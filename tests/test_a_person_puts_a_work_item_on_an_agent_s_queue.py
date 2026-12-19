"""A person puts a work item on an agent's queue through the API, and the agent works it.

The platform's Work item type (`application/vnd.agience.work-item+json`, Seraph's) declares a
workflow whose `queue` is its own `state`: pending while it waits, claimed while held, done once
settled. A Work item made with `POST /artifacts` in a collection is on that collection's queue at
once: `POST /{collection}/claim` takes it under a lease and `POST /{item}/settle` finishes it, done
or failed back to pending. The type is read from Chorus beside this tree when it is there, so the
test holds the shipped definition; otherwise from the same definition written here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.responses import Response

from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_card_shared_alone_opens_for_its_reader import _auth, _req
from . import test_a_card_shared_alone_opens_for_its_reader as _card
from .test_there_is_no_promotion_state import USER

#: The card test's node: a real store with the light-cone verifier.
db = _card.db

ITEM = "application/vnd.agience.work-item+json"
COLLECTION = "application/vnd.agience.collection+json"
WORKSPACE = "application/vnd.agience.workspace+json"
_SHIPPED = (Path(__file__).resolve().parents[2] / "agience-chorus" / "src" / "agience_chorus" /
            "seraph" / "ui" / "application" / "vnd.agience.work-item+json" / "type.json")
_WRITTEN = {
    "content_type": ITEM,
    "workflow": {
        "field": "state", "initial": "pending",
        "states": {"pending": {}, "claimed": {}, "done": {"closes": True}},
        "transitions": [{"from": "pending", "to": "claimed"}, {"from": "claimed", "to": "pending"},
                        {"from": "claimed", "to": "done"}],
        "queue": {"open": "pending", "held": "claimed", "done": "done"},
    },
}


def _definition() -> dict:
    return json.loads(_SHIPPED.read_text(encoding="utf-8")) if _SHIPPED.is_file() else _WRITTEN


@pytest.fixture
def work_item_type():
    from mantle.services import workflow
    definition = _definition()
    assert workflow.validate_workflow(definition["workflow"]) == [], "the Work item's workflow is valid"
    type_offers.set_definitions({ITEM: definition})
    yield definition
    type_offers.set_definitions({})


def _context(doc) -> dict:
    c = doc.get("context") or "{}"
    return json.loads(c) if isinstance(c, str) else c


async def _queue(db):
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type=WORKSPACE, name="Desk").id
        made = await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(USER), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=home, content_type=COLLECTION,
                                                 name="Agent queue"))
    return made["id"]


async def _put(db, queue, title):
    with acting_as(USER, principal_type="user"):
        return await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(USER), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=queue, content_type=ITEM,
                                                 context=json.dumps({"title": title})))


async def _claim(db, queue):
    with acting_as(USER, principal_type="user"):
        return await artifacts.claim_next(artifact_id=queue, response=Response(),
                                          auth=_auth(USER), store_db=db, runtime="agent-1")


async def _settle(db, item, outcome, result=None):
    with acting_as(USER, principal_type="user"):
        return await artifacts.settle_claim(
            artifact_id=item, body=artifacts.QueueSettle(outcome=outcome, result=result),
            response=Response(), auth=_auth(USER), store_db=db, runtime="agent-1")


async def test_a_work_item_put_in_a_collection_is_claimed_and_settled_done(db, work_item_type):
    queue = await _queue(db)
    item = await _put(db, queue, "Summarise the call")
    assert _context(item).get("state") == "pending", "a new Work item waits on its queue"

    got = await _claim(db, queue)
    assert got["artifact"]["id"] == item["id"]
    assert _context(got["artifact"])["state"] == "claimed" and got["lease"]

    done = await _settle(db, item["id"], "done", result={"summary": "three decisions"})
    assert _context(done["artifact"])["state"] == "done"
    nothing = await _claim(db, queue)
    assert getattr(nothing, "status_code", None) == 204, "a done item is off the queue"


async def test_a_failed_item_goes_back_to_pending_and_is_claimed_again(db, work_item_type):
    queue = await _queue(db)
    item = await _put(db, queue, "Draft the reply")
    await _claim(db, queue)
    failed = await _settle(db, item["id"], "failed", result={"error": "timed out"})
    assert _context(failed["artifact"])["state"] == "pending"
    again = await _claim(db, queue)
    assert again["artifact"]["id"] == item["id"]


@pytest.mark.parametrize("verb", ["claim", "lease", "release", "settle"])
def test_an_agent_on_a_key_may_work_its_queue(verb):
    # An agent's token (a Key) is held to AGENT_ROUTES: without settle it claimed an item and could not finish it.
    from mantle.services.dependencies import AGENT_ROUTES
    path = f"/artifacts/0b8e6c1e-2f4a-4c55-9a1e-3d2f0c9b7a10/{verb}"
    assert any(m == "POST" and rx.match(path) for m, rx in AGENT_ROUTES)
