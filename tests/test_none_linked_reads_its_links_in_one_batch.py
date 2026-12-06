"""A ``none_linked`` guard reads the states of the items it links to in one batched read, from
their contexts as stored, opening none of them, and resolves each linked type's workflow once.

A queued type keeps its state field in the clear, so the guard needs no key to read it. Runs on a
real node, with counters on the store's reads, on decryption and on workflow resolution."""
from __future__ import annotations

import json

import pytest
from fastapi.responses import Response

from mantle.db import doc_boundary
from mantle.routers import artifacts_router as artifacts
from mantle.services import type_offers, workflow
from mantle.services.acting_principal import acting_as

from .test_a_type_s_workflow_guards_its_state import _auth, _create, _refused, _req, _space, _status, _update
from .test_there_is_no_promotion_state import USER, real_node

TICKET = "application/vnd.example.ticket+json"
N = 12
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "working": {}, "review": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working"},
        {"from": "working", "to": "open"},
        {"from": "working", "to": "done"},
        {"from": "working", "to": "review", "guard": {"none_linked": {"edge": "waits-on", "states": ["open", "working"]}}},
    ],
    "queue": {"open": "open", "held": "working", "done": "done"},
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({TICKET: {"content_type": TICKET, "workflow": FLOW}})
    yield database
    type_offers.set_definitions({})


async def _link(db, item, other):
    with acting_as(USER, principal_type="user"):
        await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=item, source_artifact_id=other,
                                                 relationship="waits-on"))


async def test_n_links_cost_one_read_no_decrypt_and_one_resolution(db, monkeypatch):
    space = _space(db)
    item = (await _create(db, space))["id"]
    linked = [(await _create(db, space))["id"] for _ in range(N)]
    for other in linked:
        await _link(db, item, other)
    await _update(db, item, status="working")

    counts = {"get_artifact": 0, "get_many": 0, "decrypt": 0, "flow": 0}
    store = db.artifacts
    real_get, real_many = store.get_artifact, store.get_many
    real_decrypt, real_flow = doc_boundary.decrypt_artifact_content, workflow._flow_for
    real_linked = workflow._linked_live

    def counting_linked(*a, **k):
        def get_artifact(aid, *x, **y):
            counts["get_artifact"] += aid in linked
            return real_get(aid, *x, **y)

        def get_many(ids, *x, **y):
            counts["get_many"] += 1
            return real_many(ids, *x, **y)

        def decrypt(doc, *x, **y):
            counts["decrypt"] += str(doc.get("id")) in linked
            return real_decrypt(doc, *x, **y)

        def flow(db_, entity, ct):
            counts["flow"] += str(getattr(entity, "id", "")) in linked
            return real_flow(db_, entity, ct)

        with monkeypatch.context() as m:
            m.setattr(store, "get_artifact", get_artifact)
            m.setattr(store, "get_many", get_many)
            m.setattr(doc_boundary, "decrypt_artifact_content", decrypt)
            m.setattr(workflow, "_flow_for", flow)
            return real_linked(*a, **k)

    monkeypatch.setattr(workflow, "_linked_live", counting_linked)
    assert workflow.validate_workflow(FLOW) == []
    await _refused(_update(db, item, status="review"), "none_linked", "still open")
    assert counts == {"get_artifact": 0, "get_many": 1, "decrypt": 0, "flow": 1}, counts

    # Once every linked item is done, the move is made, and every one of the N was read: still
    # one batched read, no decryption and one resolution.
    for other in linked:
        await _update(db, other, status="working")
        await _update(db, other, status="done")
    counts.update(dict.fromkeys(counts, 0))
    await _update(db, item, status="review")
    assert _status(db, item) == "review"
    assert counts == {"get_artifact": 0, "get_many": 1, "decrypt": 0, "flow": 1}, counts
