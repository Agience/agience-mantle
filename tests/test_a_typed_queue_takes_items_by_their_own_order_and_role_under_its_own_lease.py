"""A type's workflow queue may name how its items are taken, from the items themselves.

``order`` (``{"field", "values"}``) takes the items by a field of their context, its values first to
last: priority ``P0`` before ``P1``, and an item whose value the order does not list after every
one that it does. ``filter`` names the context fields a claimer may narrow a claim by (``where``),
such as the item's role; it grants nothing, so who may claim is decided by the grants as before.
``lease_s`` sets how long a claim on the type's items lasts, in place of the server's lease. The
order and filter fields stay unsealed, as the state field does, since the store reads them, and a
type reordered after its items were written reorders them. Over MCP alone a caller claims the top
item of a role, claims one named item, and holds it past the server's lease.
"""
from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi import HTTPException

from mantle.db import doc_boundary
from mantle.routers import mcp_router
from mantle.services import type_offers, workflow
from mantle.services import work_queue as wq

from .test_a_type_s_own_state_field_is_its_queue_status import FLOW, QUEUE, TICKET, _auth, _row
from .test_a_type_s_own_state_field_is_its_queue_status import db as _base_db  # noqa: F401

PRIORITIES = ["P0", "P1", "P2", "P3", "P4"]
BOARD = {**FLOW, "queue": {**FLOW["queue"], "order": {"field": "priority", "values": PRIORITIES},
                           "filter": ["role"], "lease_s": 3600}}

#: Each item: its priority and its role, written in this order (so oldest first).
ITEMS = {"w-1": ("P2", "dev"), "w-2": (None, "dev"), "w-3": ("P0", "ops"), "w-4": ("P1", "dev"),
         "w-5": ("P0", "dev")}


def _item(db, aid, priority, role):
    ctx = {"content_type": TICKET, "title": aid, "state": "open", "role": role}
    if priority:
        ctx["priority"] = priority
    db.artifacts.put_artifact({
        "id": aid, "content_type": TICKET, "collection_id": QUEUE, "state": "live",
        "created_time": "2026-12-02T00:00:0%sZ" % aid[-1], "context": json.dumps(ctx)})
    from mantle.db import lattice_api as store
    store.add_artifact_to_collection(db, QUEUE, aid)


@pytest.fixture
def db(_base_db):  # noqa: F811
    type_offers.set_definitions({TICKET: {"workflow": BOARD}})
    for aid in ("t-0", "t-1", "t-2"):                 # the base queue's items: drop them
        _base_db.artifacts.put_artifact({**_base_db.artifacts.get_artifact(aid), "state": "archived"})
    for aid, (priority, role) in ITEMS.items():
        _item(_base_db, aid, priority, role)
    return _base_db


def _drain(db, user, **where):
    taken = []
    while (got := wq.claim(db, _auth(user), QUEUE, where=where or None)) is not None:
        taken.append(got["artifact"]["id"])
    return taken


def test_the_queue_order_takes_p0_first_by_the_items_own_priority(db):
    assert _drain(db, "alice") == ["w-3", "w-5", "w-4", "w-1", "w-2"]


def test_where_narrows_a_claim_to_the_items_role(db):
    assert _drain(db, "alice", role="dev") == ["w-5", "w-4", "w-1", "w-2"]
    assert _row(db, "w-3") == "pending", "an item of another role is left on the queue"
    assert _drain(db, "bob", role="ops") == ["w-3"]
    with pytest.raises(HTTPException) as e:
        wq.claim(db, _auth("bob"), QUEUE, where={"bad field": "x"})
    assert e.value.status_code == 422


def test_a_queue_lease_holds_past_the_server_lease(db, monkeypatch):
    monkeypatch.setenv("AGIENCE_LEASE_RENEW_S", "0.05")
    monkeypatch.setenv("AGIENCE_LEASE_FACTOR", "2")
    got = wq.claim(db, _auth("alice"), QUEUE)
    time.sleep(0.25)                                  # past the server's 0.1 s lease
    assert wq.sweep(db) == []
    assert _row(db, got["artifact"]["id"]) == "claimed"
    assert got["lease"]["renew_every_s"] == 1800.0, "the queue's lease over the lease factor"
    began, ends = got["lease"]["claimed_at"], got["lease"]["lease_ends"]
    from datetime import datetime
    assert (datetime.fromisoformat(ends) - datetime.fromisoformat(began)).total_seconds() == 3600
    wq.renew(db, _auth("alice"), got["artifact"]["id"])
    type_offers.set_definitions({TICKET: {"workflow": {**BOARD, "queue": FLOW["queue"]}}})
    time.sleep(0.25)
    assert [r["id"] for r in wq.sweep(db)] == [got["artifact"]["id"]], "the server's lease again"


def test_a_reordered_type_reorders_the_items_already_written(db):
    type_offers.set_definitions({TICKET: {"workflow": {**BOARD, "queue": {
        **BOARD["queue"], "order": {"field": "priority", "values": list(reversed(PRIORITIES))}}}}})
    db.artifacts.resync_tasks(TICKET)
    assert _drain(db, "alice", role="dev") == ["w-1", "w-4", "w-5", "w-2"]


def test_the_order_and_filter_fields_stay_unsealed():
    type_offers.set_definitions({TICKET: {"workflow": BOARD}})
    try:
        ctx = {"content_type": TICKET, "title": "x", "state": "open", "priority": "P1",
               "role": "dev", "secret": "s"}
        sealed = doc_boundary.sealable_keys({"content_type": TICKET}, ctx)
        assert "secret" in sealed and not {"state", "priority", "role"} & set(sealed)
    finally:
        type_offers.set_definitions({})


@pytest.mark.parametrize("key, bad, problem", [
    ("order", {"field": "priority"}, "workflow.queue.order is {field, values}"),
    ("order", {"field": "priority", "values": ["P0", "P0"]}, "workflow.queue.order is {field, values}"),
    ("order", {"field": "a b", "values": ["P0"]}, "workflow.queue.order is {field, values}"),
    ("filter", "role", "workflow.queue.filter is a list of field names"),
    ("filter", ["$.x"], "workflow.queue.filter is a list of field names"),
    ("lease_s", 0, "workflow.queue.lease_s is a number of seconds above 0"),
    ("lease_s", True, "workflow.queue.lease_s is a number of seconds above 0"),
])
def test_the_queue_options_are_checked_in_the_definition(key, bad, problem):
    assert workflow.validate_workflow(BOARD) == []
    flow = {**BOARD, "queue": {**BOARD["queue"], key: bad}}
    assert any(p.startswith(problem) for p in workflow.validate_workflow(flow))


def _tool(db, name, args):
    return asyncio.run(mcp_router._call_tool(name, args, auth=_auth("alice"), store_db=db,
                                             request=None))


def test_over_mcp_alone_a_caller_claims_by_role_claims_a_named_item_and_holds_it(db, monkeypatch):
    monkeypatch.setenv("AGIENCE_LEASE_RENEW_S", "0.05")
    monkeypatch.setenv("AGIENCE_LEASE_FACTOR", "2")
    top = _tool(db, "claim_next", {"collection_id": QUEUE, "where": {"role": "dev"}})
    assert top["artifact"]["id"] == "w-5"
    named = _tool(db, "claim_item", {"collection_id": QUEUE, "artifact_id": "w-1"})
    assert named["artifact"]["id"] == "w-1" and named["lease"]["claimed_by"] == "alice"
    time.sleep(0.25)
    wq.sweep(db)
    renewed = _tool(db, "renew_lease", {"artifact_id": "w-1"})
    assert renewed["lease"]["claimed_by"] == "alice", "held past the server's lease"
    with pytest.raises(HTTPException) as e:
        _tool(db, "claim_item", {"collection_id": QUEUE, "artifact_id": "w-1"})
    assert e.value.status_code == 409 and e.value.detail["reason"] == "claimed"
