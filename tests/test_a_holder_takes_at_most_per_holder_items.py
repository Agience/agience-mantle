"""A workflow's queue may set ``per_holder``: the most items one holder (`holder_of`: principal,
machine and runtime) holds at once in a collection. A claim past it, by `claim` or `claim_item`, is
refused 409 naming the items held, decided in the claim's own write, so nothing is written. Once a
held item is settled, released or its lease lapses, the holder claims again. A queue that sets no
``per_holder`` gives one holder as many items as it claims."""
from __future__ import annotations

import time

import pytest
from fastapi import HTTPException

from mantle.services import type_offers, workflow
from mantle.services import work_queue as wq

from .test_a_type_s_own_state_field_is_its_queue_status import FLOW, QUEUE, TICKET, _auth, _row, _ticket
from .test_a_type_s_own_state_field_is_its_queue_status import db as _base_db  # noqa: F401

ONE = {**FLOW, "queue": {**FLOW["queue"], "per_holder": 1}}


@pytest.fixture
def db(_base_db):
    type_offers.set_definitions({TICKET: {"workflow": ONE}})
    return _base_db


@pytest.fixture
def unlimited(_base_db):
    return _base_db


def _refused(call):
    with pytest.raises(HTTPException) as e:
        call()
    assert e.value.status_code == 409, e.value.detail
    return e.value.detail


def test_per_holder_is_checked_in_the_definition():
    assert workflow.validate_workflow(ONE) == []
    for bad in (0, -1, "1", True, 1.5):
        flow = {**FLOW, "queue": {**FLOW["queue"], "per_holder": bad}}
        assert "workflow.queue.per_holder is a whole number of at least 1" in workflow.validate_workflow(flow)
    assert workflow.queue_of(TICKET) is None or "per_holder" not in workflow.queue_of(TICKET)


def test_a_second_claim_is_refused_while_the_first_lease_is_live(db):
    first = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    detail = _refused(lambda: wq.claim(db, _auth("alice"), QUEUE))
    assert detail["held"] == [first] and detail["per_holder"] == 1 and "hold 1 item" in detail["reason"]
    detail = _refused(lambda: wq.claim_item(db, _auth("alice"), QUEUE, "t-2"))
    assert detail["held"] == [first]
    assert _row(db, "t-1") == "pending" and _row(db, "t-2") == "pending", "nothing was written"
    assert wq.claim(db, _auth("bob"), QUEUE)["artifact"]["id"] == "t-1", "another holder claims"


def test_settled_released_or_swept_frees_the_holder(db, monkeypatch):
    a = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    wq.settle(db, _auth("alice"), a, "done")
    b = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    wq.release(db, _auth("alice"), b)
    c = wq.claim_item(db, _auth("alice"), QUEUE, "t-2")["artifact"]["id"]
    _refused(lambda: wq.claim(db, _auth("alice"), QUEUE))
    monkeypatch.setenv("AGIENCE_LEASE_RENEW_S", "0.05")
    monkeypatch.setenv("AGIENCE_LEASE_FACTOR", "2")
    time.sleep(0.25)
    assert wq.claim(db, _auth("alice"), QUEUE) is not None, "a lapsed lease no longer counts"
    assert c


def test_a_queue_with_no_per_holder_is_unchanged(unlimited):
    got = [wq.claim(unlimited, _auth("alice"), QUEUE)["artifact"]["id"] for _ in range(3)]
    assert got == ["t-0", "t-1", "t-2"]
